"""RunPod Serverless handler for MiniMax-H3 (ComfyUI headless + lazy downloads + R2 relay)."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from graph_compiler import compile_recipe
from media_io import download_media_to, extract_last_frame, probe_video, relay_config, upload_to_relay
from model_manager import (
    MODEL_CATALOG,
    ensure_catalog_asset,
    ensure_dynamic_lora,
    list_cached_models,
    required_assets_for_recipe,
    resolve_models_root,
)

COMFY_DIR = Path(os.environ.get("COMFY_DIR", "/comfyui"))
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
MAX_BASE64_BYTES = 6 * 1024 * 1024


def _http_json(url: str, body: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI HTTP {exc.code} at {url}: {detail[:800]}") from exc


def wait_for_comfy(timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            _http_json(f"{COMFY_URL}/system_stats", timeout=3)
            return
        except Exception:
            time.sleep(1.5)
    raise TimeoutError(f"ComfyUI server did not become ready at {COMFY_URL} within {timeout_s}s.")


def _gpu_summary() -> dict[str, Any]:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    disk = shutil.disk_usage(str(COMFY_DIR)) if COMFY_DIR.exists() else None
    return {
        "gpu": res.stdout.strip() if res.returncode == 0 else "unknown",
        "disk_free_gb": round(disk.free / 1e9, 1) if disk else None,
    }


def _run_comfy_workflow(workflow: dict[str, Any], timeout_s: int = 1600) -> tuple[Path, float]:
    t0 = time.time()
    out_dir = COMFY_DIR / "output"
    before = {p for p in out_dir.rglob("*.mp4")} if out_dir.exists() else set()

    queued = _http_json(f"{COMFY_URL}/prompt", body={"prompt": workflow}, timeout=30)
    prompt_id = queued["prompt_id"]

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(3)
        hist = _http_json(f"{COMFY_URL}/history/{prompt_id}", timeout=15)
        if prompt_id in hist:
            status = hist[prompt_id].get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(status)[:800]}")
            break
    else:
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_s}s.")

    after = sorted(
        (p for p in out_dir.rglob("*.mp4") if p not in before),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not after:
        after = sorted(out_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not after:
        raise RuntimeError("Workflow completed but no output .mp4 was found in ComfyUI/output.")
    return after[0], round(time.time() - t0, 2)


def _stage_media_inputs(raw_media: dict[str, Any], input_dir: Path) -> dict[str, Any]:
    staged: dict[str, Any] = {}
    for key in ("start_image", "end_image", "control_video"):
        if raw_media.get(key):
            ext = ".mp4" if key == "control_video" else ".png"
            staged[key] = download_media_to(raw_media[key], input_dir, f"{key}_{uuid.uuid4().hex[:8]}{ext}")
    if raw_media.get("ref_images"):
        staged["ref_images"] = [
            download_media_to(item, input_dir, f"ref_{i}_{uuid.uuid4().hex[:6]}.png")
            for i, item in enumerate(raw_media["ref_images"], start=1)
        ]
    return staged


def _publish_output(video_path: Path, job_id: str) -> dict[str, Any]:
    relay_url, relay_token = relay_config()
    last_frame = extract_last_frame(video_path, video_path.with_suffix(".last.png"))
    probe = probe_video(video_path)
    result: dict[str, Any] = {
        "filename": video_path.name,
        "size_bytes": video_path.stat().st_size,
        "probe": probe,
    }

    if relay_url and relay_token:
        vid_up = upload_to_relay(video_path, f"tmp/outputs/{job_id}/{video_path.name}")
        result["delivery"] = "r2_relay"
        result["video_url"] = vid_up["url"]
        result["video_key"] = vid_up["key"]
        if last_frame:
            lf_up = upload_to_relay(last_frame, f"tmp/outputs/{job_id}/{last_frame.name}")
            result["last_frame_url"] = lf_up["url"]
            result["last_frame_key"] = lf_up["key"]
        return result

    if video_path.stat().st_size <= MAX_BASE64_BYTES:
        result["delivery"] = "base64"
        result["video_base64"] = base64.b64encode(video_path.read_bytes()).decode("ascii")
        return result

    raise RuntimeError(
        f"Output video is {video_path.stat().st_size} bytes (>6 MB) and MEDIA_RELAY_URL/TOKEN are not set."
    )


def handle_job(job: dict[str, Any]) -> dict[str, Any]:
    """Dispatches recipe, raw workflow, inventory, or sync_models actions."""
    t_total = time.time()
    inp = job.get("input") or {}
    job_id = str(job.get("id") or uuid.uuid4().hex[:12])
    action = str(inp.get("action") or ("workflow" if "workflow" in inp else "recipe")).lower()
    models_root = resolve_models_root(COMFY_DIR)

    if action == "inventory":
        wait_for_comfy(timeout_s=60)
        obj_info = _http_json(f"{COMFY_URL}/object_info", timeout=15)
        h3_nodes = sorted(k for k in obj_info if "minimax" in k.lower() or "h3" in k.lower() or "sol" in k.lower())
        return {
            "action": "inventory",
            "models_root": str(models_root),
            "cached_models": list_cached_models(models_root),
            "catalog_keys": sorted(MODEL_CATALOG.keys()),
            "h3_nodes": h3_nodes,
            "hardware": _gpu_summary(),
        }

    if action == "sync_models":
        assets = [ensure_catalog_asset(k, models_root) for k in (inp.get("catalog_keys") or [])]
        loras = [ensure_dynamic_lora(l, models_root) for l in (inp.get("loras") or [])]
        return {"action": "sync_models", "assets": assets, "loras": loras, "total_s": round(time.time() - t_total, 2)}

    wait_for_comfy(timeout_s=180)
    downloads: list[dict[str, Any]] = []
    input_dir = COMFY_DIR / "input"

    if action == "workflow":
        for key in (inp.get("catalog_keys") or []):
            downloads.append(ensure_catalog_asset(key, models_root))
        for lora in (inp.get("loras") or []):
            downloads.append(ensure_dynamic_lora(lora, models_root))
        if inp.get("media"):
            _stage_media_inputs(inp["media"], input_dir)
        workflow = inp["workflow"]
    elif action == "recipe":
        for key in required_assets_for_recipe(inp):
            downloads.append(ensure_catalog_asset(key, models_root))
        resolved_loras = [ensure_dynamic_lora(l, models_root) for l in (inp.get("loras") or [])]
        downloads.extend(resolved_loras)
        staged_media = _stage_media_inputs(inp.get("media") or {}, input_dir)
        workflow = compile_recipe(inp, resolved_loras=resolved_loras, media_files=staged_media)
    else:
        raise ValueError(f"Unsupported action: {action}")

    video_path, gen_s = _run_comfy_workflow(workflow, timeout_s=int(inp.get("timeout_s", 1500)))
    output = _publish_output(video_path, job_id)
    output.update({
        "action": action,
        "gen_s": gen_s,
        "download_s": round(sum(d.get("download_s", 0.0) for d in downloads), 2),
        "downloads": downloads,
        "total_s": round(time.time() - t_total, 2),
        "hardware": _gpu_summary(),
    })
    return output


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handle_job})
