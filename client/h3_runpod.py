"""Zero-dependency CLI for MiniMax-H3 on RunPod Serverless + Cloudflare R2 Media Relay."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

DEFAULT_ENV_PATHS = (
    Path(".env"),
    Path(r"d:\code\claudecode\minimax-h3-serverless\.env"),
    Path(r"d:\code\claudecode\clonagem_voz\.env"),
    Path(r"D:\code\claudecode\autodark.lab\.env"),
)


def load_env() -> dict[str, str]:
    merged: dict[str, str] = {}
    for path in reversed(DEFAULT_ENV_PATHS):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    merged[k.strip()] = v.strip()
    for k, v in os.environ.items():
        if v.strip():
            merged[k] = v.strip()
    return merged


def http_json(url: str, api_key: str, method: str = "GET", body: dict | None = None, timeout: int = 30) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {api_key}", "User-Agent": "minimax-h3-cli/1.0"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} em {url}: {detail[:600]}") from exc


def upload_to_r2_relay(local_path: Path, prefix: str, env: dict[str, str]) -> str:
    relay_url = env.get("MEDIA_RELAY_URL", "").rstrip("/")
    relay_token = env.get("MEDIA_RELAY_TOKEN", "")
    if not relay_url or not relay_token:
        raise RuntimeError("Configure MEDIA_RELAY_URL e MEDIA_RELAY_TOKEN no .env para subir arquivos locais.")
    key = f"{prefix.strip('/')}/{uuid.uuid4().hex[:10]}_{local_path.name}"
    ctype = mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"
    req = urllib.request.Request(
        f"{relay_url}/files/{key}",
        data=local_path.read_bytes(),
        headers={
            "Authorization": f"Bearer {relay_token}",
            "Content-Type": ctype,
            "User-Agent": "minimax-h3-cli/1.0",
        },
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))["url"]


def download_from_r2_relay(url: str, dest: Path, env: dict[str, str]) -> None:
    headers = {"User-Agent": "minimax-h3-cli/1.0"}
    relay_url = env.get("MEDIA_RELAY_URL", "").rstrip("/")
    relay_token = env.get("MEDIA_RELAY_TOKEN", "")
    if relay_url and url.startswith(relay_url) and relay_token:
        headers["Authorization"] = f"Bearer {relay_token}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp:
        dest.write_bytes(resp.read())


def parse_lora_arg(raw: str) -> dict:
    """Parses --lora specs: 'catalog:lora_realism_people:0.7' | 'hf:repo/name:file.safetensors:0.8' | 'r2:loras/x.safetensors:0.8'."""
    parts = raw.split(":")
    kind = parts[0].lower()
    if kind == "catalog" and len(parts) >= 2:
        return {"catalog": parts[1], "strength": float(parts[2]) if len(parts) > 2 else 0.8}
    if kind == "hf" and len(parts) >= 3:
        return {"source": "hf", "repo": parts[1], "file": parts[2], "strength": float(parts[3]) if len(parts) > 3 else 0.8}
    if kind == "r2" and len(parts) >= 2:
        return {"source": "r2", "key": parts[1], "strength": float(parts[2]) if len(parts) > 2 else 0.8}
    if kind == "civitai" and len(parts) >= 2:
        return {"source": "civitai", "version_id": parts[1], "strength": float(parts[2]) if len(parts) > 2 else 0.8}
    raise ValueError(f"Formato --lora inválido: '{raw}'. Use catalog:<key>:<w>, hf:<repo>:<file>:<w>, r2:<key>:<w> ou civitai:<id>:<w>.")


def build_payload(args: argparse.Namespace, env: dict[str, str]) -> dict:
    if args.inventory:
        return {"action": "inventory"}
    if args.workflow:
        wf = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
        return {
            "action": "workflow",
            "workflow": wf,
            "timeout_s": max(60, int(args.timeout) - 120),
            "loras": [parse_lora_arg(x) for x in args.lora],
        }

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if not prompt:
        raise SystemExit("Erro: informe --prompt, --prompt-file, --workflow ou --inventory.")

    w, h = (int(x) for x in args.size.lower().split("x"))
    media: dict = {}
    if args.start:
        media["start_image"] = args.start if args.start.startswith("http") else upload_to_r2_relay(Path(args.start), "tmp/inputs", env)
    if args.end:
        media["end_image"] = args.end if args.end.startswith("http") else upload_to_r2_relay(Path(args.end), "tmp/inputs", env)
    if args.control_video:
        media["control_video"] = args.control_video if args.control_video.startswith("http") else upload_to_r2_relay(Path(args.control_video), "tmp/inputs", env)
    if args.ref:
        media["ref_images"] = [
            r if r.startswith("http") else upload_to_r2_relay(Path(r), "tmp/inputs", env)
            for r in args.ref
        ]

    payload: dict = {
        "action": "recipe",
        "mode": args.mode,
        "speed": args.preset,
        "quality": args.quality,
        "sol_attn": not args.no_sol_attn,
        "prompt": prompt,
        "width": w,
        "height": h,
        "seed": args.seed,
        "upscale_2k": args.upscale_2k,
        "timeout_s": max(60, int(args.timeout) - 120),
        "loras": [parse_lora_arg(x) for x in args.lora],
    }
    if args.sol_tau is not None:
        payload["sol_attn_tau"] = args.sol_tau
    if args.frames is not None:
        payload["frames"] = args.frames
    else:
        payload["seconds"] = args.seconds
    if media:
        payload["media"] = media
    if args.control_type:
        payload["controlnet"] = {"type": args.control_type, "strength": args.control_strength}
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="CLI para gerar vídeos MiniMax-H3 no RunPod Serverless.")
    ap.add_argument("--endpoint-id", default=None)
    ap.add_argument("--health", action="store_true")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--mode", choices=["t2va", "i2va", "fl2va", "l2va", "ref2va", "controlnet"], default="t2va")
    ap.add_argument("--preset", choices=["full_20", "flex_6", "turbo_8"], default="full_20")
    ap.add_argument("--quality", choices=["pruned", "unpruned", "bf16"], default="unpruned")
    ap.add_argument("--no-sol-attn", action="store_true", help="Desliga Sol-Attn + FusedModulation + ChunkFFN")
    ap.add_argument("--sol-tau", type=float, default=None, help="Threshold tau do Sol-Attn (1.0=alta fidelidade, 1.3=mais rápido)")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--workflow", default=None, help="Caminho para workflow_api.json arbitrário")
    ap.add_argument("--size", default="1344x768")
    ap.add_argument("--seconds", type=float, default=5.17)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora", action="append", default=[], help="Repetível: catalog:lora_realism_people:0.7 | hf:repo:file:0.8 | r2:loras/x.safetensors:0.8")
    ap.add_argument("--start", default=None, help="Start frame local ou URL")
    ap.add_argument("--end", default=None, help="End frame local ou URL")
    ap.add_argument("--ref", action="append", default=[], help="Imagem(ns) de referência para Ref2VA")
    ap.add_argument("--control-video", default=None)
    ap.add_argument("--control-type", default=None, choices=["depth", "pose", "canny", "hed", "mlsd", "scribble", "layout", "gray"])
    ap.add_argument("--control-strength", type=float, default=0.85)
    ap.add_argument("--upscale-2k", action="store_true")
    ap.add_argument("--out", default="minimax_h3_out.mp4")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    env = load_env()
    endpoint_id = args.endpoint_id or env.get("MINIMAX_H3_ENDPOINT_ID", "")
    if not endpoint_id and not args.dry_run:
        raise SystemExit("Erro: informe --endpoint-id ou defina MINIMAX_H3_ENDPOINT_ID no .env.")

    base_url = f"https://api.runpod.ai/v2/{endpoint_id or '<ENDPOINT_ID>'}"
    if args.health:
        print(json.dumps(http_json(f"{base_url}/health", env["RUNPOD_API_KEY"]), indent=2, ensure_ascii=False))
        return

    payload = build_payload(args, env)
    if args.dry_run:
        print(json.dumps({"url": f"{base_url}/run", "out": args.out, "input": payload}, indent=2, ensure_ascii=False))
        return

    api_key = env.get("RUNPOD_API_KEY", "")
    if not api_key:
        raise SystemExit("Erro: RUNPOD_API_KEY não encontrada.")

    t0 = time.time()
    job = http_json(f"{base_url}/run", api_key, method="POST", body={"input": payload})
    job_id = job["id"]
    print(f"Job {job_id} enfileirado em {endpoint_id}...", file=sys.stderr)

    last_status = None
    while time.time() - t0 < args.timeout:
        st = http_json(f"{base_url}/status/{job_id}", api_key)
        status = st.get("status")
        if status != last_status:
            print(f"[{time.time() - t0:.1f}s] status={status}", file=sys.stderr)
            last_status = status
        if status == "COMPLETED":
            out = st.get("output") or {}
            if args.inventory:
                print(json.dumps(out, indent=2, ensure_ascii=False))
                return
            out_path = Path(args.out).resolve()
            if out.get("video_url"):
                download_from_r2_relay(out["video_url"], out_path, env)
                if out.get("last_frame_url"):
                    download_from_r2_relay(out["last_frame_url"], out_path.with_suffix(".last.png"), env)
            elif out.get("video_base64"):
                import base64
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(base64.b64decode(out.pop("video_base64")))
            summary = {
                "saved_to": str(out_path),
                "delay_ms": st.get("delayTime"),
                "exec_ms": st.get("executionTime"),
                "total_s": round(time.time() - t0, 2),
                **out,
            }
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise RuntimeError(f"Job falhou ({status}): {json.dumps(st, ensure_ascii=False)[:800]}")
        time.sleep(4)
    raise TimeoutError(f"Timeout após {args.timeout}s aguardando job {job_id}.")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
