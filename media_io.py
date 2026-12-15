"""Media staging via Cloudflare R2 Worker Relay, direct HTTPS URLs, or small base64."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Any


def relay_config() -> tuple[str, str]:
    url = os.environ.get("MEDIA_RELAY_URL", "").strip().rstrip("/")
    token = os.environ.get("MEDIA_RELAY_TOKEN", "").strip()
    return url, token


def download_media_to(spec: str | dict[str, Any], dest_dir: Path, fallback_name: str) -> str:
    """Downloads an input image/video/audio into ComfyUI/input and returns its filename."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(spec, dict) and spec.get("base64"):
        name = str(spec.get("name") or fallback_name)
        raw = base64.b64decode(spec["base64"].split(",", 1)[-1])
        (dest_dir / name).write_bytes(raw)
        return name

    url = spec["url"] if isinstance(spec, dict) else str(spec)
    name = str(spec.get("name") if isinstance(spec, dict) and spec.get("name") else Path(url.split("?", 1)[0]).name or fallback_name)
    headers = {"User-Agent": "minimax-h3-worker/1.0"}
    relay_url, relay_token = relay_config()
    if relay_url and url.startswith(relay_url) and relay_token:
        headers["Authorization"] = f"Bearer {relay_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        (dest_dir / name).write_bytes(resp.read())
    return name


def upload_to_relay(file_path: Path, remote_key: str) -> dict[str, Any]:
    """Uploads an artifact to Cloudflare R2 via the Media Relay Worker."""
    relay_url, relay_token = relay_config()
    if not relay_url or not relay_token:
        raise RuntimeError("MEDIA_RELAY_URL and MEDIA_RELAY_TOKEN must be configured for R2 upload.")
    ctype = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    data = file_path.read_bytes()
    req = urllib.request.Request(
        f"{relay_url}/files/{remote_key.lstrip('/')}",
        data=data,
        headers={
            "Authorization": f"Bearer {relay_token}",
            "Content-Type": ctype,
            "User-Agent": "minimax-h3-worker/1.0",
        },
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_last_frame(video_path: Path, out_png: Path) -> Path | None:
    """Extracts the last frame of a rendered MP4 for seamless I2VA chaining."""
    cmd = ["ffmpeg", "-nostdin", "-y", "-sseof", "-0.1", "-i", str(video_path), "-update", "1", "-frames:v", "1", str(out_png)]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_png if res.returncode == 0 and out_png.exists() else None


def probe_video(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return {}
    raw = json.loads(res.stdout)
    info: dict[str, Any] = {"duration_s": round(float(raw.get("format", {}).get("duration", 0.0)), 3)}
    for st in raw.get("streams", []):
        if st.get("codec_type") == "video":
            info.update({
                "width": st.get("width"),
                "height": st.get("height"),
                "fps": st.get("r_frame_rate"),
                "nb_frames": int(st["nb_frames"]) if str(st.get("nb_frames", "")).isdigit() else None,
            })
        elif st.get("codec_type") == "audio":
            info.update({"audio_sample_rate": int(st.get("sample_rate", 0)), "audio_channels": st.get("channels")})
    return info
