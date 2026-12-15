"""On-demand (lazy) model and LoRA downloader with local NVMe/Network Volume cache."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelAsset:
    key: str
    subdir: str
    filename: str
    repo_id: str
    repo_path: str
    approx_gb: float


# Official Comfy-Org and ecosystem assets downloaded strictly on demand.
MODEL_CATALOG: dict[str, ModelAsset] = {
    "fl2va": ModelAsset(
        key="fl2va",
        subdir="diffusion_models",
        filename="minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        repo_id="Comfy-Org/MiniMax-H3",
        repo_path="diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        approx_gb=19.5,
    ),
    "ref2va": ModelAsset(
        key="ref2va",
        subdir="diffusion_models",
        filename="minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        repo_id="Comfy-Org/MiniMax-H3",
        repo_path="diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        approx_gb=19.5,
    ),
    "text_encoder": ModelAsset(
        key="text_encoder",
        subdir="text_encoders",
        filename="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        repo_id="Comfy-Org/MiniMax-H3",
        repo_path="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        approx_gb=14.6,
    ),
    "video_vae": ModelAsset(
        key="video_vae",
        subdir="vae",
        filename="minimax_h3_video_vae_int8_convrot.safetensors",
        repo_id="Comfy-Org/MiniMax-H3",
        repo_path="vae/minimax_h3_video_vae_int8_convrot.safetensors",
        approx_gb=2.5,
    ),
    "audio_vae": ModelAsset(
        key="audio_vae",
        subdir="vae",
        filename="minimax_h3_audio_vae_fp32.safetensors",
        repo_id="Comfy-Org/MiniMax-H3",
        repo_path="vae/minimax_h3_audio_vae_fp32.safetensors",
        approx_gb=1.3,
    ),
    "fast_vae_24l": ModelAsset(
        key="fast_vae_24l",
        subdir="vae",
        filename="fast_h3_vae_noncausal_24l.safetensors",
        repo_id="Efficient-Large-Model/Open-H3-Regenerate-2K",
        repo_path="fast_h3_vae_noncausal_24l.safetensors",
        approx_gb=1.2,
    ),
    "controlnet_union": ModelAsset(
        key="controlnet_union",
        subdir="model_patches",
        filename="minimax_h3_fun_controlnet_union_2.0_int8_convrot.safetensors",
        repo_id="Comfy-Org/MiniMax-H3",
        repo_path="model_patches/minimax_h3_fun_controlnet_union_2.0_int8_convrot.safetensors",
        approx_gb=4.5,
    ),
    "upscaler_3d": ModelAsset(
        key="upscaler_3d",
        subdir="latent_upscale_models",
        filename="minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        repo_id="Efficient-Large-Model/Open-H3-Regenerate-2K",
        repo_path="minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        approx_gb=1.0,
    ),
    "regen_2k_lora": ModelAsset(
        key="regen_2k_lora",
        subdir="loras",
        filename="open_h3_regenerate_2k_lora.safetensors",
        repo_id="Efficient-Large-Model/Open-H3-Regenerate-2K",
        repo_path="open_h3_regenerate_2k_lora.safetensors",
        approx_gb=2.0,
    ),
    "sharp_curve": ModelAsset(
        key="sharp_curve",
        subdir="loras",
        filename="sharp_curve_branches.safetensors",
        repo_id="Efficient-Large-Model/Open-H3-Regenerate-2K",
        repo_path="sharp_curve_branches.safetensors",
        approx_gb=1.5,
    ),
    "lora_pdd_fl2va": ModelAsset(
        key="lora_pdd_fl2va",
        subdir="loras",
        filename="MiniMax-H3-FL2VA-Acc-8Step.safetensors",
        repo_id="alibaba-pai/MiniMax-H3-Acc-LoRAs",
        repo_path="MiniMax-H3-FL2VA-Acc-8Step.safetensors",
        approx_gb=1.8,
    ),
    "lora_pdd_ref2va": ModelAsset(
        key="lora_pdd_ref2va",
        subdir="loras",
        filename="MiniMax-H3-Ref2VA-Acc-8Step.safetensors",
        repo_id="alibaba-pai/MiniMax-H3-Acc-LoRAs",
        repo_path="MiniMax-H3-Ref2VA-Acc-8Step.safetensors",
        approx_gb=1.8,
    ),
    "lora_turbo_8step": ModelAsset(
        key="lora_turbo_8step",
        subdir="loras",
        filename="minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        repo_id="lightx2v/Minimax-h3-Turbo",
        repo_path="minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        approx_gb=1.8,
    ),
    "lora_flex_fl2va": ModelAsset(
        key="lora_flex_fl2va",
        subdir="loras",
        filename="pika_h3_flex_fl2va_v1_bf16.safetensors",
        repo_id="Pika-Labs/Pika-H3-Flex",
        repo_path="pika_h3_flex_fl2va_v1_bf16.safetensors",
        approx_gb=2.0,
    ),
    "lora_realism_people": ModelAsset(
        key="lora_realism_people",
        subdir="loras",
        filename="h3-realism-people-t2v-i2v-r2v.safetensors",
        repo_id="fal/MiniMax-H3-Realism-People-LoRA",
        repo_path="h3-realism-people-t2v-i2v-r2v.safetensors",
        approx_gb=0.13,
    ),
    "lora_vbvr": ModelAsset(
        key="lora_vbvr",
        subdir="loras",
        filename="minimax_h3_vbvr.safetensors",
        repo_id="LiconStudio/Minimax-H3-VBVR",
        repo_path="minimax_h3_vbvr.safetensors",
        approx_gb=0.5,
    ),
    "lora_360_orbit": ModelAsset(
        key="lora_360_orbit",
        subdir="loras",
        filename="minimax_h3_360_orbit.safetensors",
        repo_id="pablodawson/MiniMax-H3-360-Orbit-LoRA",
        repo_path="minimax_h3_360_orbit.safetensors",
        approx_gb=0.5,
    ),
}

SPEED_LORA_MAP: dict[tuple[str, str], str] = {
    ("pdd_8", "fl2va"): "lora_pdd_fl2va",
    ("pdd_8", "ref2va"): "lora_pdd_ref2va",
    ("turbo_8", "fl2va"): "lora_turbo_8step",
    ("flex_6", "fl2va"): "lora_flex_fl2va",
}

DISTILL_KEYS = frozenset({"lora_pdd_fl2va", "lora_pdd_ref2va", "lora_turbo_8step", "lora_flex_fl2va"})


def resolve_models_root(comfy_dir: Path) -> Path:
    """Uses /runpod-volume/models automatically when attached, else local ComfyUI/models."""
    override = os.environ.get("MODELS_DIR", "").strip()
    if override:
        return Path(override)
    net_vol = Path("/runpod-volume/models")
    if net_vol.exists() and os.access(net_vol, os.W_OK):
        return net_vol
    return comfy_dir / "models"


def _download_http(url: str, dest: Path, headers: dict[str, str] | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if shutil.which("aria2c") and not headers:
        cmd = ["aria2c", "-x", "16", "-s", "16", "-k", "1M", "--allow-overwrite=true", "-d", str(dest.parent), "-o", tmp.name, url]
        if subprocess.run(cmd).returncode == 0 and tmp.exists():
            tmp.replace(dest)
            return
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "minimax-h3-worker/1.0"})
    with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)


def _download_hf(repo_id: str, repo_path: str, dest: Path) -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN", "").strip() or None
    cached = hf_hub_download(repo_id=repo_id, filename=repo_path, token=token)
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    os.symlink(cached, dest)


def ensure_catalog_asset(key: str, models_root: Path) -> dict[str, Any]:
    if key not in MODEL_CATALOG:
        raise ValueError(f"Unknown model catalog key: {key}")
    asset = MODEL_CATALOG[key]
    dest = models_root / asset.subdir / asset.filename
    if dest.exists() and dest.stat().st_size > 0:
        return {"key": key, "filename": asset.filename, "cache_hit": True, "download_s": 0.0}

    t0 = time.time()
    mirror_url = os.environ.get("R2_MIRROR_BASE_URL", "").strip().rstrip("/")
    relay_token = os.environ.get("MEDIA_RELAY_TOKEN", "").strip()
    if mirror_url and relay_token:
        try:
            url = f"{mirror_url}/files/models/{asset.subdir}/{asset.filename}"
            _download_http(url, dest, headers={"Authorization": f"Bearer {relay_token}"})
            return {"key": key, "filename": asset.filename, "cache_hit": False, "source": "r2", "download_s": round(time.time() - t0, 2)}
        except Exception:
            pass

    _download_hf(asset.repo_id, asset.repo_path, dest)
    return {"key": key, "filename": asset.filename, "cache_hit": False, "source": "hf", "download_s": round(time.time() - t0, 2)}


def ensure_dynamic_lora(spec: dict[str, Any], models_root: Path) -> dict[str, Any]:
    """Ensures a LoRA from catalog, Hugging Face, Civitai, Cloudflare R2 relay, or direct URL."""
    if "catalog" in spec:
        info = ensure_catalog_asset(spec["catalog"], models_root)
        return {**info, "strength": float(spec.get("strength", 0.8))}

    source = str(spec.get("source", "hf")).lower()
    filename = str(spec.get("filename") or Path(str(spec.get("file") or spec.get("key") or "custom_lora.safetensors")).name)
    if not filename.endswith(".safetensors"):
        filename += ".safetensors"
    dest = models_root / "loras" / filename

    if dest.exists() and dest.stat().st_size > 0:
        return {"filename": filename, "cache_hit": True, "download_s": 0.0, "strength": float(spec.get("strength", 0.8))}

    t0 = time.time()
    if source == "hf":
        _download_hf(str(spec["repo"]), str(spec["file"]), dest)
    elif source == "r2":
        relay_url = os.environ.get("MEDIA_RELAY_URL", "").strip().rstrip("/")
        relay_token = os.environ.get("MEDIA_RELAY_TOKEN", "").strip()
        if not relay_url or not relay_token:
            raise RuntimeError("MEDIA_RELAY_URL and MEDIA_RELAY_TOKEN required for source='r2'")
        key = str(spec["key"]).lstrip("/")
        _download_http(f"{relay_url}/files/{key}", dest, headers={"Authorization": f"Bearer {relay_token}"})
    elif source == "civitai":
        token = os.environ.get("CIVITAI_TOKEN", "").strip()
        version_id = spec["version_id"]
        url = f"https://civitai.com/api/download/models/{version_id}"
        headers = {"Authorization": f"Bearer {token}", "User-Agent": "minimax-h3-worker/1.0"} if token else None
        _download_http(url, dest, headers=headers)
    elif source == "url":
        _download_http(str(spec["url"]), dest)
    else:
        raise ValueError(f"Unsupported LoRA source: {source}")

    return {"filename": filename, "cache_hit": False, "source": source, "download_s": round(time.time() - t0, 2), "strength": float(spec.get("strength", 0.8))}


def required_assets_for_recipe(recipe: dict[str, Any]) -> list[str]:
    """Computes the minimal asset set required for a recipe so unused weights are never downloaded."""
    mode = str(recipe.get("mode", "t2va")).lower()
    speed = str(recipe.get("speed", "full_20")).lower()
    base_key = "ref2va" if mode == "ref2va" else "fl2va"

    assets = [base_key, "text_encoder", "video_vae", "audio_vae"]
    if (speed, base_key) in SPEED_LORA_MAP:
        assets.append(SPEED_LORA_MAP[(speed, base_key)])
    if mode == "controlnet" or recipe.get("controlnet"):
        assets.append("controlnet_union")
    if recipe.get("upscale_2k"):
        assets.extend(["upscaler_3d", "regen_2k_lora", "sharp_curve", "fast_vae_24l"])
    return assets


def list_cached_models(models_root: Path) -> dict[str, list[dict[str, Any]]]:
    inventory: dict[str, list[dict[str, Any]]] = {}
    if not models_root.exists():
        return inventory
    for sub in sorted(p for p in models_root.iterdir() if p.is_dir()):
        files = []
        for f in sorted(sub.iterdir()):
            if f.is_file() or f.is_symlink():
                try:
                    size_mb = round(f.stat().st_size / (1024 * 1024), 1)
                except OSError:
                    size_mb = 0.0
                files.append({"name": f.name, "size_mb": size_mb})
        if files:
            inventory[sub.name] = files
    return inventory
