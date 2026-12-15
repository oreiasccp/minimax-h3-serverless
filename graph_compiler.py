"""Compiles high-level MiniMax-H3 recipes into validated ComfyUI API workflow JSON."""

from __future__ import annotations

from typing import Any

from model_manager import (
    DISTILL_KEYS,
    MODEL_CATALOG,
    SPEED_LORA_MAP,
    backbone_key,
    vae_key_for_quality,
)

VALID_MODES = frozenset({"t2va", "i2va", "fl2va", "l2va", "ref2va", "controlnet"})
VALID_SPEEDS = {"full_20": 20, "turbo_8": 8, "flex_6": 6}


def snap_frames(seconds: float | None = None, frames: int | None = None) -> int:
    """Enforces MiniMax-H3 exact 17k + 5 temporal frame grid at 24 fps."""
    if frames is not None:
        n = max(5, int(frames))
    else:
        secs = float(seconds if seconds is not None else 5.17)
        n = max(5, round(secs * 24))
    return n + (5 - (n % 17)) % 17


def snap_dim(value: int) -> int:
    """Enforces multiple-of-32 spatial dimensions required by MiniMax-H3."""
    return max(256, (int(value) // 32) * 32)


def _validate_loras(speed: str, loras: list[dict[str, Any]]) -> None:
    distill_count = 1 if speed != "full_20" else 0
    for item in loras:
        if item.get("catalog") in DISTILL_KEYS:
            distill_count += 1
    if distill_count > 1:
        raise ValueError("Do not stack multiple step-distillation LoRAs (Turbo/Flex) in the same run.")


def compile_recipe(
    recipe: dict[str, Any],
    resolved_loras: list[dict[str, Any]] | None = None,
    media_files: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds an executable ComfyUI API workflow matching official Comfy-Org/MiniMax-H3 wiring."""
    mode = str(recipe.get("mode", "t2va")).lower()
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of: {sorted(VALID_MODES)}")

    speed = str(recipe.get("speed", "full_20")).lower()
    if speed == "pdd_8":
        raise ValueError(
            "Preset 'pdd_8' is disabled: PDD checkpoints require custom 32-head loader nodes and silently degrade "
            "under standard LoraLoaderModelOnly. Use 'full_20' (hero), 'flex_6' (6-step draft), or 'turbo_8' (8-step draft)."
        )
    if speed not in VALID_SPEEDS:
        raise ValueError(f"Unsupported speed '{speed}'. Expected one of: {sorted(VALID_SPEEDS)}")

    quality = str(recipe.get("quality", "unpruned")).lower()
    prompt = str(recipe.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Recipe requires a non-empty 'prompt'.")

    raw_loras = list(recipe.get("loras") or [])
    _validate_loras(speed, raw_loras)

    width = snap_dim(int(recipe.get("width", 1344)))
    height = snap_dim(int(recipe.get("height", 768)))
    length = snap_frames(seconds=recipe.get("seconds"), frames=recipe.get("frames"))
    steps = int(recipe.get("steps") or VALID_SPEEDS[speed])
    seed = int(recipe.get("seed", 42))
    use_sol_attn = bool(recipe.get("sol_attn", True))
    sol_tau = float(recipe.get("sol_attn_tau", 1.0 if speed == "full_20" else 1.25))
    media = media_files or {}

    family = "ref2va" if mode == "ref2va" else "fl2va"
    unet_name = MODEL_CATALOG[backbone_key(mode, quality)].filename
    clip_name = MODEL_CATALOG["text_encoder"].filename
    video_vae_name = MODEL_CATALOG[vae_key_for_quality(quality)].filename
    audio_vae_name = MODEL_CATALOG["audio_vae"].filename

    wf: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae_name}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae_name}},
    }

    model_ref: list[Any] = ["1", 0]
    next_id = 10

    # Wire ComfyUI-sol-attn Triton kernel + fused AdaLN + chunked FFN (saves 30-50% time and peak VRAM)
    if use_sol_attn:
        fused_id = str(next_id); next_id += 1
        wf[fused_id] = {
            "class_type": "MiniMaxH3FusedModulation",
            "inputs": {"model": model_ref, "enabled": True},
        }
        chunk_id = str(next_id); next_id += 1
        wf[chunk_id] = {
            "class_type": "MiniMaxH3ChunkFeedForward",
            "inputs": {"model": [fused_id, 0], "enabled": True, "chunks": 2, "min_tokens": 8192},
        }
        sol_id = str(next_id); next_id += 1
        wf[sol_id] = {
            "class_type": "MiniMaxH3MemoryEfficientSolAttentionPatch",
            "inputs": {
                "model": [chunk_id, 0],
                "enabled": True,
                "tau": sol_tau,
                "min_tokens": 4096,
                "strict": False,
                "thresh_type": "diag",
                "int8_qk": False,
                "int8_pv": False,
                "sink_conditioning": "exact_kv",
                "dense_blocks": str(recipe.get("sol_dense_blocks", "0-1,-1" if speed == "full_20" else "")),
            },
        }
        model_ref = [sol_id, 0]

    # Keep clean pre-distillation model ref in case Open-H3-Regenerate-2K runs after base sampling
    base_model_ref = model_ref

    # Inject ComfyUI-compatible speed-distillation LoRA (Flex 6-step or Turbo 8-step)
    if (speed, family) in SPEED_LORA_MAP:
        speed_asset = MODEL_CATALOG[SPEED_LORA_MAP[(speed, family)]]
        nid = str(next_id); next_id += 1
        wf[nid] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": speed_asset.filename, "strength_model": 1.0},
        }
        model_ref = [nid, 0]

    # Stack additional style/realism LoRAs dynamically
    for lora in (resolved_loras or []):
        nid = str(next_id); next_id += 1
        wf[nid] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lora["filename"],
                "strength_model": float(lora.get("strength", 0.8)),
            },
        }
        model_ref = [nid, 0]

    # Optional Fun-ControlNet Union 2.0 (always CFG 1.0)
    cn_cfg = recipe.get("controlnet")
    if mode == "controlnet" or cn_cfg:
        if not media.get("control_video"):
            raise ValueError("ControlNet mode requires 'control_video' input media.")
        cn_cfg = cn_cfg or {}
        load_vid_id = str(next_id); next_id += 1
        wf[load_vid_id] = {
            "class_type": "VHS_LoadVideo",
            "inputs": {"video": media["control_video"], "force_rate": 24, "frame_load_cap": length},
        }
        cn_id = str(next_id); next_id += 1
        wf[cn_id] = {
            "class_type": "MiniMaxH3FunControlNetApply",
            "inputs": {
                "model": model_ref,
                "controlnet_name": MODEL_CATALOG["controlnet_union"].filename,
                "control_video": [load_vid_id, 0],
                "control_type": str(cn_cfg.get("type", "depth")),
                "strength": float(cn_cfg.get("strength", 0.85)),
            },
        }
        model_ref = [cn_id, 0]

    # Conditioning & latent setup by mode (exact verified ComfyUI class names)
    if mode == "ref2va":
        ref_inputs: dict[str, Any] = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": prompt,
            "width": width,
            "height": height,
            "length": length,
            # Prevents ComfyUI's default 'match' downscale ("Melting Face" bug).
            "ref_image_size": "max",
        }
        for idx, img_name in enumerate(media.get("ref_images") or [], start=1):
            img_id = str(next_id); next_id += 1
            wf[img_id] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
            ref_inputs[f"ref_image_{idx}"] = [img_id, 0]
        cond_id = str(next_id); next_id += 1
        wf[cond_id] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": ref_inputs}
    else:
        i2v_inputs: dict[str, Any] = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": prompt,
            "width": width,
            "height": height,
            "length": length,
        }
        if mode in ("i2va", "fl2va"):
            if not media.get("start_image"):
                raise ValueError(f"Mode '{mode}' requires 'start_image'.")
            s_id = str(next_id); next_id += 1
            wf[s_id] = {"class_type": "LoadImage", "inputs": {"image": media["start_image"]}}
            i2v_inputs["first_frame"] = [s_id, 0]
        if mode in ("fl2va", "l2va"):
            if not media.get("end_image"):
                raise ValueError(f"Mode '{mode}' requires 'end_image'.")
            e_id = str(next_id); next_id += 1
            wf[e_id] = {"class_type": "LoadImage", "inputs": {"image": media["end_image"]}}
            i2v_inputs["last_frame"] = [e_id, 0]
        cond_id = str(next_id); next_id += 1
        wf[cond_id] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": i2v_inputs}

    # Sampling (CFG is always 1.0 via BasicGuider; turbo uses euler, full/flex use res_multistep)
    sampler_name = str(recipe.get("sampler") or ("euler" if speed == "turbo_8" else "res_multistep"))
    noise_id = str(next_id); next_id += 1
    guider_id = str(next_id); next_id += 1
    sampler_id = str(next_id); next_id += 1
    sched_id = str(next_id); next_id += 1
    sample_id = str(next_id); next_id += 1

    wf[noise_id] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    wf[guider_id] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": [cond_id, 0]}}
    wf[sampler_id] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler_name}}
    wf[sched_id] = {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": steps, "denoise": 1.0}}
    wf[sample_id] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [sampler_id, 0],
            "sigmas": [sched_id, 0],
            "latent_image": [cond_id, 1],
        },
    }

    draft_latent_ref: list[Any] = [sample_id, 0]
    adec_id = str(next_id); next_id += 1
    wf[adec_id] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": draft_latent_ref, "vae": ["4", 0]}}

    # Optional Open-H3-Regenerate-2K chained directly on NestedTensor (exact rdh9616 node schemas; audio stays locked)
    if recipe.get("upscale_2k"):
        rlora_id = str(next_id); next_id += 1
        up_id = str(next_id); next_id += 1
        rlat_id = str(next_id); next_id += 1
        rsig_id = str(next_id); next_id += 1
        rnoise_id = str(next_id); next_id += 1
        rguid_id = str(next_id); next_id += 1
        rsamp_sel_id = str(next_id); next_id += 1
        rsamp_id = str(next_id); next_id += 1
        vdec_id = str(next_id); next_id += 1

        # Sharp AdaLN curve branches only match curve-form (pruned) checkpoints; skip on unpruned/bf16.
        curve_name = MODEL_CATALOG["sharp_curve"].filename if quality == "pruned" else "none"
        wf[rlora_id] = {
            "class_type": "OpenH3RegenLora",
            "inputs": {
                "model": base_model_ref,
                "lora_name": MODEL_CATALOG["regen_2k_lora"].filename,
                "curve_name": curve_name,
                "curve_table": "(model's own table)",
                "strength": 1.0,
                "curve_strength": 1.0,
                "lora_dtype": "bf16",
            },
        }
        wf[up_id] = {
            "class_type": "OpenH3RegenUpscale",
            "inputs": {
                "latent": draft_latent_ref,
                "model_name": MODEL_CATALOG["upscaler_3d"].filename,
                "resolution": str(recipe.get("upscale_resolution", "2k (2560x1440)")),
                "precision": "bf16",
                "temporal_chunking": bool(recipe.get("upscale_temporal_chunking", False)),
            },
        }
        wf[rlat_id] = {
            "class_type": "OpenH3RegenRefineLatent",
            "inputs": {
                "latent": [up_id, 0],
                "audio_mode": "silence (reference)",
                "audio_vae": ["4", 0],
            },
        }
        wf[rsig_id] = {
            "class_type": "OpenH3RegenSigmas",
            "inputs": {"steps": int(recipe.get("upscale_steps", 3)), "start_sigma": 0.0},
        }
        wf[rnoise_id] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
        wf[rguid_id] = {"class_type": "BasicGuider", "inputs": {"model": [rlora_id, 0], "conditioning": [cond_id, 0]}}
        wf[rsamp_sel_id] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        wf[rsamp_id] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": [rnoise_id, 0],
                "guider": [rguid_id, 0],
                "sampler": [rsamp_sel_id, 0],
                "sigmas": [rsig_id, 0],
                "latent_image": [rlat_id, 0],
            },
        }
        wf[vdec_id] = {
            "class_type": "OpenH3RegenFastVAEDecode",
            "inputs": {
                "samples": [rsamp_id, 0],
                "vae_name": MODEL_CATALOG["fast_vae_24l"].filename,
                "keep_loaded": False,
                "vae": ["3", 0],
            },
        }
    else:
        vdec_id = str(next_id); next_id += 1
        wf[vdec_id] = {"class_type": "VAEDecode", "inputs": {"samples": draft_latent_ref, "vae": ["3", 0]}}

    cv_id = str(next_id); next_id += 1
    sv_id = str(next_id); next_id += 1
    wf[cv_id] = {"class_type": "CreateVideo", "inputs": {"images": [vdec_id, 0], "audio": [adec_id, 0], "fps": 24}}
    wf[sv_id] = {
        "class_type": "SaveVideo",
        "inputs": {"video": [cv_id, 0], "filename_prefix": str(recipe.get("prefix", "minimax_h3")), "format": "mp4", "codec": "h264"},
    }
    return wf
