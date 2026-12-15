"""Unit tests for MiniMax-H3 graph compiler, model manager, handler, and CLI client."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "client"))

import graph_compiler as gc
import handler
import h3_runpod
import model_manager as mm


def test_snap_frames_matches_17k_plus_5_grid():
    assert gc.snap_frames(seconds=5.0) == 124
    assert gc.snap_frames(seconds=8.0) == 192
    assert gc.snap_frames(seconds=10.0) == 243
    assert gc.snap_frames(seconds=15.0) == 362
    for val in (124, 192, 243, 362):
        assert (val - 5) % 17 == 0


def test_snap_dim_enforces_multiples_of_32():
    assert gc.snap_dim(1344) == 1344
    assert gc.snap_dim(720) == 704
    assert gc.snap_dim(100) == 256


def test_required_assets_by_quality_and_mode():
    hero = mm.required_assets_for_recipe({"mode": "t2va", "speed": "full_20"})
    assert hero == ["fl2va_unpruned", "text_encoder", "video_vae_fp16", "audio_vae"]

    pruned_2k = mm.required_assets_for_recipe({"mode": "t2va", "speed": "flex_6", "quality": "pruned", "upscale_2k": True})
    assert "fl2va_pruned" in pruned_2k
    assert "video_vae_int8" in pruned_2k
    assert "lora_flex_fl2va" in pruned_2k
    assert {"upscaler_3d", "regen_2k_lora", "sharp_curve", "fast_vae_24l"}.issubset(set(pruned_2k))

    unpruned_2k = mm.required_assets_for_recipe({"mode": "t2va", "speed": "full_20", "quality": "unpruned", "upscale_2k": True})
    assert "sharp_curve" not in unpruned_2k
    assert {"upscaler_3d", "regen_2k_lora", "fast_vae_24l"}.issubset(set(unpruned_2k))

    ref = mm.required_assets_for_recipe({"mode": "ref2va", "speed": "turbo_8", "quality": "bf16"})
    assert "ref2va_bf16" in ref and "lora_turbo_ref2va" in ref and "fl2va_unpruned" not in ref


def test_compile_wires_sol_attn_and_rejects_broken_pdd8():
    with pytest.raises(ValueError, match="pdd_8"):
        gc.compile_recipe({"mode": "t2va", "speed": "pdd_8", "prompt": "glacier"})

    wf = gc.compile_recipe({"mode": "t2va", "speed": "full_20", "quality": "unpruned", "prompt": "glacier"})
    classes = [n["class_type"] for n in wf.values()]
    assert "MiniMaxH3FusedModulation" in classes
    assert "MiniMaxH3ChunkFeedForward" in classes
    assert "MiniMaxH3MemoryEfficientSolAttentionPatch" in classes
    sol = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3MemoryEfficientSolAttentionPatch")
    assert sol["inputs"]["tau"] == 1.0
    assert sol["inputs"]["sink_conditioning"] == "exact_kv"
    assert sol["inputs"]["dense_blocks"] == "0-1,-1"
    assert wf["1"]["inputs"]["unet_name"] == "minimax_h3_fl2va_int8_convrot.safetensors"
    assert wf["3"]["inputs"]["vae_name"] == "minimax_h3_video_vae_fp16.safetensors"

    wf_no_sol = gc.compile_recipe({"mode": "t2va", "speed": "full_20", "sol_attn": False, "prompt": "glacier"})
    assert "MiniMaxH3MemoryEfficientSolAttentionPatch" not in [n["class_type"] for n in wf_no_sol.values()]


def test_compile_t2va_with_lora_and_2k_uses_verified_rdh9616_nodes():
    wf = gc.compile_recipe(
        {
            "mode": "t2va",
            "speed": "flex_6",
            "quality": "pruned",
            "prompt": "integrated_multimodal_description: [Shot 1] Glacier cracks.",
            "frames": 362,
            "width": 1344,
            "height": 768,
            "upscale_2k": True,
        },
        resolved_loras=[{"filename": "h3-realism-people-t2v-i2v-r2v.safetensors", "strength": 0.7}],
    )
    classes = [n["class_type"] for n in wf.values()]
    assert "SaveLatent" not in classes
    assert "MiniMaxH3ImageToVideo" in classes
    assert "OpenH3RegenLora" in classes
    assert "OpenH3RegenUpscale" in classes
    assert "OpenH3RegenRefineLatent" in classes
    assert "OpenH3RegenSigmas" in classes
    assert "OpenH3RegenFastVAEDecode" in classes
    assert classes.count("LoraLoaderModelOnly") == 2

    rlora = next(n for n in wf.values() if n["class_type"] == "OpenH3RegenLora")
    assert rlora["inputs"]["curve_name"] == "sharp_curve_branches.safetensors"
    assert rlora["inputs"]["curve_table"] == "(model's own table)"
    # Audio decoder stays connected to the draft sampler, never the 2K silence-locked pass.
    adec = next(n for n in wf.values() if n["class_type"] == "VAEDecodeAudio")
    samplers = [k for k, n in wf.items() if n["class_type"] == "SamplerCustomAdvanced"]
    assert adec["inputs"]["samples"] == [samplers[0], 0]


def test_compile_ref2va_uses_exact_node_name_and_max_size():
    wf = gc.compile_recipe(
        {"mode": "ref2va", "speed": "full_20", "prompt": "subject_definitions: <Subject 1>..."},
        media_files={"ref_images": ["face.png", "outfit.png"]},
    )
    node = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")
    assert node["inputs"]["ref_image_size"] == "max"
    assert "ref_image_1" in node["inputs"] and "ref_image_2" in node["inputs"]


def test_compile_fl2va_and_l2va_require_frames():
    with pytest.raises(ValueError, match="start_image"):
        gc.compile_recipe({"mode": "i2va", "prompt": "test"})
    with pytest.raises(ValueError, match="end_image"):
        gc.compile_recipe({"mode": "l2va", "prompt": "test"})

    wf = gc.compile_recipe(
        {"mode": "fl2va", "prompt": "path"},
        media_files={"start_image": "a.png", "end_image": "b.png"},
    )
    node = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3ImageToVideo")
    assert "first_frame" in node["inputs"] and "last_frame" in node["inputs"]


def test_compile_rejects_double_distillation_loras():
    with pytest.raises(ValueError, match="Do not stack multiple step-distillation"):
        gc.compile_recipe(
            {
                "mode": "t2va",
                "speed": "flex_6",
                "prompt": "test",
                "loras": [{"catalog": "lora_turbo_fl2va", "strength": 1.0}],
            }
        )


def test_turbo_uses_euler_and_full_uses_res_multistep():
    wf_t = gc.compile_recipe({"mode": "t2va", "speed": "turbo_8", "prompt": "test"})
    s_t = next(n for n in wf_t.values() if n["class_type"] == "KSamplerSelect")
    assert s_t["inputs"]["sampler_name"] == "euler"

    wf_f = gc.compile_recipe({"mode": "t2va", "speed": "full_20", "prompt": "test"})
    s_f = next(n for n in wf_f.values() if n["class_type"] == "KSamplerSelect")
    assert s_f["inputs"]["sampler_name"] == "res_multistep"


def test_parse_lora_arg_all_sources():
    assert h3_runpod.parse_lora_arg("catalog:lora_realism_people:0.7") == {"catalog": "lora_realism_people", "strength": 0.7}
    assert h3_runpod.parse_lora_arg("hf:fal/repo:model.safetensors:0.65") == {"source": "hf", "repo": "fal/repo", "file": "model.safetensors", "strength": 0.65}
    assert h3_runpod.parse_lora_arg("r2:loras/custom.safetensors:0.8") == {"source": "r2", "key": "loras/custom.safetensors", "strength": 0.8}
    assert h3_runpod.parse_lora_arg("civitai:12345:0.9") == {"source": "civitai", "version_id": "12345", "strength": 0.9}
    with pytest.raises(ValueError):
        h3_runpod.parse_lora_arg("invalid")


def test_handler_recipe_dispatch_mocked(tmp_path: Path):
    fake_mp4 = tmp_path / "out.mp4"
    fake_mp4.write_bytes(b"fake-mp4-data")

    with (
        mock.patch.object(handler, "COMFY_DIR", tmp_path),
        mock.patch.object(handler, "wait_for_comfy"),
        mock.patch.object(
            handler,
            "ensure_catalog_assets_parallel",
            side_effect=lambda keys, r, max_workers=4: [
                {"key": k, "filename": mm.MODEL_CATALOG[k].filename, "cache_hit": True, "download_s": 0.0}
                for k in keys
            ],
        ),
        mock.patch.object(handler, "_run_comfy_workflow", return_value=(fake_mp4, 12.3)),
        mock.patch.object(handler, "extract_last_frame", return_value=None),
        mock.patch.object(handler, "probe_video", return_value={"duration_s": 5.17, "nb_frames": 124}),
        mock.patch.object(handler, "relay_config", return_value=("", "")),
        mock.patch.object(handler, "_gpu_summary", return_value={"gpu": "Mock RTX PRO 6000", "disk_free_gb": 80.0}),
    ):
        res = handler.handle_job({"id": "job1", "input": {"action": "recipe", "mode": "t2va", "prompt": "test shot"}})
        assert res["delivery"] == "base64"
        assert res["gen_s"] == 12.3
        assert res["probe"]["nb_frames"] == 124
        assert len(res["downloads"]) == 4
        assert res["downloads"][0]["key"] == "fl2va_unpruned"


def test_run_comfy_workflow_interrupts_on_timeout(tmp_path: Path):
    calls: list[str] = []

    def fake_http(url: str, body=None, timeout: int = 30):
        calls.append(url)
        if url.endswith("/prompt"):
            return {"prompt_id": "p-timeout"}
        return {}

    with (
        mock.patch.object(handler, "COMFY_DIR", tmp_path),
        mock.patch.object(handler, "_start_ws_progress_logger", return_value=None),
        mock.patch.object(handler, "_http_json", side_effect=fake_http),
    ):
        with pytest.raises(TimeoutError, match="p-timeout"):
            handler._run_comfy_workflow({"1": {"class_type": "UNETLoader"}}, timeout_s=0)
    assert any(u.endswith("/interrupt") for u in calls)

