"""Unit tests for MiniMax-H3 graph compiler, model manager, handler, and CLI client."""

from __future__ import annotations

import json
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


def test_required_assets_minimal_t2va_vs_full_stack():
    minimal = mm.required_assets_for_recipe({"mode": "t2va", "speed": "full_20"})
    assert minimal == ["fl2va", "text_encoder", "video_vae", "audio_vae"]

    pdd_2k = mm.required_assets_for_recipe({"mode": "t2va", "speed": "pdd_8", "upscale_2k": True})
    assert "lora_pdd_fl2va" in pdd_2k
    assert {"upscaler_3d", "regen_2k_lora", "sharp_curve", "fast_vae_24l"}.issubset(set(pdd_2k))

    ref = mm.required_assets_for_recipe({"mode": "ref2va", "speed": "pdd_8"})
    assert "ref2va" in ref and "lora_pdd_ref2va" in ref and "fl2va" not in ref


def test_compile_t2va_with_lora_and_2k_skips_savelatent():
    wf = gc.compile_recipe(
        {
            "mode": "t2va",
            "speed": "pdd_8",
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
    assert "AILab_OpenH3_Regenerate_2K" in classes
    assert classes.count("LoraLoaderModelOnly") == 2

    regen = next(n for n in wf.values() if n["class_type"] == "AILab_OpenH3_Regenerate_2K")
    assert regen["inputs"]["lock_audio"] is True
    assert regen["inputs"]["sharp_curve"] is True


def test_compile_ref2va_sets_ref_image_size_max():
    wf = gc.compile_recipe(
        {"mode": "ref2va", "speed": "full_20", "prompt": "subject_definitions: <Subject 1>..."},
        media_files={"ref_images": ["face.png", "outfit.png"]},
    )
    node = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3RefToVideo")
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
                "speed": "pdd_8",
                "prompt": "test",
                "loras": [{"catalog": "lora_turbo_8step", "strength": 1.0}],
            }
        )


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
        mock.patch.object(handler, "ensure_catalog_asset", side_effect=lambda k, r: {"key": k, "filename": mm.MODEL_CATALOG[k].filename, "cache_hit": True, "download_s": 0.0}),
        mock.patch.object(handler, "_run_comfy_workflow", return_value=(fake_mp4, 12.3)),
        mock.patch.object(handler, "extract_last_frame", return_value=None),
        mock.patch.object(handler, "probe_video", return_value={"duration_s": 5.17, "nb_frames": 124}),
        mock.patch.object(handler, "relay_config", return_value=("", "")),
        mock.patch.object(handler, "_gpu_summary", return_value={"gpu": "Mock L40S", "disk_free_gb": 80.0}),
    ):
        res = handler.handle_job({"id": "job1", "input": {"action": "recipe", "mode": "t2va", "prompt": "test shot"}})
        assert res["delivery"] == "base64"
        assert res["gen_s"] == 12.3
        assert res["probe"]["nb_frames"] == 124
        assert len(res["downloads"]) == 4
