import os
from pathlib import Path

import pytest

from slim.config import load_config
from slim.model.config import to_runtime_config
from slim.training.common import pin_run_to_resume_state


ROOT = Path(__file__).parents[1]
os.environ.setdefault("LIBERO_DATA_ROOT", "/tmp/libero")
os.environ.setdefault("DINOV2_MODEL_DIR", "/tmp/dinov2")
os.environ.setdefault("T5_MODEL_DIR", "/tmp/t5")


def test_public_config_compiles_to_runtime_schema():
    public = load_config(ROOT / "configs/libero/stage1_idm0125_fdm1_h8.yaml")
    runtime = to_runtime_config(public)
    assert runtime.datasets.vla_data.data_sources[0].data_mix == "libero_all_90"
    assert runtime.framework.name == "SLIM"
    assert runtime.framework.action_model.mot.task_mode == "idm_fdm"
    assert runtime.framework.action_model.action_horizon == 8


def test_non_public_config_schema_is_rejected():
    with pytest.raises(ValueError, match="public SLIM config schema"):
        to_runtime_config({"framework": {}, "datasets": {}, "trainer": {}})


def test_ablation_inheritance():
    config = load_config(
        ROOT / "configs/libero/ablations/stage1_fdm_only_h8.yaml"
    )
    assert config.training.objective == "fdm"
    assert config.model.transformer.idm_loss_weight == 0.0
    assert config.model.transformer.fdm_loss_weight == 1.0


def test_canonical_stage_specific_data_and_diffusion_settings():
    stage1 = load_config(ROOT / "configs/libero/stage1_idm0125_fdm1_h8.yaml")
    stage1_frames = load_config(
        ROOT / "configs/libero/stage1_idm0125_fdm1_h8_frames.yaml"
    )
    stage2 = load_config(ROOT / "configs/libero/stage2_policy_h8_40ep.yaml")
    stage2_frames = load_config(
        ROOT / "configs/libero/stage2_policy_h8_40ep_frames.yaml"
    )
    stage2_video = load_config(
        ROOT / "configs/libero/stage2_policy_h8_40ep_video.yaml"
    )
    stage2_with_ema = load_config(
        ROOT / "configs/libero/ablations/stage2_with_ema_h8_40ep.yaml"
    )

    assert stage1.model.vision_encoder.vision_condition_mode == "dense_patch"
    assert stage2.model.vision_encoder.vision_condition_mode == "dense_patch"
    assert stage1.model.repeated_diffusion_steps == 1
    assert stage2.model.repeated_diffusion_steps == 4
    assert stage1.model.transformer.idm_loss_weight == 0.125
    assert stage1.data.video_backend == "torchvision_av"
    assert stage1_frames.data.video_backend == "frames"
    assert stage2.data.video_backend == "torchvision_av"
    assert stage2_frames.data.video_backend == "frames"
    assert stage2_video.data.video_backend == "torchvision_av"
    assert stage1.model.ema.enabled is True
    assert stage2.model.ema.enabled is False
    assert list(stage2.resume_skip_prefixes) == [
        "ema_vision_encoder.",
        "_ema_fp32_",
    ]
    assert stage2_with_ema.model.ema.enabled is True


def test_explicit_resume_reuses_original_run(tmp_path):
    config = load_config(ROOT / "configs/libero/stage2_policy_h8_40ep.yaml")
    state = tmp_path / "run_001" / "states" / "step_00001000"
    state.mkdir(parents=True)
    pin_run_to_resume_state(config, state)
    assert config.run.root == str(tmp_path)
    assert config.run.name == "run_001"
    assert config.run.timestamp is False
