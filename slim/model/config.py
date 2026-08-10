"""Public-to-runtime model configuration helpers."""

from __future__ import annotations

import dataclasses
from copy import deepcopy
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def _container(config: Any) -> dict:
    if isinstance(config, (str, Path)):
        config = OmegaConf.load(config)
    if isinstance(config, DictConfig):
        return OmegaConf.to_container(config, resolve=True)
    return deepcopy(config)


def validate_public_config(config: Any) -> dict:
    """Return a resolved public SLIM config or reject unsupported schemas."""

    data = _container(config)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a mapping config, got {type(data).__name__}")
    required = {"model", "data", "training"}
    missing = sorted(required.difference(data))
    if missing:
        raise ValueError(
            "Expected the public SLIM config schema with model/data/training; "
            f"missing={missing}"
        )
    return data


def to_runtime_config(config: Any) -> DictConfig:
    """Compile the public SLIM schema into the model's stable runtime layout."""

    data = validate_public_config(config)
    model = deepcopy(data["model"])
    dataset = deepcopy(data["data"])
    training = deepcopy(data["training"])
    if "sources" in dataset:
        dataset["data_sources"] = dataset.pop("sources")

    transformer = model.pop("transformer")
    vision = model.pop("vision_encoder")
    ema = model.pop("ema", {"enabled": True, "momentum": 0.999})

    action_model = {
        "use_future_image_condition": bool(training["stage"] == 1),
        "use_language_condition": model.pop("use_language_condition", True),
        "language_encoder_path": model.pop("language_encoder_path", None),
        "offline_lang_emb_root": model.pop("language_cache", None),
        "max_lang_tokens": model.pop("max_language_tokens", 32),
        "language_embedding_dim": model.pop("language_embedding_dim", 512),
        "action_dim": model.pop("action_dim"),
        "state_dim": model.pop("state_dim"),
        "action_horizon": model.pop("action_horizon"),
        "action_model_type": "DiT-B",
        "repeated_diffusion_steps": model.pop("repeated_diffusion_steps", 1),
        "num_inference_timesteps": model.pop("inference_steps", 4),
        "mot": {
            "task_mode": training.pop("objective"),
            **transformer,
        },
        "diffusion_model_cfg": {
            "cross_attention_dim": transformer["hidden_dim"],
            "output_dim": model.pop("decoder_hidden_dim", 1024),
        },
    }
    if action_model["language_encoder_path"] is None:
        action_model.pop("language_encoder_path")
    if action_model["offline_lang_emb_root"] is None:
        action_model.pop("offline_lang_emb_root")

    runtime = {
        "run_id": data.get("run", {}).get("name", "slim"),
        "run_id_auto_timestamp": data.get("run", {}).get("timestamp", True),
        "run_root_dir": data.get("run", {}).get("root", "checkpoints"),
        "seed": data.get("seed", 42),
        "trackers": data.get("logging", {}).get("trackers", ["jsonl"]),
        "wandb_entity": data.get("logging", {}).get("entity"),
        "wandb_project": data.get("logging", {}).get("project", "slim"),
        "is_debug": data.get("debug", False),
        "framework": {
            "name": "SLIM",
            "dino": vision,
            "ema": ema,
            "action_model": action_model,
        },
        "datasets": {"vla_data": dataset},
        "trainer": training,
    }
    runtime["trainer"].pop("stage", None)
    return OmegaConf.create(runtime)


def merge_runtime_defaults(defaults_type, config):
    config = to_runtime_config(config)
    defaults = OmegaConf.create(dataclasses.asdict(defaults_type()))
    config.framework = OmegaConf.merge(defaults, config.get("framework", {}))
    return config
