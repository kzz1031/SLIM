"""Optimizer grouping and CLI override helpers."""

from __future__ import annotations


def normalize_overrides(arguments: list[str]) -> list[str]:
    normalized = []
    index = 0
    while index < len(arguments):
        item = arguments[index]
        if item.startswith("--"):
            key = item[2:]
            if "=" in key:
                normalized.append(key)
            elif index + 1 < len(arguments) and not arguments[index + 1].startswith("--"):
                normalized.append(f"{key}={arguments[index + 1]}")
                index += 1
            else:
                normalized.append(f"{key}=true")
        else:
            normalized.append(item)
        index += 1
    return normalized


def build_parameter_groups(model, config):
    rates = config.training.learning_rate
    groups = {"base": [], "action_model": [], "vision_encoder": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("vision_encoder."):
            groups["vision_encoder"].append(parameter)
        elif name.startswith("action_model."):
            groups["action_model"].append(parameter)
        else:
            groups["base"].append(parameter)
    return [
        {"name": name, "params": params, "lr": float(rates[name])}
        for name, params in groups.items()
        if params
    ]
