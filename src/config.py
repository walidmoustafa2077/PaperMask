"""Strict configuration loading: unknown keys are errors, not silent no-ops."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.utils.size import size_wh


class ConfigError(ValueError):
    """Raised when a config file does not match the schema."""


SCHEMA: dict[str, Any] = {
    "seed": int,
    "data": {
        "root": str,
        "img_size": "size",
        "num_workers": int,
        "augment": bool,
        "framing": bool,
    },
    "model": {
        "backbone": str,
        "pretrained": bool,
        "fpn_channels": int,
        "heatmap_size": "size",
        "sigma": float,
    },
    "train": {
        "output_dir": str,
        "batch_size": int,
        "epochs": int,
        "lr": float,
        "weight_decay": float,
        "warmup_epochs": int,
        "grad_clip": float,
        "amp": bool,
        "early_stop_patience": int,
        "save_best_only": bool,
        "log_interval": int,
    },
    "loss": {
        "heatmap_weight": float,
        "offset_weight": float,
    },
}


# Optional keys with a default, so older checkpoints (whose config predates the
# key) still validate. They are accepted by the schema but not required.
DEFAULTS: dict[str, dict[str, Any]] = {
    "data": {"framing": False},
}


def _check(node: dict, schema: dict, prefix: str = "") -> None:
    for key in node:
        if key not in schema:
            raise ConfigError(f"unknown key: {prefix}{key}")
    for key, expected in schema.items():
        path = f"{prefix}{key}"
        if key not in node:
            raise ConfigError(f"missing key: {path}")
        value = node[key]
        if isinstance(expected, dict):
            if not isinstance(value, dict):
                raise ConfigError(f"{path} must be a mapping, got {type(value).__name__}")
            _check(value, expected, f"{path}.")
        elif expected == "size":
            ok = (isinstance(value, int) and not isinstance(value, bool)) or (
                isinstance(value, (list, tuple)) and len(value) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
            )
            if not ok:
                raise ConfigError(
                    f"{path} must be an int or [width, height], got {value!r}"
                )
        else:
            if expected is int and isinstance(value, bool):
                raise ConfigError(f"{path} must be int, got bool")
            if not isinstance(value, expected):
                raise ConfigError(
                    f"{path} must be {expected.__name__}, got {type(value).__name__}"
                )


def validate(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ConfigError("config root must be a mapping")
    for section, defaults in DEFAULTS.items():
        node = cfg.get(section)
        if isinstance(node, dict):
            for key, value in defaults.items():
                node.setdefault(key, value)
    _check(cfg, SCHEMA)
    img_w, img_h = size_wh(cfg["data"]["img_size"])
    hm_w, hm_h = size_wh(cfg["model"]["heatmap_size"])
    if img_w % hm_w or img_h % hm_h:
        raise ConfigError(
            f"data.img_size ({img_w}x{img_h}) must be divisible by "
            f"model.heatmap_size ({hm_w}x{hm_h})")
    if img_w // hm_w != img_h // hm_h:
        raise ConfigError(
            "data.img_size and model.heatmap_size must share one stride on "
            f"both axes, got {img_w // hm_w} and {img_h // hm_h}")
    if cfg["model"]["sigma"] <= 0:
        raise ConfigError("model.sigma must be > 0")
    return cfg


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return validate(cfg)
