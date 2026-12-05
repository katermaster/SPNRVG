"""Strict YAML configuration with relative inheritance and portable paths."""

import copy
import math
import os
from pathlib import Path

import yaml

DEFAULTS = {
    "name": "full",
    "paths": {
        "vc_repo": "external/VideoCrafter",
        "vc_config": "external/VideoCrafter/configs/inference_t2v_512_v2.0.yaml",
        "weights": "checkpoints/VideoCrafter2/model.ckpt",
        "data_root": "data",
        "train_manifest": "data/manifests/train.jsonl",
        "val_manifest": "data/manifests/val.jsonl",
        "test_manifest": "data/manifests/test.jsonl",
        "train_clips": "data/clips/train.jsonl",
        "val_clips": "data/clips/val.jsonl",
        "output": "runs/full",
    },
    "video": {"frames": 16, "fps": 8, "height": 320, "width": 512},
    "adapter": {"gamma_max": 1.0, "spatial": False},
    "train": {
        "updates": 500,
        "accumulation": 4,
        "lr": 1e-4,
        "weight_decay": 0.01,
        "seed": 42,
        "eval_every": 100,
        "val_repeats": 3,
        "save_every": 100,
        "lambda_spec": 0.1,
        "lambda_temp": 0.1,
        "condition_dropout": 0.1,
        "grad_clip": 1.0,
        "precision": "bf16",
        "deterministic": False,
    },
    "sample": {"steps": 50, "eta": 0.0, "guidance": 7.5, "gamma_factor": 0.5, "precision": "bf16"},
}


def merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if key not in result:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(result[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected mapping: {key}")
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path, seen=None):
    path = Path(path).resolve()
    seen = set() if seen is None else set(seen)
    if path in seen:
        raise ValueError("Cyclic config inheritance")
    seen.add(path)
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Configuration must be a YAML mapping")
    parent = value.pop("extends", None)
    base = load_config(path.parent / parent, seen) if parent else DEFAULTS
    config = merge(base, value)
    for key, item in config["paths"].items():
        item = os.path.expandvars(str(item))
        if "$" in item:
            raise ValueError(f"Unresolved environment variable in paths.{key}")
        config["paths"][key] = item
    validate(config)
    return config


def validate(c):
    v, t, a, s = c["video"], c["train"], c["adapter"], c["sample"]
    for key in ("frames", "fps", "height", "width"):
        if not isinstance(v[key], int) or isinstance(v[key], bool) or v[key] <= 0:
            raise ValueError(f"video.{key} must be a positive integer")
    if v["frames"] != 16 or v["height"] % 8 or v["width"] % 8:
        raise ValueError("Native VideoCrafter2 requires 16 frames; dimensions must be multiples of 8")
    for key in ("updates", "accumulation", "eval_every", "val_repeats", "save_every"):
        if not isinstance(t[key], int) or isinstance(t[key], bool) or t[key] <= 0:
            raise ValueError(f"train.{key} must be a positive integer")
    for section, keys in (
        (t, ("lr", "weight_decay", "lambda_spec", "lambda_temp", "grad_clip")),
        (a, ("gamma_max",)),
        (s, ("gamma_factor", "eta", "guidance")),
    ):
        for key in keys:
            if (
                not isinstance(section[key], (float, int))
                or not math.isfinite(section[key])
                or section[key] < 0
            ):
                raise ValueError(f"Invalid nonnegative number: {key}")
    if (
        not isinstance(t["condition_dropout"], (int, float))
        or not 0 <= t["condition_dropout"] <= 1
        or t["lr"] <= 0
        or t["grad_clip"] <= 0
    ):
        raise ValueError("Invalid dropout, learning rate, or gradient clipping")
    if not isinstance(t["seed"], int) or isinstance(t["seed"], bool) or not 0 <= t["seed"] < 2**31:
        raise ValueError("seed must be an integer in [0,2**31)")
    if not isinstance(a["spatial"], bool) or not isinstance(t["deterministic"], bool):
        raise ValueError("spatial and deterministic must be booleans")
    if (
        not isinstance(s["steps"], int)
        or isinstance(s["steps"], bool)
        or not 2 <= s["steps"] <= 500
        or 1000 % s["steps"]
    ):
        raise ValueError("Pinned uniform DDIM requires steps dividing 1000, between 2 and 500")
    if s["gamma_factor"] > 1:
        raise ValueError("gamma_factor must be in [0,1] for the released protocol")
    if t["precision"] not in ("bf16", "fp32") or s["precision"] not in ("bf16", "fp32"):
        raise ValueError("Supported precision modes: bf16, fp32")
