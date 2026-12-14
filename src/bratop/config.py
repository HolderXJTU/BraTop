"""YAML configuration loading, inheritance, and validation."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import yaml
from .provenance import digest_json


def merge(base, update):
    out = deepcopy(base)
    for key, value in update.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else deepcopy(value)
    return out


def load_config(path, overrides=(), _parents=()):
    path = Path(path).resolve()
    if path in _parents:
        raise ValueError(f"Cyclic config inheritance: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Config must be a mapping")
    parent = data.pop("extends", None)
    if parent:
        data = merge(load_config(path.parent / parent, _parents=(*_parents, path)), data)
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep:
            raise ValueError("Overrides require dotted.key=value")
        cursor = data; parts = key.split(".")
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                raise KeyError(key)
            cursor = cursor[part]
        if parts[-1] not in cursor:
            raise KeyError(key)
        cursor[parts[-1]] = yaml.safe_load(value)
    return data


def validate_config(config, stage=None):
    stage = stage or config.get("stage", "train")
    missing = []
    required = ["seed", "encoder.num_heads", "optimizer.lr", "optimizer.betas", "training.batch_size"]
    if stage == "pretrain":
        required += ["mae.decoder_dim", "mae.decoder_depth", "mae.decoder_heads"]
    else:
        required += ["loss.temperature", "model.output_dim", "model.visual_dim", "model.semantic_dim"]
        if config.get("protocol_id")=="tod_reanalysis_2026": required += ["protocol.image_plan","protocol.validation_candidates"]
    for dotted in required:
        value = config
        for part in dotted.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if value is None:
            missing.append(dotted)
    if missing:
        raise ValueError("Missing required run parameters: " + ", ".join(missing))
    enc = config["encoder"]
    if enc["embed_dim"] % enc["num_heads"]:
        raise ValueError("Encoder embed_dim must be divisible by num_heads")
    betas = config["optimizer"]["betas"]
    if len(betas) != 2 or any(not 0 <= x < 1 for x in betas):
        raise ValueError("AdamW requires TWO beta values in [0,1)")
    if config["training"]["batch_size"] < 1 or config["training"]["epochs"] < 1 or config["optimizer"]["lr"] <= 0:
        raise ValueError("epochs, batch_size and learning rate must be positive")
    if stage != "pretrain" and config["loss"]["temperature"] <= 0:
        raise ValueError("temperature must be positive")
    if config["training"].get("scheduler", "constant") not in ("constant", "cosine"):
        raise ValueError("scheduler must be constant or cosine")
    if config.get("protocol_id")=="tod_reanalysis_2026":
        p=config["protocol"]
        if p["split_seed"]!=2026 or p["validation_candidate_count"]!=420 or p["main_test_candidate_count"]!=420 or p["refit_with_validation"] or p["test_repeat_averaging"]:
            raise ValueError("Config contradicts named TOD reanalysis protocol")
        if config["training"]["selection_metric"]!="validation_top1" or config["training"]["selection_tie_break"]!="earlier_epoch": raise ValueError("Protocol selects validation Top-1, earlier epoch on ties")
    return {"valid": True, "stage": stage, "fingerprint": digest_json(config)}
