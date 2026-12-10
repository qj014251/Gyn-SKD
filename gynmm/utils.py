from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import torch


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")


def stable_code(parts: Iterable[Any], max_length: int = 120) -> str:
    text = "__".join(str(item).replace("/", "-").replace(" ", "_") for item in parts if item is not None)
    if len(text) <= max_length:
        return text
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{text[: max_length - 14]}__{digest}"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_matching_state(model: torch.nn.Module, checkpoint_path: str | Path) -> Dict[str, int]:
    """Load only checkpoint tensors whose names and shapes match the target model."""
    payload = torch.load(checkpoint_path, map_location="cpu")
    state = payload.get("model_state", payload)
    target = model.state_dict()
    matched = {key: value for key, value in state.items() if key in target and target[key].shape == value.shape}
    missing, unexpected = model.load_state_dict(matched, strict=False)
    return {
        "matched": len(matched),
        "missing": len(missing),
        "unexpected": len(unexpected),
    }
