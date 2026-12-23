import os
import json
import math
from typing import Optional, Any, Dict

import torch


def dtype_from_str(s: str):
    s = (s or "float32").lower()
    if s == "float16":
        return torch.float16
    if s == "bfloat16":
        return torch.bfloat16
    return torch.float32


def safe_float(x, default=float("nan")):
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def safe_ppl(loss: Optional[float]) -> float:
    if loss is None:
        return float("nan")
    try:
        loss = float(loss)
        if math.isnan(loss):
            return float("nan")
        if loss > 100:
            return float("inf")
        return float(math.exp(loss))
    except Exception:
        return float("nan")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def dump_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def count_parameters(model) -> Dict[str, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    print(f"Total parameters: {total_params:,}", flush=True)
    print(f"Trainable parameters: {trainable_params:,}", flush=True)
    print(f"Non-trainable parameters: {non_trainable_params:,}", flush=True)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "non_trainable_params": int(non_trainable_params),
    }