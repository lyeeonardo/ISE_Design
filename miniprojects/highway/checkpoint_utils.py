from __future__ import annotations

from typing import Any


def make_checkpoint(
    state_dict: dict[str, Any],
    model_name: str,
    class_to_id: dict[str, int],
    epoch: int,
    val_f1: float,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "state_dict": state_dict,
        "model_name": model_name,
        "class_to_id": dict(class_to_id),
        "epoch": int(epoch),
        "val_f1": float(val_f1),
    }


def split_checkpoint(checkpoint: Any, fallback_model_name: str) -> tuple[dict[str, Any], str, dict[str, int] | None]:
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model_name = str(checkpoint.get("model_name") or fallback_model_name)
        class_to_id = checkpoint.get("class_to_id")
        if class_to_id is not None:
            class_to_id = {str(k): int(v) for k, v in class_to_id.items()}
        return checkpoint["state_dict"], model_name, class_to_id

    return checkpoint, fallback_model_name, None
