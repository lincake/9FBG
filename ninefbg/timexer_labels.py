"""Torch-free TimeXer point-label decoding helpers."""
from __future__ import annotations

POINT_CLASS_COUNT = 26
NO_CONTACT_CLASS = 25
POINT_LABELS = [f"P{index:02d}" for index in range(1, 26)] + ["NO_CONTACT"]


def decode_point_logits(logits, *, minimum_confidence=0.0):
    """Decode one 26-class logit vector without operator-target leakage."""
    import numpy as np
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    if len(values) != POINT_CLASS_COUNT or not np.isfinite(values).all():
        raise ValueError("TimeXer 点位 logits 必须为 26 个有限值")
    shifted = values - values.max()
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum()
    index = int(probabilities.argmax())
    confidence = float(probabilities[index])
    return {"class_index": index,
            "point_id": None if index == NO_CONTACT_CLASS else POINT_LABELS[index],
            "contact": index != NO_CONTACT_CLASS,
            "confidence": confidence,
            "accepted": confidence >= minimum_confidence,
            "labels": POINT_LABELS}
