from __future__ import annotations

import hashlib


BASELINE = "baseline"
TARGET = "target"
MODEL_NAMES = (BASELINE, TARGET)


def choose_variant(routing_key: str, target_traffic: float, salt: str) -> str:
    """Return a stable A/B assignment for a request or client key."""
    digest = hashlib.sha256(f"{salt}:{routing_key}".encode("utf-8")).hexdigest()
    bucket = int(digest[:12], 16) / float(0xFFFFFFFFFFFF)
    return TARGET if bucket < target_traffic else BASELINE

