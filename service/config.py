from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    baseline_aspect_path: Path
    baseline_sentiment_path: Path
    target_model_dir: Path
    log_path: Path
    target_traffic: float
    ab_salt: str
    shadow_predictions: bool
    max_batch_size: int
    transformer_batch_size: int


def load_settings() -> Settings:
    models_dir = Path(os.getenv("ABSA_MODELS_DIR", ROOT_DIR / "models"))
    target_model_dir = Path(
        os.getenv("ABSA_TARGET_MODEL_DIR", models_dir / "finetuned_transformer")
    )
    log_path = Path(os.getenv("ABSA_LOG_PATH", ROOT_DIR / "logs" / "ab_test.jsonl"))
    target_traffic = min(max(_float_env("ABSA_TARGET_TRAFFIC", 0.5), 0.0), 1.0)

    return Settings(
        models_dir=models_dir,
        baseline_aspect_path=Path(
            os.getenv("ABSA_BASELINE_ASPECT_PATH", models_dir / "aspect_pipeline.joblib")
        ),
        baseline_sentiment_path=Path(
            os.getenv(
                "ABSA_BASELINE_SENTIMENT_PATH",
                models_dir / "sentiment_pipeline.joblib",
            )
        ),
        target_model_dir=target_model_dir,
        log_path=log_path,
        target_traffic=target_traffic,
        ab_salt=os.getenv("ABSA_SALT", "ium-absa-stage-2"),
        shadow_predictions=_bool_env("ABSA_SHADOW_PREDICTIONS", True),
        max_batch_size=max(_int_env("ABSA_MAX_BATCH_SIZE", 32), 1),
        transformer_batch_size=max(_int_env("ABSA_TRANSFORMER_BATCH_SIZE", 16), 1),
    )

