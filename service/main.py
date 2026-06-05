from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from service.ab_test import BASELINE, MODEL_NAMES, TARGET, choose_variant
from service.config import load_settings
from service.event_log import JsonlEventLog
from service.predictors import (
    BaselinePredictor,
    ModelNotReadyError,
    ModelRegistry,
    Prediction,
    TransformerTargetPredictor,
)


settings = load_settings()
registry = ModelRegistry(
    baseline=BaselinePredictor(
        aspect_path=settings.baseline_aspect_path,
        sentiment_path=settings.baseline_sentiment_path,
    ),
    target=TransformerTargetPredictor(
        model_dir=settings.target_model_dir,
        batch_size=settings.transformer_batch_size,
    ),
)
event_log = JsonlEventLog(settings.log_path)

app = FastAPI(
    title="IUM ABSA Prediction Service",
    description="Microservice for transparent A/B serving of ABSA models.",
    version="1.0.0",
)


class Label(BaseModel):
    aspect: str | None = Field(default=None)
    sentiment: str | None = Field(default=None)


class PredictRequest(BaseModel):
    sentence: str | None = Field(default=None)
    sentences: list[str] | None = Field(default=None)
    client_id: str | None = Field(default=None)
    request_id: str | None = Field(default=None)
    actual_aspect: str | None = Field(default=None)
    actual_sentiment: str | None = Field(default=None)
    labels: list[Label] | None = Field(default=None)


class FeedbackRequest(BaseModel):
    request_id: str
    item_id: str | None = Field(default=None)
    index: int = Field(default=0, ge=0)
    actual_aspect: str | None = Field(default=None)
    actual_sentiment: str | None = Field(default=None)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_sentences(payload: PredictRequest) -> tuple[list[str], bool]:
    if payload.sentence is not None and payload.sentences is not None:
        raise HTTPException(
            status_code=400,
            detail="Use either 'sentence' or 'sentences', not both.",
        )
    if payload.sentence is not None:
        sentence = payload.sentence.strip()
        if not sentence:
            raise HTTPException(
                status_code=400, detail="'sentence' cannot be empty.")
        return [sentence], True
    if payload.sentences is not None:
        sentences = [str(sentence).strip() for sentence in payload.sentences]
        if not sentences or any(not sentence for sentence in sentences):
            raise HTTPException(
                status_code=400,
                detail="'sentences' must contain at least one non-empty string.",
            )
        if len(sentences) > settings.max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=f"Batch size limit is {settings.max_batch_size}.",
            )
        return sentences, False
    raise HTTPException(
        status_code=400, detail="Missing 'sentence' or 'sentences'.")


def _normalize_labels(payload: PredictRequest, count: int) -> list[Label]:
    if payload.labels is not None:
        if len(payload.labels) != count:
            raise HTTPException(
                status_code=400,
                detail="'labels' length must match number of input sentences.",
            )
        return payload.labels
    if count == 1:
        return [
            Label(
                aspect=payload.actual_aspect,
                sentiment=payload.actual_sentiment,
            )
        ]
    return [Label() for _ in range(count)]


def _prediction_columns(
    prediction_by_model: dict[str, list[Prediction]],
    model_name: str,
    index: int,
) -> dict[str, Any]:
    model_predictions = prediction_by_model.get(model_name)
    prediction = model_predictions[index] if model_predictions else None
    if prediction is None:
        return {
            f"{model_name}_aspect": None,
            f"{model_name}_sentiment": None,
            f"{model_name}_aspect_score": None,
            f"{model_name}_sentiment_score": None,
        }
    return {
        f"{model_name}_aspect": prediction.aspect,
        f"{model_name}_sentiment": prediction.sentiment,
        f"{model_name}_aspect_score": prediction.aspect_score,
        f"{model_name}_sentiment_score": prediction.sentiment_score,
    }


def _prediction_response(prediction: Prediction) -> dict[str, Any]:
    return {
        "aspect": prediction.aspect,
        "sentiment": prediction.sentiment,
        "aspect_score": prediction.aspect_score,
        "sentiment_score": prediction.sentiment_score,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    model_status = registry.status()
    ready = all(status["configured"] for status in model_status.values())
    return {
        "status": "ready" if ready else "models_missing",
        "models": model_status,
        "log_path": str(settings.log_path),
        "target_traffic": settings.target_traffic,
        "shadow_predictions": settings.shadow_predictions,
    }


@app.post("/absa")
def predict(payload: PredictRequest) -> dict[str, Any]:
    sentences, single_input = _normalize_sentences(payload)
    labels = _normalize_labels(payload, len(sentences))
    request_id = payload.request_id or str(uuid.uuid4())
    routing_key = payload.client_id or request_id
    variant = choose_variant(
        routing_key=routing_key,
        target_traffic=settings.target_traffic,
        salt=settings.ab_salt,
    )

    model_names = list(MODEL_NAMES) if settings.shadow_predictions else [
        variant]
    started = time.perf_counter()
    prediction_by_model: dict[str, list[Prediction]] = {}

    try:
        for model_name in model_names:
            prediction_by_model[model_name] = registry.predict(
                model_name, sentences)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Prediction failed: {exc}") from exc

    served_predictions = prediction_by_model[variant]
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    timestamp = _utc_now()

    events = []
    for index, sentence in enumerate(sentences):
        served = served_predictions[index]
        item_id = f"{request_id}:{index}"
        label = labels[index]
        event = {
            "event_type": "prediction",
            "timestamp": timestamp,
            "request_id": request_id,
            "item_id": item_id,
            "index": index,
            "client_id": payload.client_id,
            "routing_key": routing_key,
            "variant": variant,
            "sentence": sentence,
            "served_aspect": served.aspect,
            "served_sentiment": served.sentiment,
            "served_aspect_score": served.aspect_score,
            "served_sentiment_score": served.sentiment_score,
            "actual_aspect": label.aspect,
            "actual_sentiment": label.sentiment,
            "latency_ms": latency_ms,
        }
        for model_name in MODEL_NAMES:
            event.update(_prediction_columns(
                prediction_by_model, model_name, index))
        events.append(event)

    event_log.append_many(events)

    predictions = [_prediction_response(prediction)
                   for prediction in served_predictions]
    response: dict[str, Any] = {
        "request_id": request_id,
        "predictions": predictions,
    }
    if single_input:
        response["prediction"] = predictions[0]
    return response
