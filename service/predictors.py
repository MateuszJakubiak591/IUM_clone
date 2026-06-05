from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Prediction:
    aspect: str
    sentiment: str
    aspect_score: float | None = None
    sentiment_score: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class ModelNotReadyError(RuntimeError):
    pass


def _as_texts(sentences: Iterable[str]) -> list[str]:
    return [str(sentence) for sentence in sentences]


def _max_predict_proba(estimator, texts: list[str]) -> list[float | None]:
    if not hasattr(estimator, "predict_proba"):
        return [None] * len(texts)
    probabilities = estimator.predict_proba(texts)
    return [float(max(row)) for row in probabilities]


class BaselinePredictor:
    name = "baseline"

    def __init__(self, aspect_path: Path, sentiment_path: Path):
        self.aspect_path = aspect_path
        self.sentiment_path = sentiment_path
        self.aspect_pipeline = None
        self.sentiment_pipeline = None

    def is_configured(self) -> bool:
        return self.aspect_path.exists() and self.sentiment_path.exists()

    @property
    def is_loaded(self) -> bool:
        return self.aspect_pipeline is not None and self.sentiment_pipeline is not None

    def load(self) -> None:
        if not self.is_configured():
            raise ModelNotReadyError(
                "Baseline model files not found. Expected "
                f"{self.aspect_path} and {self.sentiment_path}."
            )

        import joblib

        self.aspect_pipeline = joblib.load(self.aspect_path)
        self.sentiment_pipeline = joblib.load(self.sentiment_path)

    def predict(self, sentences: Iterable[str]) -> list[Prediction]:
        if not self.is_loaded:
            self.load()

        texts = _as_texts(sentences)
        aspects = self.aspect_pipeline.predict(texts)
        sentiments = self.sentiment_pipeline.predict(texts)
        aspect_scores = _max_predict_proba(self.aspect_pipeline, texts)
        sentiment_scores = _max_predict_proba(self.sentiment_pipeline, texts)

        return [
            Prediction(
                aspect=str(aspect),
                sentiment=str(sentiment),
                aspect_score=aspect_score,
                sentiment_score=sentiment_score,
            )
            for aspect, sentiment, aspect_score, sentiment_score in zip(
                aspects, sentiments, aspect_scores, sentiment_scores
            )
        ]


class TransformerTargetPredictor:
    name = "target"

    def __init__(self, model_dir: Path, batch_size: int = 16):
        self.model_dir = model_dir
        self.aspect_dir = model_dir / "aspect_model"
        self.sentiment_dir = model_dir / "sentiment_model"
        self.batch_size = batch_size

        self.torch = None
        self.device = None
        self.aspect_model = None
        self.aspect_tokenizer = None
        self.aspect_id2label: dict[int, str] | None = None
        self.sentiment_model = None
        self.sentiment_tokenizer = None
        self.sentiment_id2label: dict[int, str] | None = None

    def is_configured(self) -> bool:
        return self.aspect_dir.exists() and self.sentiment_dir.exists()

    @property
    def is_loaded(self) -> bool:
        return self.aspect_model is not None and self.sentiment_model is not None

    def load(self) -> None:
        if not self.is_configured():
            raise ModelNotReadyError(
                "Target transformer directories not found. Expected "
                f"{self.aspect_dir} and {self.sentiment_dir}."
            )

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.aspect_tokenizer = AutoTokenizer.from_pretrained(str(self.aspect_dir))
        self.aspect_model = AutoModelForSequenceClassification.from_pretrained(
            str(self.aspect_dir)
        )
        self.aspect_model.to(self.device)
        self.aspect_model.eval()
        self.aspect_id2label = self._load_id2label(self.aspect_dir, self.aspect_model)

        self.sentiment_tokenizer = AutoTokenizer.from_pretrained(str(self.sentiment_dir))
        self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(
            str(self.sentiment_dir)
        )
        self.sentiment_model.to(self.device)
        self.sentiment_model.eval()
        self.sentiment_id2label = self._load_id2label(
            self.sentiment_dir, self.sentiment_model
        )

    @staticmethod
    def _load_id2label(model_dir: Path, model) -> dict[int, str]:
        id2label_path = model_dir / "id2label.json"
        if id2label_path.exists():
            with id2label_path.open("r", encoding="utf-8") as file:
                raw = json.load(file)
            return {int(key): str(value) for key, value in raw.items()}
        return {int(key): str(value) for key, value in model.config.id2label.items()}

    @staticmethod
    def _make_sentiment_input(sentences: list[str], aspects: list[str]) -> list[str]:
        return [
            f"aspect: {aspect}. review: {sentence}"
            for sentence, aspect in zip(sentences, aspects)
        ]

    def _predict_single(
        self,
        model,
        tokenizer,
        id2label: dict[int, str],
        texts: list[str],
    ) -> tuple[list[str], list[float]]:
        labels: list[str] = []
        scores: list[float] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}

            with self.torch.no_grad():
                outputs = model(**encoded)
                probabilities = self.torch.softmax(outputs.logits, dim=-1)
                batch_scores, prediction_ids = self.torch.max(probabilities, dim=-1)

            for prediction_id, score in zip(prediction_ids, batch_scores):
                labels.append(id2label[int(prediction_id.detach().cpu())])
                scores.append(float(score.detach().cpu()))

        return labels, scores

    def predict(self, sentences: Iterable[str]) -> list[Prediction]:
        if not self.is_loaded:
            self.load()

        texts = _as_texts(sentences)
        aspects, aspect_scores = self._predict_single(
            self.aspect_model,
            self.aspect_tokenizer,
            self.aspect_id2label,
            texts,
        )
        sentiment_inputs = self._make_sentiment_input(texts, aspects)
        sentiments, sentiment_scores = self._predict_single(
            self.sentiment_model,
            self.sentiment_tokenizer,
            self.sentiment_id2label,
            sentiment_inputs,
        )

        return [
            Prediction(
                aspect=aspect,
                sentiment=sentiment,
                aspect_score=aspect_score,
                sentiment_score=sentiment_score,
            )
            for aspect, sentiment, aspect_score, sentiment_score in zip(
                aspects, sentiments, aspect_scores, sentiment_scores
            )
        ]


class ModelRegistry:
    def __init__(
        self,
        baseline: BaselinePredictor,
        target: TransformerTargetPredictor,
    ):
        self._models = {
            baseline.name: baseline,
            target.name: target,
        }

    def predict(self, model_name: str, sentences: Iterable[str]) -> list[Prediction]:
        if model_name not in self._models:
            raise KeyError(f"Unknown model: {model_name}")
        return self._models[model_name].predict(sentences)

    def status(self) -> dict:
        return {
            name: {
                "configured": model.is_configured(),
                "loaded": model.is_loaded,
            }
            for name, model in self._models.items()
        }

