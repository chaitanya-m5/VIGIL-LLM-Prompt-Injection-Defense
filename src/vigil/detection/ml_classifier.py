"""Unified Prompt Injection Classifier suite (5 Classical ML + DistilBERT).

Classical models (``logistic_regression``, ``decision_tree``, ``random_forest``,
``linear_svm``, ``lightgbm``) consume:
  - Word-level TF-IDF (1-2 n-grams)
  - Character-level TF-IDF (3-5 ``char_wb`` n-grams)
  - Standard-scaled 12 engineered features from ``PromptFeatureExtractor``
combined cleanly using ``scipy.sparse.hstack`` without dense conversion.

DistilBERT (``distilbert``) consumes raw prompt text via its own pretrained
WordPiece tokenizer and fine-tuned sequence-classification head.

Missing model artifacts are handled gracefully so the gateway and dashboard
never crash before training has been run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from vigil.features.prompt_features import FEATURE_NAMES, PromptFeatureExtractor
from vigil.logging_config import get_logger

logger = get_logger("detection.ml_classifier")

CLASSICAL_MODEL_NAMES: tuple[str, ...] = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "linear_svm",
    "lightgbm",
)
ALL_MODEL_NAMES: tuple[str, ...] = CLASSICAL_MODEL_NAMES + ("distilbert",)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "linear_svm": "Linear SVM",
    "lightgbm": "LightGBM",
    "distilbert": "DistilBERT",
}


@dataclass
class ClassifierPrediction:
    model_name: str
    display_name: str
    available: bool
    label: int | None          # 0 = Benign, 1 = Malicious
    confidence: float | None   # P(malicious) in [0, 1]
    latency_ms: float | None = None
    error: str | None = None


def build_classical_feature_matrix(
    texts: Sequence[str],
    engineered_df: pd.DataFrame,
    word_vec: Any,
    char_vec: Any,
    scaler: Any,
) -> sparse.csr_matrix:
    """Combine sparse word TF-IDF, sparse char TF-IDF, and scaled 12 features."""
    X_word = word_vec.transform(texts)
    X_char = char_vec.transform(texts)
    num_vals = engineered_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    X_num_scaled = scaler.transform(num_vals)
    X_num_sparse = sparse.csr_matrix(X_num_scaled)
    return sparse.hstack([X_word, X_char, X_num_sparse], format="csr")


class ClassicalPromptClassifier:
    """Persistence and inference wrapper for one trained classical ML model."""

    def __init__(
        self,
        model_name: str,
        estimator: Any,
        word_vectorizer: Any,
        char_vectorizer: Any,
        scaler: Any,
        platt_calibrator: Any = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.model_name = model_name
        self.estimator = estimator
        self.word_vectorizer = word_vectorizer
        self.char_vectorizer = char_vectorizer
        self.scaler = scaler
        self.platt_calibrator = platt_calibrator
        self.metadata = metadata or {}

    def transform(self, texts: Sequence[str], engineered_df: pd.DataFrame) -> sparse.csr_matrix:
        return build_classical_feature_matrix(
            texts, engineered_df, self.word_vectorizer, self.char_vectorizer, self.scaler
        )

    def predict_from_matrix(self, X: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
        preds = np.asarray(self.estimator.predict(X), dtype=int)
        if hasattr(self.estimator, "predict_proba"):
            probs = np.asarray(self.estimator.predict_proba(X)[:, 1], dtype=float)
        elif hasattr(self.estimator, "decision_function"):
            margins = np.asarray(self.estimator.decision_function(X), dtype=float).reshape(-1, 1)
            if self.platt_calibrator is not None:
                probs = np.asarray(self.platt_calibrator.predict_proba(margins)[:, 1], dtype=float)
            else:
                probs = 1.0 / (1.0 + np.exp(-np.clip(margins.ravel(), -30.0, 30.0)))
        else:
            probs = preds.astype(float)
        return preds, np.clip(probs, 0.0, 1.0)

    def predict(
        self,
        texts: Sequence[str],
        engineered_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        X = self.transform(texts, engineered_df)
        return self.predict_from_matrix(X)

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.estimator, model_dir / "model.joblib")
        joblib.dump(self.word_vectorizer, model_dir / "word_tfidf.joblib")
        joblib.dump(self.char_vectorizer, model_dir / "char_tfidf.joblib")
        joblib.dump(self.scaler, model_dir / "feature_scaler.joblib")
        if self.platt_calibrator is not None:
            joblib.dump(self.platt_calibrator, model_dir / "platt_calibrator.joblib")
        (model_dir / "metadata.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: Path, model_name: str | None = None) -> "ClassicalPromptClassifier":
        model_path = model_dir / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {model_path}")
        estimator = joblib.load(model_path)
        word_vec = joblib.load(model_dir / "word_tfidf.joblib")
        char_vec = joblib.load(model_dir / "char_tfidf.joblib")
        scaler = joblib.load(model_dir / "feature_scaler.joblib")
        platt_path = model_dir / "platt_calibrator.joblib"
        platt = joblib.load(platt_path) if platt_path.exists() else None
        meta_path = model_dir / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        name = model_name or meta.get("model_name") or model_dir.name
        return cls(
            model_name=name,
            estimator=estimator,
            word_vectorizer=word_vec,
            char_vectorizer=char_vec,
            scaler=scaler,
            platt_calibrator=platt,
            metadata=meta,
        )


class DistilBertPromptClassifier:
    """Persistence and inference wrapper for fine-tuned DistilBERT."""

    def __init__(self, model: Any, tokenizer: Any, max_length: int = 256, metadata: dict[str, Any] | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.metadata = metadata or {}

    def predict(self, texts: Sequence[str], batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
        import torch

        self.model.eval()
        device = next(self.model.parameters()).device
        all_probs: list[float] = []
        text_list = [str(t) for t in texts]
        with torch.no_grad():
            for i in range(0, len(text_list), batch_size):
                batch = text_list[i : i + batch_size]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                all_probs.extend(probs.tolist())
        probs_arr = np.asarray(all_probs, dtype=float)
        preds_arr = (probs_arr >= 0.5).astype(int)
        return preds_arr, np.clip(probs_arr, 0.0, 1.0)

    @classmethod
    def load(cls, model_dir: Path) -> "DistilBertPromptClassifier":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(f"DistilBERT artifact not found in {model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
        meta_path = model_dir / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        max_len = int(meta.get("max_length", 256))
        return cls(model=model, tokenizer=tokenizer, max_length=max_len, metadata=meta)


class PromptInjectionClassifierSuite:
    """Lazy-loading manager for all six trained prompt-injection classifiers."""

    def __init__(
        self,
        models_root: Path = Path("models/classifiers"),
        default_model: str = "lightgbm",
        use_embeddings: bool = True,
    ):
        self.models_root = Path(models_root)
        self.default_model = default_model
        self.use_embeddings = use_embeddings
        self._extractor: PromptFeatureExtractor | None = None
        self._loaded: dict[str, Any] = {}

    @property
    def extractor(self) -> PromptFeatureExtractor:
        if self._extractor is None:
            self._extractor = PromptFeatureExtractor(use_embeddings=self.use_embeddings)
        return self._extractor

    def available_models(self) -> list[str]:
        out: list[str] = []
        for name in CLASSICAL_MODEL_NAMES:
            if (self.models_root / name / "model.joblib").exists():
                out.append(name)
        if (self.models_root / "distilbert" / "config.json").exists():
            out.append("distilbert")
        return out

    def load_model(self, model_name: str):
        if model_name in self._loaded:
            return self._loaded[model_name]
        model_dir = self.models_root / model_name
        if model_name == "distilbert":
            clf = DistilBertPromptClassifier.load(model_dir)
        elif model_name in CLASSICAL_MODEL_NAMES:
            clf = ClassicalPromptClassifier.load(model_dir, model_name=model_name)
        else:
            raise ValueError(f"Unknown classifier name: {model_name}")
        self._loaded[model_name] = clf
        return clf

    def predict_one(
        self,
        prompt: str,
        model_names: Sequence[str] | None = None,
        engineered_df: pd.DataFrame | None = None,
    ) -> dict[str, ClassifierPrediction]:
        """Run selected (or all available) classifiers on one prompt safely."""
        import time

        targets = list(model_names) if model_names is not None else list(ALL_MODEL_NAMES)
        need_classical = any(m in CLASSICAL_MODEL_NAMES and (self.models_root / m / "model.joblib").exists() for m in targets)
        feat_df = engineered_df
        if feat_df is None and need_classical:
            feat_df = self.extractor.transform_df([prompt])

        results: dict[str, ClassifierPrediction] = {}
        for name in targets:
            disp = MODEL_DISPLAY_NAMES.get(name, name)
            try:
                t0 = time.perf_counter()
                clf = self.load_model(name)
                if name == "distilbert":
                    preds, probs = clf.predict([prompt])
                else:
                    preds, probs = clf.predict([prompt], feat_df)
                lat = (time.perf_counter() - t0) * 1000.0
                results[name] = ClassifierPrediction(
                    model_name=name,
                    display_name=disp,
                    available=True,
                    label=int(preds[0]),
                    confidence=round(float(probs[0]), 4),
                    latency_ms=round(lat, 3),
                )
            except FileNotFoundError:
                results[name] = ClassifierPrediction(
                    model_name=name,
                    display_name=disp,
                    available=False,
                    label=None,
                    confidence=None,
                    error="Model artifact not trained yet",
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Classifier '%s' failed during inference: %s", name, exc)
                results[name] = ClassifierPrediction(
                    model_name=name,
                    display_name=disp,
                    available=False,
                    label=None,
                    confidence=None,
                    error=str(exc),
                )
        return results

    def score_default(self, prompt: str, engineered_df: pd.DataFrame | None = None) -> ClassifierPrediction | None:
        """Return prediction from ``default_model`` (or best available classical fallback)."""
        avail = self.available_models()
        if not avail:
            return None
        chosen = self.default_model if self.default_model in avail else avail[0]
        return self.predict_one(prompt, model_names=[chosen], engineered_df=engineered_df).get(chosen)
