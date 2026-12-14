"""Inference helpers and CLI entrypoint for SpendLens."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.preprocessing import clean_description, validate_description  # noqa: E402

DEFAULT_MODEL_PATH = BASE_DIR / "models" / "transaction_classifier.pkl"


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH):
    """Load the serialized scikit-learn pipeline from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.train_model` first."
        )
    return joblib.load(path)


def predict_transaction(description: object, model=None) -> dict[str, object]:
    """Predict the category for a single transaction description.

    Uses `predict_proba` when supported by the loaded model; otherwise falls
    back to `decision_function` margin information without fabricating a
    calibrated probability.
    """
    raw_description = validate_description(description)
    cleaned = clean_description(raw_description)
    if model is None:
        model = load_model()

    prediction = str(model.predict([cleaned])[0])
    classes = [str(c) for c in getattr(model, "classes_", [])]

    confidence: float | None = None
    confidence_type = "unavailable"
    confidence_note = "This classifier does not expose probability estimates."
    probabilities: dict[str, float] = {}
    decision_margin: float | None = None

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([cleaned])[0]
        probabilities = {
            cls: round(float(prob) * 100, 2) for cls, prob in zip(classes, probs)
        }
        confidence = round(float(np.max(probs)) * 100, 2)
        confidence_type = "predicted_probability"
        confidence_note = (
            "Model class probability (not statistically calibrated due to small training set)."
        )
    elif hasattr(model, "decision_function"):
        scores = np.atleast_1d(model.decision_function([cleaned])[0])
        if scores.size > 1:
            sorted_scores = np.sort(scores)
            decision_margin = round(float(sorted_scores[-1] - sorted_scores[-2]), 3)
        else:
            decision_margin = round(float(abs(scores[0])), 3)
        confidence_type = "decision_margin"
        confidence_note = (
            "Linear decision margin (higher means farther from boundary; not a probability)."
        )

    return {
        "description": raw_description,
        "cleaned_description": cleaned,
        "category": prediction,
        "confidence": confidence,
        "confidence_type": confidence_type,
        "confidence_note": confidence_note,
        "decision_margin": decision_margin,
        "probabilities": probabilities,
    }


def predict_batch(
    descriptions: Iterable[object], model=None
) -> list[dict[str, object]]:
    """Classify a batch of transaction descriptions cleanly."""
    if model is None:
        model = load_model()

    items = list(descriptions)
    if not items:
        return []

    raw_list = [validate_description(item) for item in items]
    cleaned_list = [clean_description(raw) for raw in raw_list]
    preds = model.predict(cleaned_list)
    classes = [str(c) for c in getattr(model, "classes_", [])]

    has_proba = hasattr(model, "predict_proba")
    probs_matrix = model.predict_proba(cleaned_list) if has_proba else None
    has_margin = not has_proba and hasattr(model, "decision_function")
    margins_matrix = model.decision_function(cleaned_list) if has_margin else None

    results: list[dict[str, object]] = []
    for idx, (raw_desc, cleaned_desc, pred) in enumerate(
        zip(raw_list, cleaned_list, preds)
    ):
        confidence: float | None = None
        confidence_type = "unavailable"
        probabilities: dict[str, float] = {}
        decision_margin: float | None = None

        if probs_matrix is not None:
            row_probs = probs_matrix[idx]
            probabilities = {
                cls: round(float(p) * 100, 2) for cls, p in zip(classes, row_probs)
            }
            confidence = round(float(np.max(row_probs)) * 100, 2)
            confidence_type = "predicted_probability"
        elif margins_matrix is not None:
            row_scores = np.atleast_1d(margins_matrix[idx])
            if row_scores.size > 1:
                sorted_scores = np.sort(row_scores)
                decision_margin = round(float(sorted_scores[-1] - sorted_scores[-2]), 3)
            else:
                decision_margin = round(float(abs(row_scores[0])), 3)
            confidence_type = "decision_margin"

        results.append(
            {
                "description": raw_desc,
                "cleaned_description": cleaned_desc,
                "category": str(pred),
                "confidence": confidence,
                "confidence_type": confidence_type,
                "decision_margin": decision_margin,
                "probabilities": probabilities,
            }
        )

    return results


if __name__ == "__main__":
    print("\n===== SpendLens Transaction Classifier =====")
    loaded_model = load_model()

    while True:
        user_input = input("\nEnter a transaction description (or 'exit'): ")
        if user_input.strip().lower() == "exit":
            print("Closing SpendLens...")
            break

        try:
            result = predict_transaction(user_input, model=loaded_model)
        except ValueError as exc:
            print(f"Invalid input: {exc}")
            continue

        print("\nPrediction Result")
        print("-------------------------")
        print("Transaction:", result["description"])
        print("Category:   ", result["category"])
        if result["confidence"] is not None:
            print("Confidence: ", f"{result['confidence']}%")
        elif result["decision_margin"] is not None:
            print("Margin:     ", result["decision_margin"])
        print("Note:       ", result["confidence_note"])
