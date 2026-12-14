"""Tests for model loading, single predictions, batch predictions, and edge cases."""

from pathlib import Path

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.predict import load_model, predict_batch, predict_transaction


def test_load_model_succeeds():
    model = load_model()
    assert hasattr(model, "predict")
    assert hasattr(model, "classes_")


def test_load_model_missing_path_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pkl")


@pytest.mark.parametrize(
    ("description", "expected_category"),
    [
        ("POS PURCHASE AT CHICKEN REPUBLIC", "food"),
        ("UBER TRIP PAYMENT", "transport"),
        ("ELECTRICITY BILL PAYMENT", "bills"),
        ("MONTHLY SALARY CREDIT", "income"),
    ],
)
def test_predict_transaction_known_categories(description: str, expected_category: str):
    model = load_model()
    result = predict_transaction(description, model=model)
    assert result["category"] == expected_category
    assert result["confidence_type"] == "predicted_probability"
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["confidence"] <= 100.0
    assert isinstance(result["probabilities"], dict)
    assert result["confidence_note"]


def test_predict_transaction_handles_margin_only_model():
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LinearSVC(random_state=42)),
        ]
    )
    pipe.fit(["uber ride", "rice meal", "electricity bill"], ["transport", "food", "bills"])

    result = predict_transaction("uber ride", model=pipe)
    assert result["category"] == "transport"
    assert result["confidence"] is None
    assert result["confidence_type"] == "decision_margin"
    assert isinstance(result["decision_margin"], float)
    assert result["probabilities"] == {}


def test_predict_transaction_rejects_invalid_input():
    model = load_model()
    with pytest.raises(ValueError):
        predict_transaction("   ", model=model)


def test_predict_batch_returns_ordered_predictions():
    model = load_model()
    results = predict_batch(
        ["UBER TRIP PAYMENT", "GROCERY SHOPPING AT MARKET"],
        model=model,
    )
    assert len(results) == 2
    assert results[0]["category"] == "transport"
    assert results[1]["category"] == "food"
    assert predict_batch([], model=model) == []
