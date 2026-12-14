"""Training-only cross-validation model comparison for SpendLens.

Compares candidate scikit-learn text-classification pipelines using stratified
k-fold cross-validation strictly on the training split so that the held-out
test set is never used for model selection (preventing data leakage).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.preprocessing import load_and_validate_dataset  # noqa: E402

RANDOM_STATE = 42
DEFAULT_DATASET_PATH = BASE_DIR / "data" / "raw" / "transactions.csv"


def build_candidate_pipelines(
    random_state: int = RANDOM_STATE,
) -> dict[str, Pipeline]:
    """Build candidate TF-IDF + classifier pipelines with fixed seeds."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Linear SVM": Pipeline(
            [
                ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
                (
                    "classifier",
                    LinearSVC(
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
                ("classifier", MultinomialNB()),
            ]
        ),
    }


def compare_models_cv(
    X_train: pd.Series,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate all candidate pipelines with stratified CV on the training split."""
    min_class_count = int(y_train.value_counts().min())
    n_splits = min(4, min_class_count)
    if n_splits < 2:
        raise ValueError(
            "At least 2 samples per class in the training split are required for CV."
        )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    candidates = build_candidate_pipelines(random_state=random_state)
    rows: list[dict[str, object]] = []

    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
            return_train_score=False,
        )
        rows.append(
            {
                "Model": name,
                "CV Splits": n_splits,
                "CV Accuracy Mean": round(float(scores["test_accuracy"].mean()), 4),
                "CV Accuracy Std": round(float(scores["test_accuracy"].std()), 4),
                "CV Macro F1 Mean": round(float(scores["test_macro_f1"].mean()), 4),
                "CV Macro F1 Std": round(float(scores["test_macro_f1"].std()), 4),
                "Supports Probabilities": hasattr(
                    pipeline.named_steps["classifier"], "predict_proba"
                ),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(
        by=["CV Macro F1 Mean", "CV Accuracy Mean", "Supports Probabilities"],
        ascending=[False, False, False],
    )
    return results_df.reset_index(drop=True)


def main(dataset_path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Run training-only CV comparison on the SpendLens dataset."""
    df = load_and_validate_dataset(dataset_path)
    X_train, X_test, y_train, _ = train_test_split(
        df["cleaned_description"],
        df["category"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["category"],
    )

    print(f"Dataset size: {len(df)} valid records ({df['category'].nunique()} classes)")
    print(f"Training split: {len(X_train)} records | Held-out test split: {len(X_test)} records (untouched)")

    results_df = compare_models_cv(X_train, y_train, random_state=RANDOM_STATE)
    print("\n===== TRAINING-ONLY CROSS-VALIDATION COMPARISON =====")
    print(results_df.to_string(index=False))
    return results_df


if __name__ == "__main__":
    main()
