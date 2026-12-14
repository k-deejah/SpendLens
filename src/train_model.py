"""Model selection, held-out evaluation, and training pipeline for SpendLens."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.compare_models import (  # noqa: E402
    RANDOM_STATE,
    build_candidate_pipelines,
    compare_models_cv,
)
from src.preprocessing import load_and_validate_dataset  # noqa: E402

DEFAULT_DATASET_PATH = BASE_DIR / "data" / "raw" / "transactions.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "transaction_classifier.pkl"
DEFAULT_METRICS_PATH = BASE_DIR / "models" / "evaluation_metrics.json"


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    random_state: int = RANDOM_STATE,
) -> dict[str, object]:
    """Select the best model via training CV, evaluate once on test, and save artifact."""
    df = load_and_validate_dataset(dataset_path)
    X = df["cleaned_description"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    print(f"Loaded {len(df)} valid samples across {y.nunique()} categories.")
    print(f"Train samples: {len(X_train)} | Held-out test samples: {len(X_test)}")

    # 1. Model selection strictly on training split using stratified CV
    cv_results = compare_models_cv(X_train, y_train, random_state=random_state)
    selected_model_name = str(cv_results.iloc[0]["Model"])
    print("\n===== TRAINING CV RESULTS =====")
    print(cv_results.to_string(index=False))
    print(f"\nSelected model (by training CV Macro F1): {selected_model_name}")

    # 2. Fit selected pipeline on X_train and evaluate ONCE on held-out X_test
    eval_pipeline = build_candidate_pipelines(random_state=random_state)[
        selected_model_name
    ]
    eval_pipeline.fit(X_train, y_train)
    test_preds = eval_pipeline.predict(X_test)

    labels = sorted(y.unique().tolist())
    test_accuracy = float(accuracy_score(y_test, test_preds))
    test_precision_macro = float(
        precision_score(y_test, test_preds, average="macro", zero_division=0)
    )
    test_recall_macro = float(
        recall_score(y_test, test_preds, average="macro", zero_division=0)
    )
    test_macro_f1 = float(
        f1_score(y_test, test_preds, average="macro", zero_division=0)
    )
    report_str = classification_report(y_test, test_preds, zero_division=0)
    cm = confusion_matrix(y_test, test_preds, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    print("\n===== HELD-OUT TEST EVALUATION =====")
    print(f"Accuracy:        {test_accuracy:.4f}")
    print(f"Macro Precision: {test_precision_macro:.4f}")
    print(f"Macro Recall:    {test_recall_macro:.4f}")
    print(f"Macro F1:        {test_macro_f1:.4f}")
    print("\nClassification Report:")
    print(report_str)
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(cm_df)

    if len(df) < 500:
        print(
            "\n[Limitation] Dataset has fewer than 500 rows "
            f"({len(df)} total; {len(X_test)} in test). Treat test metrics as "
            "preliminary and expand labelled examples for production reliability."
        )

    # 3. Refit selected pipeline configuration on all validated rows for deployment
    final_pipeline = build_candidate_pipelines(random_state=random_state)[
        selected_model_name
    ]
    final_pipeline.fit(X, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)
    print(f"\nSaved final pipeline to: {model_path}")

    metrics_payload: dict[str, object] = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "classes": labels,
        "random_state": random_state,
        "selected_model": selected_model_name,
        "supports_probabilities": bool(hasattr(final_pipeline, "predict_proba")),
        "cv_comparison": cv_results.to_dict(orient="records"),
        "held_out_test": {
            "accuracy": round(test_accuracy, 4),
            "macro_precision": round(test_precision_macro, 4),
            "macro_recall": round(test_recall_macro, 4),
            "macro_f1": round(test_macro_f1, 4),
            "confusion_matrix_labels": labels,
            "confusion_matrix": cm.tolist(),
        },
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved evaluation metrics to: {metrics_path}")

    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
