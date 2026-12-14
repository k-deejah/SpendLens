# SpendLens

SpendLens is a machine learning and NLP application that automatically categorizes financial transaction descriptions into structured spending and income categories, tracks prediction history in SQLite, supports bulk CSV bank-statement imports, and lets users manually correct predictions.

---

## 1. What SpendLens Is & The Problem It Solves

Raw bank statements and POS receipts use short, inconsistent text descriptions (for example, `POS PURCHASE AT CHICKEN REPUBLIC` or `UBER TRIP PAYMENT`). Categorizing them manually is tedious and error-prone.

SpendLens solves this by pairing a reproducible **scikit-learn NLP classification pipeline** with a **Streamlit web application** and **SQLite persistence**:
- Individual descriptions are classified in real time with a transparent confidence indicator.
- Bank CSV exports can be validated, column-mapped, batch-classified, reviewed, and exported.
- Every prediction is stored alongside optional amounts and manual user corrections without overwriting the model's original output.

---

## 2. How the Machine Learning System Works

1. **Text Cleaning & Validation (`src/preprocessing.py`)**:
   - Rejects missing, `NaN`, or whitespace-only descriptions.
   - Normalizes case, strips standalone 4+ digit numeric reference/card tokens (`\b\d{4,}\b`), replaces punctuation with spaces, and collapses extra whitespace.
   - Runs identically at both training time and inference time as a stateless transform, avoiding data leakage and avoiding custom-module pickle coupling inside the serialized `Pipeline`.
2. **Feature Extraction (TF-IDF)**:
   - Uses `TfidfVectorizer(lowercase=True, ngram_range=(1, 2))` inside a scikit-learn `Pipeline`.
   - Fitting TF-IDF strictly inside the `Pipeline` ensures vocabulary and inverse-document-frequency weights are learned only from training folds during cross-validation and model fitting.
   - Bigrams (`ngram_range=(1, 2)`) capture multi-word merchant and transaction phrases such as `chicken republic`, `uber trip`, `electricity bill`, and `salary credit`.
3. **Model Selection Without Test Leakage (`src/compare_models.py`, `src/train_model.py`)**:
   - The dataset is split once using a stratified 80/20 split (`random_state=42`): 48 training samples and 12 held-out test samples.
   - Candidate classifiers (**Logistic Regression**, **Linear SVM**, and **Multinomial Naive Bayes**) are compared using **4-fold `StratifiedKFold` cross-validation on the training split only**.
   - The winning model is selected by training-CV **Macro F1** (never by held-out test metrics), evaluated **once** on the held-out test set, and then refitted on all validated records and saved to `models/transaction_classifier.pkl` via `joblib`.

---

## 3. Dataset & Limitations

- **Location**: `data/raw/transactions.csv`
- **Size**: 60 rows (`description`, `category`)
- **Categories** (10 rows each): `bills`, `food`, `income`, `shopping`, `transfer`, `transport`

### Important Limitations
- **Small sample size**: 60 rows yields 48 training rows and only 12 held-out test rows (2 per class). Each single test prediction changes overall accuracy by 8.33 percentage points and per-class recall by 50%.
- **Synthetic phrasing**: Descriptions are clean uppercase templates and lack real-world bank noise such as merchant codes, abbreviations, foreign currencies, or multi-line narrations.
- **Uncalibrated probabilities**: While Logistic Regression outputs class probabilities via `predict_proba`, 60 samples are too few for statistically calibrated probability estimates. The UI labels scores transparently as uncalibrated confidence indicators.

---

## 4. Model Comparison & Evaluation Results

All results below were measured reproducibly with `random_state=42` (`python -m src.train_model`):

### Training-Only 4-Fold Stratified Cross-Validation (48 Samples)

| Model | CV Accuracy (Mean ± Std) | CV Macro F1 (Mean ± Std) | Supports `predict_proba` |
|---|---|---|---|
| **Logistic Regression** (`class_weight="balanced"`) | **0.6875 ± 0.1083** | **0.6732 ± 0.1030** | Yes |
| Linear SVM (`class_weight="balanced"`) | 0.6875 ± 0.0908 | 0.6710 ± 0.0938 | No |
| Multinomial Naive Bayes | 0.6458 ± 0.1233 | 0.6285 ± 0.1332 | Yes |

### Why Logistic Regression Was Selected
- It achieved the highest training-CV Macro F1 (`0.6732`) across the 4 stratified folds.
- Unlike `LinearSVC`, `LogisticRegression` natively exposes `predict_proba`, enabling per-category probability breakdowns in the UI without heuristic score scaling. (If a margin-only model is ever loaded, `src/predict.py` falls back cleanly to reporting `decision_margin` instead of fabricating probabilities.)

### Held-Out Test Set Evaluation (12 Samples, Evaluated Once)

- **Accuracy**: `0.8333` (83.33%)
- **Macro Precision**: `0.8611`
- **Macro Recall**: `0.8333`
- **Macro F1**: `0.8278`

| Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `bills` | 1.00 | 1.00 | 1.00 | 2 |
| `food` | 1.00 | 0.50 | 0.67 | 2 |
| `income` | 1.00 | 1.00 | 1.00 | 2 |
| `shopping` | 0.50 | 0.50 | 0.50 | 2 |
| `transfer` | 1.00 | 1.00 | 1.00 | 2 |
| `transport` | 0.67 | 1.00 | 0.80 | 2 |

> Note: The difference between 4-fold training CV (`0.6732` macro F1) and the 12-sample test split (`0.8278` macro F1) reflects high small-sample variance rather than production readiness.

---

## 5. Application Features

- **Dashboard**: Summarizes transaction counts, category breakdowns, model agreement rate, recent transactions, and model telemetry. Calculates monetary totals (`₦`) only when numeric amounts are present; falls back to count-based analytics when amounts are absent.
- **Classify Transaction**: Classifies individual descriptions (with optional amount), saves results to SQLite, explains the predicted category and confidence limitation, and visualizes per-class scores.
- **Bulk CSV Import**: Validates uploaded CSVs, auto-detects and maps custom columns (`Description`/`Narration`, single `Amount` or separate `Debit`/`Credit`, optional `Date`), skips invalid rows gracefully, allows pre-save category overrides, exports classified CSVs, and deduplicates batch inserts.
- **Transaction History & Manual Correction**: Persists all records in SQLite (`data/spendlens.db`), lets users search/filter, apply manual `corrected_category` overrides (preserving `predicted_category` intact), delete rows, and download history as CSV.

---

## 6. Project Architecture

```text
SpendLens/
├── .streamlit/
│   └── config.toml                 # Dark fintech theme configuration
├── data/
│   ├── raw/
│   │   └── transactions.csv        # Labelled training dataset (60 rows)
│   └── processed/                  # Optional processed datasets
├── models/
│   ├── transaction_classifier.pkl  # Saved TF-IDF + LogisticRegression pipeline
│   └── evaluation_metrics.json     # Reproducible CV & held-out evaluation report
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Text cleaning, dataset & bulk CSV validation
│   ├── compare_models.py           # Training-only StratifiedKFold model comparison
│   ├── train_model.py              # Model selection, held-out eval, joblib export
│   ├── predict.py                  # Single/batch inference & CLI entrypoint
│   └── db.py                       # Parameterized SQLite persistence & corrections
├── tests/
│   ├── test_preprocessing.py       # Cleaning & CSV validation unit tests
│   ├── test_prediction.py          # Model loading, proba/margin & batch tests
│   ├── test_db.py                  # SQLite CRUD, corrections & SQL safety tests
│   └── test_app.py                 # Headless Streamlit AppTest UI workflow tests
├── app.py                          # Main Streamlit web application
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 7. Installation & Running Locally

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Compare candidate models & retrain pipeline
python -m src.compare_models
python -m src.train_model

# 4. Launch the Streamlit application
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### CLI Prediction Mode
```bash
python -m src.predict
```

---

## 8. Running Tests

```bash
pytest -v
```

Tests cover text cleaning, CSV validation (`Amount` and `Debit`/`Credit`), model loading, probability and margin-only inference, parameterized SQLite CRUD and manual corrections, and headless Streamlit `AppTest` navigation/submission flows.

---

## 9. Deployment Guide (Streamlit Community Cloud)

1. **Push the repository to GitHub** (ensure `models/transaction_classifier.pkl` and `models/evaluation_metrics.json` are committed, while `data/*.db` remains ignored via `.gitignore`).
2. **Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/)**:
   - Repository: your GitHub repo
   - Branch: `main`
   - Main file path: `app.py`
3. **Environment & Persistence Notes**:
   - Dependencies install automatically from `requirements.txt`.
   - `app.py` resolves `models/transaction_classifier.pkl` via `Path(__file__).resolve().parent` (no hardcoded machine paths).
   - `SPENDLENS_DB_PATH` can optionally be set via environment variable to point SQLite to a persistent mounted volume; on ephemeral container hosts like Streamlit Community Cloud, local SQLite storage (`data/spendlens.db`) persists across user browser refreshes while the container is alive, and can be exported anytime as CSV from **Transaction History**.
   - Keep uploaded CSV sizes reasonable (Streamlit default upload limit is 200 MB).

---

## 10. Future Improvements

- **Expand labelled training data** to 500+ real-world, anonymized transaction descriptions per category, including noisy POS/bank transfer strings and Nigerian merchant variations.
- **Active learning / retraining loop**: Export user-corrected records from `src/db.py` (`corrected_category IS NOT NULL`) into `data/processed/` to retrain and improve the classifier over time.
- **Probability calibration**: Apply `CalibratedClassifierCV` once sufficient training data is available.
- **Sub-token / character n-gram features**: Experiment with combined word + character `TfidfVectorizer` n-grams to handle merchant typos and abbreviations.
