"""Text preprocessing and dataset/CSV validation helpers for SpendLens."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

REQUIRED_TRAINING_COLUMNS = ("description", "category")
_WHITESPACE_RE = re.compile(r"\s+")
_LONG_NUMERIC_RE = re.compile(r"\b\d{4,}\b")
_NON_WORD_RE = re.compile(r"[^\w\s]")


def validate_description(text: object) -> str:
    """Validate a raw transaction description and return its stripped string form.

    Raises:
        ValueError: If the value is missing, not a string/convertible text, or blank.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        raise ValueError("Transaction description cannot be empty or missing.")
    if not isinstance(text, str):
        text = str(text)
    stripped = text.strip()
    if not stripped:
        raise ValueError("Transaction description cannot be blank.")
    return stripped


def clean_description(text: object) -> str:
    """Normalize a transaction description for TF-IDF vectorization.

    Steps:
    1. Validate and strip leading/trailing whitespace.
    2. Lowercase text.
    3. Remove long numeric sequences (4+ digits, e.g., reference/card numbers).
    4. Replace punctuation/symbols with spaces and collapse repeated whitespace.
    """
    normalized = validate_description(text).lower()
    normalized = _LONG_NUMERIC_RE.sub(" ", normalized)
    normalized = _NON_WORD_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    if not normalized:
        raise ValueError(
            "Transaction description contains no usable words after cleaning."
        )
    return normalized


def clean_descriptions(descriptions: Iterable[object]) -> list[str]:
    """Clean an iterable of transaction descriptions."""
    return [clean_description(item) for item in descriptions]


def load_and_validate_dataset(csv_path: Path | str) -> pd.DataFrame:
    """Load the training dataset and drop/report invalid records.

    Args:
        csv_path: Path to a CSV file containing `description` and `category`.

    Returns:
        Validated DataFrame with `description`, `cleaned_description`, and `category`.

    Raises:
        FileNotFoundError: If `csv_path` does not exist.
        ValueError: If required columns are missing or no valid rows remain.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in REQUIRED_TRAINING_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing_cols)}"
        )

    df = df.copy()
    df = df.dropna(subset=["description", "category"])

    cleaned_rows = []
    for _, row in df.iterrows():
        raw_desc = row["description"]
        raw_cat = row["category"]
        if pd.isna(raw_cat) or not str(raw_cat).strip():
            continue
        try:
            desc_valid = validate_description(raw_desc)
            desc_clean = clean_description(desc_valid)
        except ValueError:
            continue
        cleaned_rows.append(
            {
                "description": desc_valid,
                "cleaned_description": desc_clean,
                "category": str(raw_cat).strip().lower(),
            }
        )

    result = pd.DataFrame(cleaned_rows)
    if result.empty:
        raise ValueError("No valid training records remained after validation.")

    return result.reset_index(drop=True)


def validate_bulk_csv(
    df: pd.DataFrame,
    description_col: str,
    amount_col: str | None = None,
    debit_col: str | None = None,
    credit_col: str | None = None,
    date_col: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """Validate and normalize an uploaded CSV DataFrame for batch classification.

    Returns:
        Tuple of (valid_rows_df, skipped_invalid_count).

    Raises:
        ValueError: If `description_col` is missing or no valid rows remain.
    """
    if description_col not in df.columns:
        raise ValueError(f"Required column '{description_col}' was not found in CSV.")

    valid_records: list[dict[str, object]] = []
    skipped = 0

    for idx, row in df.iterrows():
        raw_desc = row.get(description_col)
        try:
            desc = validate_description(raw_desc)
            cleaned = clean_description(desc)
        except ValueError:
            skipped += 1
            continue

        parsed_amount: float | None = None
        if amount_col and amount_col in df.columns:
            parsed_amount = _parse_optional_amount(row.get(amount_col))
        elif (debit_col and debit_col in df.columns) or (
            credit_col and credit_col in df.columns
        ):
            debit_val = _parse_optional_amount(row.get(debit_col)) if debit_col else None
            credit_val = (
                _parse_optional_amount(row.get(credit_col)) if credit_col else None
            )
            if credit_val is not None and credit_val > 0:
                parsed_amount = credit_val
            elif debit_val is not None and debit_val > 0:
                parsed_amount = -abs(debit_val)

        parsed_date: str | None = None
        if date_col and date_col in df.columns:
            raw_date = row.get(date_col)
            if raw_date is not None and not (
                isinstance(raw_date, float) and pd.isna(raw_date)
            ):
                date_str = str(raw_date).strip()
                if date_str:
                    ts = pd.to_datetime(date_str, errors="coerce")
                    parsed_date = (
                        ts.strftime("%Y-%m-%d %H:%M") if pd.notna(ts) else date_str
                    )

        valid_records.append(
            {
                "row_index": int(idx),
                "description": desc,
                "cleaned_description": cleaned,
                "amount": parsed_amount,
                "date": parsed_date,
            }
        )

    if not valid_records:
        raise ValueError(
            "No valid transactions with usable descriptions were found in the CSV."
        )

    return pd.DataFrame(valid_records), skipped


def _parse_optional_amount(value: object) -> float | None:
    """Parse a numeric amount from strings like '₦1,250.50' or '(500.00)'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    negative = text.startswith("(") and text.endswith(")")
    cleaned = re.sub(r"[^\d.\-]", "", text)
    if not cleaned or cleaned in {"-", ".", "-."}:
        return None
    try:
        num = float(cleaned)
        return -abs(num) if negative else num
    except ValueError:
        return None
