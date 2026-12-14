"""Tests for text preprocessing and CSV validation."""

from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing import (
    clean_description,
    load_and_validate_dataset,
    validate_bulk_csv,
    validate_description,
)


def test_validate_description_strips_whitespace():
    assert validate_description("  UBER TRIP PAYMENT  ") == "UBER TRIP PAYMENT"


@pytest.mark.parametrize("bad_value", [None, "", "   ", float("nan")])
def test_validate_description_rejects_invalid_inputs(bad_value):
    with pytest.raises(ValueError):
        validate_description(bad_value)


def test_clean_description_normalizes_text_and_strips_long_numbers():
    cleaned = clean_description("POS/PURCHASE #123456 AT CHICKEN-REPUBLIC!")
    assert cleaned == "pos purchase at chicken republic"


def test_clean_description_rejects_only_punctuation_or_numbers():
    with pytest.raises(ValueError):
        clean_description("123456789 ---")


def test_load_and_validate_dataset_drops_invalid_rows(tmp_path: Path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "description,category\n"
        "UBER TRIP,transport\n"
        "  ,food\n"
        "SALARY CREDIT,\n"
        "RICE AND BEANS,Food\n",
        encoding="utf-8",
    )
    df = load_and_validate_dataset(csv_file)
    assert len(df) == 2
    assert list(df["category"]) == ["transport", "food"]
    assert list(df["cleaned_description"]) == ["uber trip", "rice and beans"]


def test_load_and_validate_dataset_missing_columns_raises(tmp_path: Path):
    csv_file = tmp_path / "bad.csv"
    csv_file.write_text("text,label\nuber,transport\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_and_validate_dataset(csv_file)


def test_validate_bulk_csv_single_amount_and_skipped_rows():
    raw = pd.DataFrame(
        {
            "Narration": ["POS PURCHASE AT CHICKEN REPUBLIC", "", "UBER TRIP 987654"],
            "Amount": ["₦4,500.00", "1000", "(2,100.50)"],
            "Date": ["2026-12-01", "2026-12-02", "2026-12-03"],
        }
    )
    valid_df, skipped = validate_bulk_csv(
        raw, description_col="Narration", amount_col="Amount", date_col="Date"
    )
    assert skipped == 1
    assert len(valid_df) == 2
    assert valid_df.iloc[0]["amount"] == 4500.0
    assert valid_df.iloc[1]["amount"] == -2100.5


def test_validate_bulk_csv_debit_and_credit_columns():
    raw = pd.DataFrame(
        {
            "Description": ["ELECTRICITY BILL", "SALARY DEPOSIT"],
            "Debit": ["12000", ""],
            "Credit": ["", "250000"],
        }
    )
    valid_df, skipped = validate_bulk_csv(
        raw, description_col="Description", debit_col="Debit", credit_col="Credit"
    )
    assert skipped == 0
    assert valid_df.iloc[0]["amount"] == -12000.0
    assert valid_df.iloc[1]["amount"] == 250000.0


def test_validate_bulk_csv_missing_required_column_raises():
    raw = pd.DataFrame({"Amount": [100, 200]})
    with pytest.raises(ValueError, match="not found in CSV"):
        validate_bulk_csv(raw, description_col="Description")
