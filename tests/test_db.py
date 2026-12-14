"""Tests for SQLite persistence and manual category correction."""

from pathlib import Path

from src.db import (
    create_transaction,
    create_transactions_bulk,
    delete_transaction,
    get_transactions,
    get_transactions_df,
    init_db,
    update_corrected_category,
)


def test_init_db_and_create_retrieve_transaction(tmp_path: Path):
    db_file = tmp_path / "test_spendlens.db"
    init_db(db_file)
    assert db_file.exists()

    tx_id = create_transaction(
        description="UBER TRIP PAYMENT",
        predicted_category="transport",
        confidence=78.5,
        amount=3500.0,
        source="manual",
        db_path=db_file,
    )
    assert tx_id > 0

    rows = get_transactions(db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["description"] == "UBER TRIP PAYMENT"
    assert rows[0]["predicted_category"] == "transport"
    assert rows[0]["corrected_category"] is None
    assert rows[0]["effective_category"] == "transport"
    assert rows[0]["amount"] == 3500.0


def test_create_transaction_without_amount(tmp_path: Path):
    db_file = tmp_path / "no_amount.db"
    create_transaction(
        description="ELECTRICITY BILL PAYMENT",
        predicted_category="bills",
        confidence=81.0,
        amount=None,
        db_path=db_file,
    )
    df = get_transactions_df(db_path=db_file)
    assert len(df) == 1
    assert df["amount"].isna().all()


def test_update_corrected_category_preserves_original_prediction(tmp_path: Path):
    db_file = tmp_path / "corrections.db"
    tx_id = create_transaction(
        description="PURCHASE OF NEW LAPTOP",
        predicted_category="bills",
        confidence=42.0,
        db_path=db_file,
    )

    updated = update_corrected_category(tx_id, "shopping", db_path=db_file)
    assert updated is True

    row = get_transactions(db_path=db_file)[0]
    assert row["predicted_category"] == "bills"
    assert row["corrected_category"] == "shopping"
    assert row["effective_category"] == "shopping"

    # Clearing correction restores original prediction as effective_category
    assert update_corrected_category(tx_id, None, db_path=db_file) is True
    row_reverted = get_transactions(db_path=db_file)[0]
    assert row_reverted["corrected_category"] is None
    assert row_reverted["effective_category"] == "bills"


def test_bulk_insert_deduplication_and_delete(tmp_path: Path):
    db_file = tmp_path / "bulk.db"
    batch = [
        {
            "description": "UBER TRIP PAYMENT",
            "predicted_category": "transport",
            "confidence": 75.0,
            "amount": 2500.0,
            "tx_date": "2026-12-01",
        },
        {
            "description": "MONTHLY SALARY CREDIT",
            "predicted_category": "income",
            "confidence": 85.0,
            "amount": float("nan"),
            "tx_date": "2026-12-02",
        },
    ]

    inserted_1, skipped_1 = create_transactions_bulk(
        batch, skip_duplicates=True, db_path=db_file
    )
    assert (inserted_1, skipped_1) == (2, 0)

    # Re-inserting the same batch skips duplicates
    inserted_2, skipped_2 = create_transactions_bulk(
        batch, skip_duplicates=True, db_path=db_file
    )
    assert (inserted_2, skipped_2) == (0, 2)

    rows = get_transactions(db_path=db_file)
    assert len(rows) == 2
    assert delete_transaction(int(rows[0]["id"]), db_path=db_file) is True
    assert delete_transaction(999999, db_path=db_file) is False
    assert len(get_transactions(db_path=db_file)) == 1


def test_parameterized_sql_handles_injection_payload(tmp_path: Path):
    db_file = tmp_path / "sqli.db"
    payload = "POS'; DROP TABLE transactions; --"
    create_transaction(
        description=payload,
        predicted_category="shopping",
        db_path=db_file,
    )
    rows = get_transactions(db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["description"] == payload
