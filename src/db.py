"""SQLite persistence layer for SpendLens transactions and user corrections."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "spendlens.db"

TRANSACTION_COLUMNS = [
    "id",
    "description",
    "predicted_category",
    "corrected_category",
    "effective_category",
    "confidence",
    "confidence_type",
    "amount",
    "source",
    "tx_date",
    "created_at",
]


@contextmanager
def _get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a configured SQLite connection and ensure clean commit/close."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _compute_tx_hash(
    description: str,
    amount: float | None,
    tx_date: str | None,
) -> str:
    """Create a deterministic hash for optional CSV duplicate detection."""
    norm_desc = " ".join(description.strip().lower().split())
    amt_str = f"{float(amount):.2f}" if amount is not None else ""
    date_str = (tx_date or "").strip()
    payload = f"{date_str}|{norm_desc}|{amt_str}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Initialize the SpendLens SQLite database schema if it does not exist."""
    path = Path(db_path)
    with _get_connection(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                description TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                corrected_category TEXT,
                confidence REAL,
                confidence_type TEXT NOT NULL DEFAULT 'predicted_probability',
                amount REAL,
                source TEXT NOT NULL DEFAULT 'manual',
                tx_date TEXT,
                created_at TEXT NOT NULL,
                tx_hash TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_transactions_created_at ON transactions (created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_transactions_tx_hash ON transactions (tx_hash)"
        )
    return path


def create_transaction(
    description: str,
    predicted_category: str,
    confidence: float | None = None,
    confidence_type: str = "predicted_probability",
    amount: float | None = None,
    corrected_category: str | None = None,
    source: str = "manual",
    tx_date: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a single classified transaction and return its new row ID."""
    desc = description.strip()
    if not desc:
        raise ValueError("Transaction description cannot be empty.")

    pred_cat = predicted_category.strip().lower()
    if not pred_cat:
        raise ValueError("Predicted category cannot be empty.")

    corr_cat = (
        corrected_category.strip().lower()
        if corrected_category and corrected_category.strip()
        else None
    )
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    tx_hash = _compute_tx_hash(desc, amount, tx_date)

    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO transactions (
                description,
                predicted_category,
                corrected_category,
                confidence,
                confidence_type,
                amount,
                source,
                tx_date,
                created_at,
                tx_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                desc,
                pred_cat,
                corr_cat,
                confidence,
                confidence_type,
                amount,
                source,
                tx_date,
                now_iso,
                tx_hash,
            ),
        )
        return int(cursor.lastrowid)


def create_transactions_bulk(
    records: Iterable[dict[str, object]],
    skip_duplicates: bool = True,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> tuple[int, int]:
    """Insert multiple classified transactions in one SQLite transaction.

    Returns:
        Tuple of (inserted_count, skipped_count).
    """
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    with _get_connection(db_path) as conn:
        existing_hashes: set[str] = set()
        if skip_duplicates:
            rows = conn.execute(
                "SELECT tx_hash FROM transactions WHERE tx_hash IS NOT NULL"
            ).fetchall()
            existing_hashes = {str(r["tx_hash"]) for r in rows}

        to_insert: list[tuple[object, ...]] = []
        skipped = 0

        for rec in records:
            desc = str(rec["description"]).strip()
            pred_cat = str(rec["predicted_category"]).strip().lower()
            corr_raw = rec.get("corrected_category")
            corr_cat = (
                str(corr_raw).strip().lower()
                if corr_raw is not None and not pd.isna(corr_raw) and str(corr_raw).strip()
                else None
            )
            amount_raw = rec.get("amount")
            amount = (
                float(amount_raw)
                if amount_raw is not None and not pd.isna(amount_raw)
                else None
            )
            conf_raw = rec.get("confidence")
            confidence = (
                float(conf_raw)
                if conf_raw is not None and not pd.isna(conf_raw)
                else None
            )
            confidence_type = str(rec.get("confidence_type") or "predicted_probability")
            source = str(rec.get("source") or "csv_import")
            tx_date_raw = rec.get("tx_date")
            tx_date = (
                str(tx_date_raw).strip()
                if tx_date_raw is not None and not pd.isna(tx_date_raw) and str(tx_date_raw).strip()
                else None
            )

            tx_hash = _compute_tx_hash(desc, amount, tx_date)
            if skip_duplicates and tx_hash in existing_hashes:
                skipped += 1
                continue
            existing_hashes.add(tx_hash)

            to_insert.append(
                (
                    desc,
                    pred_cat,
                    corr_cat,
                    confidence,
                    confidence_type,
                    amount,
                    source,
                    tx_date,
                    now_iso,
                    tx_hash,
                )
            )

        if to_insert:
            conn.executemany(
                """
                INSERT INTO transactions (
                    description,
                    predicted_category,
                    corrected_category,
                    confidence,
                    confidence_type,
                    amount,
                    source,
                    tx_date,
                    created_at,
                    tx_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                to_insert,
            )

    return len(to_insert), skipped


def get_transactions(
    db_path: Path | str = DEFAULT_DB_PATH,
    limit: int | None = None,
) -> list[dict[str, object]]:
    """Retrieve stored transactions ordered newest-first."""
    init_db(db_path)
    query = """
        SELECT
            id,
            description,
            predicted_category,
            corrected_category,
            COALESCE(corrected_category, predicted_category) AS effective_category,
            confidence,
            confidence_type,
            amount,
            source,
            tx_date,
            created_at
        FROM transactions
        ORDER BY COALESCE(tx_date, created_at) DESC, id DESC
    """
    params: tuple[object, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (int(limit),)

    with _get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def get_transactions_df(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all stored transactions as a DataFrame with stable columns."""
    rows = get_transactions(db_path=db_path)
    if not rows:
        return pd.DataFrame(columns=TRANSACTION_COLUMNS)
    return pd.DataFrame(rows, columns=TRANSACTION_COLUMNS)


def update_corrected_category(
    transaction_id: int,
    corrected_category: str | None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """Store or clear a user-corrected category without overwriting the ML prediction."""
    init_db(db_path)
    cleaned = (
        corrected_category.strip().lower()
        if corrected_category and corrected_category.strip()
        else None
    )
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE transactions
            SET corrected_category = ?
            WHERE id = ?
            """,
            (cleaned, int(transaction_id)),
        )
        return cursor.rowcount > 0


def delete_transaction(
    transaction_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """Delete a single transaction record by ID."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM transactions WHERE id = ?",
            (int(transaction_id),),
        )
        return cursor.rowcount > 0
