"""Headless Streamlit UI smoke and workflow tests using AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.db import get_transactions


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_dashboard_empty_and_single_classification_flow(monkeypatch, tmp_path: Path):
    db_file = tmp_path / "ui_test.db"
    monkeypatch.setenv("SPENDLENS_DB_PATH", str(db_file))

    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    assert len(at.subheader) >= 1

    # Switch to Classify Transaction page
    at.sidebar.radio[0].set_value(":material/bolt: Classify Transaction").run()
    assert not at.exception

    # Submitting empty description triggers validation error
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert len(at.error) == 1

    # Classify valid description with optional amount left blank
    at.text_input(key="classify_desc_input").set_value("UBER TRIP PAYMENT")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert len(at.success) == 1

    saved = get_transactions(db_path=db_file)
    assert len(saved) == 1
    assert saved[0]["predicted_category"] == "transport"
    assert saved[0]["amount"] is None

    # Navigate through Bulk CSV Import, History, and Dashboard
    at.sidebar.radio[0].set_value(":material/upload_file: Bulk CSV Import").run()
    assert not at.exception

    at.sidebar.radio[0].set_value(":material/receipt_long: Transaction History").run()
    assert not at.exception

    at.sidebar.radio[0].set_value(":material/dashboard: Dashboard").run()
    assert not at.exception
    assert len(at.metric) >= 3
