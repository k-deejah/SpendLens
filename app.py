"""SpendLens — ML-powered financial transaction categorization application."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.db import (
    DEFAULT_DB_PATH,
    create_transaction,
    create_transactions_bulk,
    delete_transaction,
    get_transactions_df,
    init_db,
    update_corrected_category,
)
from src.predict import DEFAULT_MODEL_PATH, load_model, predict_batch, predict_transaction
from src.preprocessing import validate_bulk_csv

BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "models" / "evaluation_metrics.json"

CATEGORIES = ["bills", "food", "income", "shopping", "transfer", "transport"]

CATEGORY_DESCRIPTIONS = {
    "bills": "Recurring utilities, rent, subscriptions, and household service payments.",
    "food": "Restaurants, groceries, eateries, cafes, and food delivery.",
    "income": "Salary deposits, freelance/business receipts, dividends, and returns.",
    "shopping": "Retail, electronics, clothing, bookstores, and online purchases.",
    "transfer": "Bank transfers, peer-to-peer payments, remittances, and savings moves.",
    "transport": "Ride-hailing, fuel, public transit, flights, and vehicle upkeep.",
}

SAMPLE_EXAMPLES = [
    "POS PURCHASE AT CHICKEN REPUBLIC",
    "UBER TRIP PAYMENT",
    "ELECTRICITY BILL PAYMENT",
    "ONLINE SHOPPING PAYMENT",
    "BANK TRANSFER TO FRIEND",
    "MONTHLY SALARY CREDIT",
]

SAMPLE_BULK_CSV = (
    "date,description,amount\n"
    "2026-12-01,POS PURCHASE AT CHICKEN REPUBLIC,4500\n"
    "2026-12-02,UBER TRIP PAYMENT,3200\n"
    "2026-12-03,ELECTRICITY BILL PAYMENT,18500\n"
    "2026-12-04,MONTHLY SALARY CREDIT,350000\n"
    "2026-12-05,TRANSFER TO SAVINGS,50000\n"
)


def _get_db_path() -> Path:
    env_path = os.environ.get("SPENDLENS_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


@st.cache_resource
def _cached_model(model_path_str: str):
    return load_model(Path(model_path_str))


@st.cache_data(ttl=60)
def _load_metrics(metrics_path_str: str) -> dict[str, object] | None:
    path = Path(metrics_path_str)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _detect_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {col.lower().strip(): col for col in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for col in columns:
        col_low = col.lower()
        if any(cand in col_low for cand in candidates):
            return col
    return None


def _format_confidence(confidence: object, confidence_type: object) -> str:
    if confidence is None or (isinstance(confidence, float) and pd.isna(confidence)):
        return "N/A"
    if str(confidence_type) == "predicted_probability":
        return f"{float(confidence):.1f}%"
    return f"{float(confidence):.2f}"


def _render_dashboard(df: pd.DataFrame, metrics: dict[str, object] | None) -> None:
    st.title("Financial Overview")
    st.caption("ML-categorized transaction analytics and model telemetry.")

    if df.empty:
        with st.container(border=True):
            st.subheader("No transactions recorded yet")
            st.write(
                "Classify a single description under **Classify Transaction** or "
                "upload a bank statement under **Bulk CSV Import** to populate your dashboard."
            )
        if metrics:
            _render_model_telemetry(metrics)
        return

    has_amounts = bool(df["amount"].notna().any())
    total_count = int(len(df))
    corrected_count = int(df["corrected_category"].notna().sum())
    agreement_pct = ((total_count - corrected_count) / total_count) * 100

    with st.container(horizontal=True):
        st.metric("Total transactions", f"{total_count:,}", border=True)

        if has_amounts:
            amt_df = df.dropna(subset=["amount"]).copy()
            income_total = float(
                amt_df.loc[amt_df["effective_category"] == "income", "amount"].abs().sum()
            )
            spend_total = float(
                amt_df.loc[amt_df["effective_category"] != "income", "amount"].abs().sum()
            )
            st.metric("Recorded income", f"₦{income_total:,.2f}", border=True)
            st.metric("Recorded spending", f"₦{spend_total:,.2f}", border=True)
        else:
            top_cat = str(df["effective_category"].mode().iloc[0]).title()
            active_cats = int(df["effective_category"].nunique())
            st.metric("Active categories", str(active_cats), border=True)
            st.metric("Top category", top_cat, border=True)

        st.metric(
            "Model agreement",
            f"{agreement_pct:.1f}%",
            delta=f"{corrected_count} manual overrides" if corrected_count else "No overrides",
            border=True,
        )

    if has_amounts and df["amount"].isna().any():
        missing_amt = int(df["amount"].isna().sum())
        st.info(
            f"{missing_amt} of {total_count} transactions have no amount attached; "
            "monetary totals reflect only transactions with numeric amounts.",
            title="Partial amount coverage",
        )
    elif not has_amounts:
        st.info(
            "No numeric amounts are stored for current transactions, so analytics "
            "below reflect transaction counts and category distributions.",
            title="Count-based summary",
        )

    col_left, col_right = st.columns(2, gap="medium")

    with col_left:
        with st.container(border=True):
            if has_amounts:
                spend_rows = df[
                    (df["effective_category"] != "income") & df["amount"].notna()
                ].copy()
                st.subheader("Spending by category (₦)")
                if spend_rows.empty:
                    st.caption("No expense transactions with amounts yet.")
                else:
                    spend_rows["abs_amount"] = spend_rows["amount"].abs()
                    by_cat = (
                        spend_rows.groupby("effective_category")["abs_amount"]
                        .sum()
                        .sort_values(ascending=False)
                        .rename("Amount (₦)")
                    )
                    st.bar_chart(
                        by_cat,
                        alt="Bar chart showing total spending by category in Naira",
                    )
            else:
                st.subheader("Transactions by category")
                counts = (
                    df["effective_category"]
                    .value_counts()
                    .rename("Transactions")
                )
                st.bar_chart(
                    counts,
                    alt="Bar chart showing transaction count by category",
                )

    with col_right:
        with st.container(border=True):
            st.subheader("Category breakdown")
            breakdown_rows = []
            for cat, grp in df.groupby("effective_category"):
                row_entry: dict[str, object] = {
                    "Category": str(cat).title(),
                    "Count": int(len(grp)),
                    "Share (%)": round((len(grp) / total_count) * 100, 1),
                }
                if has_amounts:
                    row_entry["Total (₦)"] = round(
                        float(grp["amount"].dropna().abs().sum()), 2
                    )
                breakdown_rows.append(row_entry)

            breakdown_df = pd.DataFrame(breakdown_rows).sort_values(
                by="Count", ascending=False
            )
            st.dataframe(
                breakdown_df,
                hide_index=True,
                width="stretch",
                alt="Category distribution summary table",
            )

    with st.container(border=True):
        st.subheader("Recent transactions")
        recent = df.head(10).copy()
        recent["Category"] = recent["effective_category"].str.title()
        recent["Predicted"] = recent["predicted_category"].str.title()
        recent["Confidence"] = [
            _format_confidence(c, t)
            for c, t in zip(recent["confidence"], recent["confidence_type"])
        ]
        display_cols = ["description", "Category", "Predicted", "Confidence", "source"]
        if has_amounts:
            display_cols.insert(3, "amount")
        recent_view = recent[display_cols].rename(
            columns={
                "description": "Description",
                "amount": "Amount (₦)",
                "source": "Source",
            }
        )
        st.dataframe(
            recent_view,
            hide_index=True,
            width="stretch",
            alt="Recent classified transactions table",
        )

    if metrics:
        _render_model_telemetry(metrics)


def _render_model_telemetry(metrics: dict[str, object]) -> None:
    with st.expander("Model evaluation summary", expanded=False):
        test_info = metrics.get("held_out_test", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected model", str(metrics.get("selected_model", "Unknown")))
        c2.metric("Training rows", str(metrics.get("dataset_rows", "—")))
        if isinstance(test_info, dict):
            c3.metric(
                "Held-out accuracy",
                f"{float(test_info.get('accuracy', 0)) * 100:.1f}%",
            )
            c4.metric(
                "Held-out macro F1",
                f"{float(test_info.get('macro_f1', 0)):.3f}",
            )
        st.caption(
            "Metrics come from an 80/20 stratified split after 4-fold training-only "
            "cross-validation. Because the bundled dataset has 60 labelled samples, "
            "treat probabilities as uncalibrated confidence indicators."
        )


def _set_sample_description(sample: str) -> None:
    st.session_state.classify_desc_input = sample
    st.session_state.last_prediction = None


def _reset_classify_form() -> None:
    st.session_state.classify_desc_input = ""
    st.session_state.last_prediction = None


def _render_classify_page(model, db_path: Path) -> None:
    st.title("Classify Transaction")
    st.caption("Predict a transaction category from its text description and save it to SQLite.")

    if "classify_desc_input" not in st.session_state:
        st.session_state.classify_desc_input = ""
    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None

    col_main, col_side = st.columns([1.45, 1], gap="large")

    with col_side:
        with st.container(border=True):
            st.subheader("Quick examples")
            st.caption("Click an example to populate the description input.")
            for idx, sample in enumerate(SAMPLE_EXAMPLES):
                st.button(
                    sample,
                    key=f"sample_btn_{idx}",
                    width="stretch",
                    on_click=_set_sample_description,
                    args=(sample,),
                )

        with st.container(border=True):
            st.subheader("How classification works")
            st.write(
                "Descriptions are cleaned (lowercased, punctuation and long numeric "
                "reference IDs removed) and passed through a TF-IDF + classifier pipeline."
            )

    with col_main:
        with st.form("classify_single_form"):
            description = st.text_input(
                "Transaction description",
                key="classify_desc_input",
                placeholder="e.g. UBER TRIP PAYMENT",
            )
            amount_val = st.number_input(
                "Amount in ₦ (optional)",
                min_value=0.0,
                value=None,
                step=100.0,
                placeholder="Leave blank if unavailable",
            )
            submitted = st.form_submit_button(
                "Classify and save",
                type="primary",
                width="stretch",
                icon=":material/bolt:",
            )

        if submitted:
            try:
                result = predict_transaction(description, model=model)
            except ValueError as exc:
                st.error(str(exc), title="Invalid transaction description")
                st.session_state.last_prediction = None
            else:
                tx_id = create_transaction(
                    description=str(result["description"]),
                    predicted_category=str(result["category"]),
                    confidence=result["confidence"],  # type: ignore[arg-type]
                    confidence_type=str(result["confidence_type"]),
                    amount=float(amount_val) if amount_val is not None else None,
                    source="manual",
                    db_path=db_path,
                )
                result["saved_id"] = tx_id
                result["amount"] = float(amount_val) if amount_val is not None else None
                st.session_state.last_prediction = result

        last = st.session_state.last_prediction
        if last:
            with st.container(border=True):
                cat = str(last["category"])
                st.success(
                    f"Saved transaction #{last['saved_id']} to history.",
                    icon=":material/check_circle:",
                )
                top_left, top_right = st.columns([2, 1])
                top_left.subheader(cat.title())
                top_left.write(CATEGORY_DESCRIPTIONS.get(cat, "Predicted spending category."))

                if last["confidence"] is not None:
                    top_right.metric("Model score", f"{last['confidence']:.1f}%")
                elif last.get("decision_margin") is not None:
                    top_right.metric("Decision margin", f"{last['decision_margin']}")
                else:
                    top_right.metric("Confidence", "Unavailable")

                st.caption(str(last["confidence_note"]))

                probs = last.get("probabilities") or {}
                if isinstance(probs, dict) and probs:
                    prob_df = (
                        pd.DataFrame(
                            [{"Category": k.title(), "Score (%)": v} for k, v in probs.items()]
                        )
                        .sort_values("Score (%)", ascending=False)
                        .set_index("Category")
                    )
                    st.bar_chart(
                        prob_df,
                        alt="Bar chart of class probability scores for the predicted transaction",
                    )

                st.button(
                    "Classify another transaction",
                    icon=":material/refresh:",
                    width="content",
                    on_click=_reset_classify_form,
                )


def _render_bulk_import_page(model, db_path: Path) -> None:
    st.title("Bulk CSV Import")
    st.caption("Upload a bank statement or CSV export to classify and store transactions in batch.")

    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button(
            "Download sample CSV template",
            data=SAMPLE_BULK_CSV.encode("utf-8"),
            file_name="spendlens_sample_transactions.csv",
            mime="text/csv",
            icon=":material/download:",
        )

    uploaded = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        help="CSV must contain at least a transaction description column.",
    )

    if uploaded is None:
        with st.container(border=True):
            st.subheader("Ready for batch classification")
            st.write(
                "Upload any CSV containing transaction descriptions. You can map custom "
                "column names (such as `Narration`, `Debit`, `Credit`, or `Amount`) before running the model."
            )
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not read the uploaded CSV file: {exc}", title="Invalid CSV file")
        return

    if raw_df.empty or len(raw_df.columns) == 0:
        st.error("The uploaded CSV contains no rows or columns.", title="Empty CSV")
        return

    columns = [str(c) for c in raw_df.columns]
    raw_df.columns = columns

    default_desc = _detect_column(
        columns, ("description", "narration", "remarks", "details", "memo", "merchant")
    )
    default_amt = _detect_column(columns, ("amount", "value", "total"))
    default_debit = _detect_column(columns, ("debit", "withdrawal", "outflow"))
    default_credit = _detect_column(columns, ("credit", "deposit", "inflow"))
    default_date = _detect_column(columns, ("date", "tx_date", "posted", "timestamp"))

    with st.container(border=True):
        st.subheader("Map CSV columns")
        c1, c2, c3 = st.columns(3)
        desc_col = c1.selectbox(
            "Description column (required)",
            options=columns,
            index=columns.index(default_desc) if default_desc in columns else 0,
        )
        amt_modes = ["None (descriptions only)", "Single Amount column", "Debit / Credit columns"]
        initial_mode_idx = 0
        if default_amt:
            initial_mode_idx = 1
        elif default_debit or default_credit:
            initial_mode_idx = 2

        amt_mode = c2.selectbox("Amount columns", options=amt_modes, index=initial_mode_idx)
        date_options = ["None"] + columns
        date_choice = c3.selectbox(
            "Date column (optional)",
            options=date_options,
            index=date_options.index(default_date) if default_date in date_options else 0,
        )

        amount_col = None
        debit_col = None
        credit_col = None
        if amt_mode == "Single Amount column":
            amount_col = st.selectbox(
                "Select Amount column",
                options=columns,
                index=columns.index(default_amt) if default_amt in columns else 0,
            )
        elif amt_mode == "Debit / Credit columns":
            dc1, dc2 = st.columns(2)
            debit_options = ["None"] + columns
            credit_options = ["None"] + columns
            d_sel = dc1.selectbox(
                "Debit column",
                options=debit_options,
                index=debit_options.index(default_debit) if default_debit in debit_options else 0,
            )
            c_sel = dc2.selectbox(
                "Credit column",
                options=credit_options,
                index=credit_options.index(default_credit) if default_credit in credit_options else 0,
            )
            debit_col = None if d_sel == "None" else d_sel
            credit_col = None if c_sel == "None" else c_sel

        run_batch = st.button(
            "Classify CSV rows",
            type="primary",
            icon=":material/auto_awesome:",
        )

    if run_batch:
        try:
            valid_df, skipped_rows = validate_bulk_csv(
                raw_df,
                description_col=desc_col,
                amount_col=amount_col,
                debit_col=debit_col,
                credit_col=credit_col,
                date_col=None if date_choice == "None" else date_choice,
            )
            preds = predict_batch(valid_df["description"].tolist(), model=model)
        except ValueError as exc:
            st.error(str(exc), title="Validation error")
            return

        classified_df = pd.DataFrame(
            [
                {
                    "description": item["description"],
                    "predicted_category": item["category"],
                    "corrected_category": "",
                    "confidence": item["confidence"],
                    "confidence_type": item["confidence_type"],
                    "amount": valid_df.iloc[i]["amount"],
                    "tx_date": valid_df.iloc[i]["date"],
                }
                for i, item in enumerate(preds)
            ]
        )
        st.session_state.bulk_preview_df = classified_df
        st.session_state.bulk_skipped_rows = skipped_rows

    preview_df = st.session_state.get("bulk_preview_df")
    if isinstance(preview_df, pd.DataFrame) and not preview_df.empty:
        skipped = int(st.session_state.get("bulk_skipped_rows", 0))
        if skipped:
            st.warning(
                f"Skipped {skipped} row(s) with missing or unusable descriptions.",
                title="Skipped invalid rows",
            )

        st.subheader(f"Preview & review ({len(preview_df)} classified rows)")
        st.caption(
            "Optionally override any prediction in the `corrected_category` column before saving or downloading."
        )

        edited_preview = st.data_editor(
            preview_df,
            key="bulk_preview_editor",
            width="stretch",
            hide_index=True,
            alt="Preview table of batch-classified transactions with optional category correction",
            column_config={
                "description": st.column_config.TextColumn("Description", disabled=True),
                "predicted_category": st.column_config.TextColumn("Predicted", disabled=True),
                "corrected_category": st.column_config.SelectboxColumn(
                    "Override Category",
                    options=[""] + CATEGORIES,
                    help="Leave blank to keep the model's prediction.",
                ),
                "confidence": st.column_config.NumberColumn(
                    "Score", format="%.1f", disabled=True
                ),
                "confidence_type": st.column_config.TextColumn("Score Type", disabled=True),
                "amount": st.column_config.NumberColumn("Amount (₦)", format="%.2f", disabled=True),
                "tx_date": st.column_config.TextColumn("Date", disabled=True),
            },
        )

        export_df = edited_preview.copy()
        export_df["final_category"] = export_df.apply(
            lambda r: r["corrected_category"]
            if str(r["corrected_category"]).strip()
            else r["predicted_category"],
            axis=1,
        )

        with st.container(horizontal=True):
            st.download_button(
                "Download classified CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="spendlens_classified.csv",
                mime="text/csv",
                icon=":material/download:",
            )
            skip_dupes = st.checkbox("Skip duplicate rows already in history", value=True)
            if st.button(
                "Save batch to history",
                type="primary",
                icon=":material/save:",
            ):
                records = export_df.to_dict(orient="records")
                for rec in records:
                    rec["source"] = "csv_import"
                inserted, dupes = create_transactions_bulk(
                    records, skip_duplicates=skip_dupes, db_path=db_path
                )
                st.success(
                    f"Saved {inserted} transaction(s) to SQLite"
                    + (f" ({dupes} duplicate(s) skipped)." if dupes else "."),
                    icon=":material/check_circle:",
                )


def _render_history_page(db_path: Path) -> None:
    st.title("Transaction History")
    st.caption("Inspect stored predictions, apply manual corrections, or export your history.")

    df = get_transactions_df(db_path=db_path)

    if df.empty:
        with st.container(border=True):
            st.subheader("No saved transactions yet")
            st.write(
                "Transactions saved from **Classify Transaction** or **Bulk CSV Import** "
                "will persist here across refreshes."
            )
        return

    with st.container(horizontal=True):
        st.metric("Stored records", f"{len(df):,}", border=True)
        overrides = int(df["corrected_category"].notna().sum())
        st.metric("Manual corrections", f"{overrides:,}", border=True)
        if df["amount"].notna().any():
            income_total = float(
                df.loc[
                    (df["effective_category"] == "income") & df["amount"].notna(),
                    "amount",
                ]
                .abs()
                .sum()
            )
            expense_total = float(
                df.loc[
                    (df["effective_category"] != "income") & df["amount"].notna(),
                    "amount",
                ]
                .abs()
                .sum()
            )
            st.metric("Income (with amounts)", f"₦{income_total:,.2f}", border=True)
            st.metric("Expenses (with amounts)", f"₦{expense_total:,.2f}", border=True)

    with st.container(horizontal=True, vertical_alignment="bottom"):
        search_query = st.text_input(
            "Filter by description",
            placeholder="Search merchant or keyword...",
        )
        cat_filter = st.multiselect(
            "Filter by effective category",
            options=sorted(df["effective_category"].unique().tolist()),
        )

    filtered = df.copy()
    if search_query.strip():
        filtered = filtered[
            filtered["description"].str.contains(search_query.strip(), case=False, na=False)
        ]
    if cat_filter:
        filtered = filtered[filtered["effective_category"].isin(cat_filter)]

    if filtered.empty:
        st.info("No transactions match the current filter.", title="No matches")
        return

    editor_df = pd.DataFrame(
        {
            "id": filtered["id"].astype(int),
            "description": filtered["description"],
            "predicted_category": filtered["predicted_category"],
            "corrected_category": filtered["corrected_category"].fillna(""),
            "confidence": filtered["confidence"],
            "amount": filtered["amount"],
            "source": filtered["source"],
            "created_at": filtered["created_at"],
            "delete": False,
        }
    )

    st.caption(
        "Edit **Corrected Category** to override a prediction (the original ML prediction is preserved), "
        "or tick **Delete** and click **Apply Changes**."
    )

    edited = st.data_editor(
        editor_df,
        key="history_editor",
        width="stretch",
        hide_index=True,
        alt="Editable transaction history table for correcting categories and deleting records",
        column_config={
            "id": st.column_config.NumberColumn("ID", disabled=True, width="small"),
            "description": st.column_config.TextColumn("Description", disabled=True),
            "predicted_category": st.column_config.TextColumn(
                "ML Prediction", disabled=True
            ),
            "corrected_category": st.column_config.SelectboxColumn(
                "Corrected Category",
                options=[""] + CATEGORIES,
                help="Select a category to override the ML prediction, or blank to revert.",
            ),
            "confidence": st.column_config.NumberColumn(
                "Score", format="%.1f", disabled=True
            ),
            "amount": st.column_config.NumberColumn(
                "Amount (₦)", format="%.2f", disabled=True
            ),
            "source": st.column_config.TextColumn("Source", disabled=True),
            "created_at": st.column_config.TextColumn("Saved (UTC)", disabled=True),
            "delete": st.column_config.CheckboxColumn("Delete", default=False),
        },
    )

    with st.container(horizontal=True):
        if st.button("Apply changes", type="primary", icon=":material/save:"):
            updated_count = 0
            deleted_count = 0
            orig_map = editor_df.set_index("id").to_dict(orient="index")
            for _, row in edited.iterrows():
                tx_id = int(row["id"])
                if bool(row["delete"]):
                    if delete_transaction(tx_id, db_path=db_path):
                        deleted_count += 1
                    continue
                new_corr = str(row["corrected_category"]).strip().lower()
                old_corr = str(orig_map[tx_id]["corrected_category"]).strip().lower()
                if new_corr != old_corr:
                    if update_corrected_category(
                        tx_id, new_corr if new_corr else None, db_path=db_path
                    ):
                        updated_count += 1

            if updated_count or deleted_count:
                st.success(
                    f"Updated {updated_count} correction(s) and deleted {deleted_count} record(s).",
                    icon=":material/check_circle:",
                )
                st.rerun()
            else:
                st.info("No changes detected.")

        st.download_button(
            "Download history CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="spendlens_history.csv",
            mime="text/csv",
            icon=":material/download:",
        )


def main() -> None:
    st.set_page_config(
        page_title="SpendLens | ML Transaction Classifier",
        page_icon=":material/account_balance_wallet:",
        layout="wide",
    )

    db_path = _get_db_path()
    init_db(db_path)

    try:
        model = _cached_model(str(DEFAULT_MODEL_PATH))
    except FileNotFoundError as exc:
        st.error(str(exc), title="Model artifact missing")
        st.stop()

    metrics = _load_metrics(str(METRICS_PATH))

    with st.sidebar:
        st.subheader(":material/account_balance_wallet: SpendLens")
        st.caption("ML transaction categorization")
        st.divider()

        nav_options = [
            ":material/dashboard: Dashboard",
            ":material/bolt: Classify Transaction",
            ":material/upload_file: Bulk CSV Import",
            ":material/receipt_long: Transaction History",
        ]
        selected_nav = st.radio(
            "Navigation",
            options=nav_options,
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(f"Database: `{db_path.name}`")
        if metrics:
            st.caption(f"Model: {metrics.get('selected_model', 'Pipeline')}")

    if selected_nav.endswith("Dashboard"):
        _render_dashboard(get_transactions_df(db_path=db_path), metrics)
    elif selected_nav.endswith("Classify Transaction"):
        _render_classify_page(model, db_path)
    elif selected_nav.endswith("Bulk CSV Import"):
        _render_bulk_import_page(model, db_path)
    elif selected_nav.endswith("Transaction History"):
        _render_history_page(db_path)


if __name__ == "__main__":
    main()
