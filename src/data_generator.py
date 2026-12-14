"""
SpendLens - Data Generator
Generates realistic synthetic financial data for the dashboard.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random


def generate_transactions(n=200, seed=42):
    """Generate synthetic transaction history."""
    np.random.seed(seed)
    random.seed(seed)

    categories = {
        "Food & Dining": (-1, 0.25),
        "Transport": (-1, 0.10),
        "Shopping": (-1, 0.15),
        "Utilities": (-1, 0.08),
        "Entertainment": (-1, 0.07),
        "Healthcare": (-1, 0.05),
        "Rent": (-1, 0.12),
        "Freelance Payment": (1, 0.08),
        "Salary": (1, 0.06),
        "Investments": (1, 0.04),
    }

    merchants = {
        "Food & Dining": ["Grocery Shopping", "Restaurant", "Coffee Shop", "Fast Food", "Bakery"],
        "Transport": ["Uber", "Fuel Station", "Bus Pass", "Parking", "Train Ticket"],
        "Shopping": ["Amazon", "H&M", "IKEA", "Electronics Store", "Bookstore"],
        "Utilities": ["Electricity Bill", "Water Bill", "Internet Bill", "Gas Bill"],
        "Entertainment": ["Netflix", "Spotify", "Online Subscription", "Cinema", "Gaming"],
        "Healthcare": ["Pharmacy", "Doctor Visit", "Gym Membership", "Dental"],
        "Rent": ["Rent Payment"],
        "Freelance Payment": ["Freelance Payment", "Consulting Fee", "Project Payment"],
        "Salary": ["Salary Deposit", "Dividend Payout"],
        "Investments": ["Stock Dividend", "Bond Interest", "Crypto Returns"],
    }

    cards = ["Platinum Plus Visa", "Freedom Unlimited Mastercard"]
    statuses = ["Completed", "Completed", "Completed", "Pending"]

    end_date = datetime(2026, 12, 2)
    start_date = end_date - timedelta(days=365)

    rows = []
    for _ in range(n):
        cat = random.choices(list(categories.keys()),
                             weights=[v[1] for v in categories.values()])[0]
        sign, _ = categories[cat]
        merchant = random.choice(merchants[cat])
        card = random.choice(cards)
        status = random.choice(statuses)
        date = start_date + timedelta(days=random.randint(0, 365))

        if sign == -1:
            amount = -round(random.uniform(5, 500), 2)
        else:
            amount = round(random.uniform(100, 2000), 2)

        rows.append({
            "date": date,
            "merchant": merchant,
            "category": cat,
            "amount": amount,
            "card": card,
            "status": status,
        })

    df = pd.DataFrame(rows).sort_values("date", ascending=False).reset_index(drop=True)
    return df


def generate_cashflow(df):
    """Aggregate weekly income and expense for cashflow chart."""
    df = df.copy()
    df["week"] = df["date"].dt.to_period("W").apply(lambda r: r.start_time)
    df["income"] = df["amount"].where(df["amount"] > 0, 0)
    df["expense"] = df["amount"].where(df["amount"] < 0, 0).abs()
    cashflow = df.groupby("week")[["income", "expense"]].sum().reset_index()
    return cashflow.tail(12)


def generate_net_worth_breakdown(df):
    """Return spending by category for the donut chart."""
    expense = df[df["amount"] < 0].copy()
    expense["amount"] = expense["amount"].abs()
    breakdown = expense.groupby("category")["amount"].sum().reset_index()
    breakdown.columns = ["category", "total"]
    return breakdown.sort_values("total", ascending=False)


def get_summary_stats(df):
    """Return high-level KPI numbers."""
    this_month = df[df["date"].dt.to_period("M") == pd.Period("2026-12")]
    last_month = df[df["date"].dt.to_period("M") == pd.Period("2026-11")]

    def safe_pct(curr, prev):
        if prev == 0:
            return 0.0
        return round((curr - prev) / abs(prev) * 100, 1)

    income_now = this_month[this_month["amount"] > 0]["amount"].sum()
    income_prev = last_month[last_month["amount"] > 0]["amount"].sum()
    spend_now = this_month[this_month["amount"] < 0]["amount"].abs().sum()
    spend_prev = last_month[last_month["amount"] < 0]["amount"].abs().sum()

    return {
        "total_earning": round(income_now, 2),
        "total_spending": round(spend_now, 2),
        "total_income": round(income_now * 1.1, 2),
        "total_revenue": round(income_now * 0.9, 2),
        "earning_pct": safe_pct(income_now, income_prev),
        "spending_pct": safe_pct(spend_now, spend_prev),
        "total_balance": 25647.00,
        "net_worth": 1_377_000,
        "card_balances": {
            "Platinum Plus Visa": 415_000,
            "Freedom Unlimited Mastercard": 532_000,
        },
    }
