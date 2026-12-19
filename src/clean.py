"""Cleaning pipeline: raw (messy) CSV -> analysis-ready CSV + a cleaning log."""
import json

import numpy as np
import pandas as pd

from .config import CLEAN_LOG, CLEAN_PATH, RAW_PATH
from .features import add_features, tenure_group


def standardise_text(df, cols):
    """Trim spaces and unify case variants, keeping the most common spelling."""
    fixed = 0
    for c in cols:
        s = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
        key = s.str.lower()
        canon = pd.DataFrame({"k": key, "o": s}).groupby("k")["o"].agg(lambda x: x.value_counts().idxmax())
        new = key.map(canon)
        fixed += int((new != df[c].astype(str)).sum())
        df[c] = new
    return df, fixed


def clean(raw):
    log = {"rows_raw": int(len(raw))}
    df = raw.copy()

    before = len(df)
    df = df.drop_duplicates().drop_duplicates(subset="customerID")
    log["duplicates_removed"] = int(before - len(df))

    text_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
    text_cols = [c for c in text_cols if c not in ("customerID", "TotalCharges")]
    df, log["text_values_standardised"] = standardise_text(df, text_cols)

    # TotalCharges arrives as text; blanks belong to brand-new customers (tenure 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    log["monthly_charges_imputed"] = int(df["MonthlyCharges"].isna().sum())
    df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df.groupby("InternetService")["MonthlyCharges"].transform("median"))
    log["total_charges_blank_fixed"] = int(df["TotalCharges"].isna().sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No", "1": "Yes", "0": "No"}).fillna(df["SeniorCitizen"])
    df["churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    df = df.drop(columns="Churn")

    before = len(df)
    df = df[(df["tenure"] >= 0) & (df["MonthlyCharges"] > 0)]
    log["invalid_rows_removed"] = int(before - len(df))

    df = add_features(df)
    df["avg_monthly_spend"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].clip(lower=1), df["MonthlyCharges"]).round(2)
    df["tenure_group"] = tenure_group(df["tenure"])
    df["autopay"] = df["PaymentMethod"].str.contains("automatic")
    df = df.reset_index(drop=True)

    log["rows_clean"] = int(len(df))
    log["churn_rate_pct"] = round(100 * df["churn"].mean(), 1)
    return df, log


def main():
    raw = pd.read_csv(RAW_PATH)
    df, log = clean(raw)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLEAN_LOG.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    CLEAN_LOG.write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    print(f"Saved clean data -> {CLEAN_PATH}")


if __name__ == "__main__":
    main()
