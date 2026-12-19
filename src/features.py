"""Feature engineering shared by the cleaning pipeline, the model and the dashboard."""
import numpy as np
import pandas as pd

from .config import ADDONS, FEATURES


def add_features(df):
    """Adds num_services (counts subscribed services)."""
    df = df.copy()
    df["num_services"] = (
        (df["PhoneService"] == "Yes").astype(int)
        + (df["MultipleLines"] == "Yes").astype(int)
        + (df["InternetService"] != "No").astype(int)
        + sum((df[a] == "Yes").astype(int) for a in ADDONS)
    )
    return df


def build_customer_row(fields):
    """One customer (dict of raw attributes) -> single-row DataFrame ready for the model."""
    f = dict(fields)
    f["TotalCharges"] = float(f["tenure"]) * float(f["MonthlyCharges"])
    f["avg_monthly_spend"] = float(f["MonthlyCharges"])
    return add_features(pd.DataFrame([f]))[FEATURES]


def tenure_group(tenure):
    return pd.cut(tenure, [-1, 12, 24, 48, 72], labels=["0-12 m", "13-24 m", "25-48 m", "49-72 m"]).astype(str)
