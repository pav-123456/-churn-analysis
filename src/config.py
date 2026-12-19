"""Shared paths, column lists and business assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "telco_customer_churn_raw.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "clean_churn.csv"
SCORED_PATH = ROOT / "data" / "processed" / "scored_customers.csv"
SEGMENTS_PATH = ROOT / "data" / "processed" / "segments.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
SQL_PATH = ROOT / "sql" / "queries.sql"

REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"
CLEAN_LOG = REPORTS / "cleaning_log.json"
METRICS_PATH = REPORTS / "model_metrics.json"
STATS_PATH = REPORTS / "statistical_tests.csv"
IMPORTANCE_PATH = REPORTS / "feature_importance.csv"
SEGMENT_SUMMARY_PATH = REPORTS / "segment_summary.csv"

TARGET = "churn"
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
CATEGORICAL = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
               "InternetService", *ADDONS, "Contract", "PaperlessBilling", "PaymentMethod"]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "num_services", "avg_monthly_spend"]
FEATURES = CATEGORICAL + NUMERIC

# Retention-campaign assumptions (editable in the dashboard)
DEFAULT_ASSUMPTIONS = {
    "offer_cost": 25.0,   # cost of the retention offer per contacted customer ($)
    "save_rate": 0.30,    # share of would-be churners the offer actually keeps
    "months": 12,         # extra months a saved customer stays
    "margin": 0.50,       # profit margin on monthly revenue
}

COLORS = {"primary": "#4f46e5", "accent": "#f59e0b", "bad": "#ef4444", "good": "#22c55e", "grey": "#94a3b8"}
