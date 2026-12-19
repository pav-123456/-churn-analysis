import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.analyze import cramers_v, kaplan_meier, median_survival, run_tests
from src.business import campaign_value, sweep
from src.clean import clean
from src.config import FEATURES, TARGET
from src.explain import whatif_actions
from src.features import add_features, build_customer_row
from src.generate_sample_data import generate
from src.model import candidates, risk_tier
from src.segment import segment_customers
from src.sql_analysis import run_queries


@pytest.fixture(scope="module")
def data():
    raw = generate(n=3000, seed=11)
    df, log = clean(raw)
    return raw, df, log


# ------------------------------------------------------------------ cleaning
def test_cleaning_fixes_known_problems(data):
    raw, df, log = data
    assert len(df) < len(raw) and not df["customerID"].duplicated().any()
    assert df["TotalCharges"].notna().all() and (df["TotalCharges"] >= 0).all()
    assert set(df["churn"].unique()) <= {0, 1}
    assert df["Contract"].isin(["Month-to-month", "One year", "Two year"]).all()
    assert df["InternetService"].isin(["DSL", "Fiber optic", "No"]).all()
    assert df.loc[df.tenure == 0, "TotalCharges"].eq(0).all()
    assert log["rows_clean"] == len(df)


def test_num_services_counts_correctly():
    row = pd.DataFrame([{"PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL", "OnlineSecurity": "Yes",
                         "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "Yes", "StreamingTV": "No",
                         "StreamingMovies": "No"}])
    assert add_features(row)["num_services"].iloc[0] == 5


# ---------------------------------------------------------------- statistics
def test_kaplan_meier_hand_example():
    t, s = kaplan_meier([1, 2, 3], [1, 1, 0])
    assert list(t) == [0, 1, 2]
    assert s == pytest.approx([1.0, 2 / 3, 1 / 3])
    assert median_survival(t, s) == 2


def test_cramers_v_extremes():
    x = pd.Series(list("aabbaabb" * 25))
    assert cramers_v(x, x)[0] == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert cramers_v(pd.Series(rng.choice(["a", "b"], 2000)), pd.Series(rng.choice([0, 1], 2000)))[0] < 0.1


def test_contract_is_top_driver(data):
    tests = run_tests(data[1])
    assert tests.loc[tests["test"] == "chi-square", "feature"].iloc[0] in ("Contract", "tenure_group")


# ---------------------------------------------------------------------- SQL
def test_sql_queries_run_and_match_pandas(data):
    df = data[1]
    res = run_queries(df)
    assert len(res) == 7
    sql_rate = res["churn_by_contract"].set_index("Contract")["churn_pct"]
    pandas_rate = (df.groupby("Contract")["churn"].mean() * 100).round(1)
    assert sql_rate.sort_index().tolist() == pytest.approx(pandas_rate.sort_index().tolist())


# ------------------------------------------------------------------ segments
def test_segments_cover_all_customers(data):
    seg, sil = segment_customers(data[1])
    assert len(seg) == len(data[1]) and seg.nunique() == 4 and sil > 0.1


# --------------------------------------------------------------------- model
@pytest.fixture(scope="module")
def fitted(data):
    df = data[1]
    Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df[TARGET], test_size=0.25, stratify=df[TARGET], random_state=0)
    pipe = candidates()["Logistic Regression"].fit(Xtr, ytr)
    return pipe, Xte, yte


def test_model_beats_chance(fitted):
    pipe, Xte, yte = fitted
    assert roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]) > 0.75


def test_risk_tiers():
    assert list(risk_tier(pd.Series([0.1, 0.45, 0.9]))) == ["Low", "Medium", "High"]


def test_whatif_longer_contract_lowers_risk(fitted):
    pipe = fitted[0]
    f = dict(gender="Male", SeniorCitizen="No", Partner="No", Dependents="No", PhoneService="Yes", MultipleLines="No",
             InternetService="Fiber optic", OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
             StreamingTV="No", StreamingMovies="No", Contract="Month-to-month", PaperlessBilling="Yes",
             PaymentMethod="Electronic check", tenure=3, MonthlyCharges=75.0)
    actions = whatif_actions(pipe, f)
    assert actions[0][0] in ("Move to a 2-year contract", "Move to a 1-year contract") and actions[0][2] < 0
    assert build_customer_row(f).shape == (1, len(FEATURES))
    # no internet -> can't add tech support
    f2 = {**f, "InternetService": "No", "OnlineSecurity": "No internet service", "TechSupport": "No internet service"}
    assert all(a[0] != "Add Tech Support" for a in whatif_actions(pipe, f2))


# ------------------------------------------------------------------ business
def test_campaign_value_arithmetic():
    scored = pd.DataFrame({"churn_probability": [0.9, 0.8, 0.2, 0.1], "churn": [1, 1, 0, 0], "MonthlyCharges": [100, 50, 80, 60]})
    r = campaign_value(scored, 50, offer_cost=10, save_rate=0.5, months=10, margin=0.5)
    assert r["contacted"] == 2 and r["churners_reached"] == 2
    assert r["benefit"] == pytest.approx(150 * 0.5 * 10 * 0.5)
    assert r["cost"] == 20 and r["net"] == pytest.approx(r["benefit"] - 20)
    assert campaign_value(scored, 0, 10, 0.5, 10, 0.5)["net"] == 0


def test_model_targeting_beats_random(fitted):
    pipe, Xte, yte = fitted
    scored = pd.DataFrame({"churn_probability": pipe.predict_proba(Xte)[:, 1], "churn": yte.values,
                           "MonthlyCharges": Xte["MonthlyCharges"].values})
    curve = sweep(scored, offer_cost=25, save_rate=0.3, months=12, margin=0.5)
    assert curve["net"].max() > curve.loc[curve.pct == 100, "net"].iloc[0]
    assert (curve.loc[10:60, "net"] > curve.loc[10:60, "random_net"]).all()
