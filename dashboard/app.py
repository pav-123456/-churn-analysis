"""Interactive churn dashboard:  streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.business import campaign_value, sweep
from src.config import (CLEAN_PATH, DEFAULT_ASSUMPTIONS, FIG_DIR, IMPORTANCE_PATH, METRICS_PATH, MODEL_PATH, SCORED_PATH,
                        SEGMENT_SUMMARY_PATH, SEGMENTS_PATH, STATS_PATH)
from src.explain import predict, whatif_actions
from src.model import risk_tier

st.set_page_config(page_title="Customer Churn Dashboard", page_icon="📉", layout="wide")


@st.cache_data
def load():
    if not (CLEAN_PATH.exists() and SCORED_PATH.exists() and MODEL_PATH.exists()):
        from run_pipeline import run  # first run: build everything
        run()
    df = pd.read_csv(CLEAN_PATH)
    seg = pd.read_csv(SEGMENTS_PATH)
    scored = pd.read_csv(SCORED_PATH).merge(seg, on="customerID")
    return df.merge(seg, on="customerID"), scored


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df, scored = load()
bundle = load_model()
metrics = json.loads(Path(METRICS_PATH).read_text())

st.title("📉 Customer Churn Dashboard")
st.caption("Understand who leaves and why, score a customer, and size a retention campaign.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers", f"{len(df):,}")
k2.metric("Churn rate", f"{df['churn'].mean():.1%}")
k3.metric("Monthly revenue lost", f"${df.loc[df.churn == 1, 'MonthlyCharges'].sum():,.0f}")
k4.metric("Model AUC", f"{metrics['test']['auc']:.2f}")

t1, t2, t3, t4, t5 = st.tabs(["Overview", "Drivers & segments", "Risk scorer", "Retention planner", "Model"])

# ------------------------------------------------------------------ overview
with t1:
    col = st.selectbox("Break churn down by", ["Contract", "InternetService", "PaymentMethod", "tenure_group", "TechSupport",
                                              "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "segment"])
    g = df.groupby(col)["churn"].agg(rate="mean", customers="size").reset_index()
    g["rate"] = (g["rate"] * 100).round(1)
    a, b = st.columns(2)
    a.plotly_chart(px.bar(g.sort_values("rate"), x="rate", y=col, orientation="h", text="rate", hover_data=["customers"],
                          title=f"Churn % by {col}", color_discrete_sequence=["#ef4444"]), width="stretch")
    b.image(str(FIG_DIR / "02_survival_by_contract.png"), caption="Kaplan-Meier survival by contract")
    c, d = st.columns(2)
    c.image(str(FIG_DIR / "03_tenure_distribution.png"))
    d.image(str(FIG_DIR / "05_churn_by_service.png"))

# ----------------------------------------------------------------- drivers
with t2:
    st.subheader("Statistical drivers of churn")
    stats_df = pd.read_csv(STATS_PATH)
    top = stats_df.head(12)
    st.plotly_chart(px.bar(top.iloc[::-1], x="effect_size", y="feature", orientation="h", title="Strongest associations (effect size)",
                           color_discrete_sequence=["#4f46e5"]), width="stretch")
    with st.expander("Full test table"):
        st.dataframe(stats_df, width="stretch", hide_index=True)
    st.subheader("Customer segments")
    st.dataframe(pd.read_csv(SEGMENT_SUMMARY_PATH), width="stretch", hide_index=True)
    st.image(str(FIG_DIR / "08_segments.png"))

# -------------------------------------------------------------- risk scorer
with t3:
    st.subheader("Score a customer")
    st.caption("Defaults describe a typical high-risk customer. Change anything and see the risk update.")
    c1, c2, c3 = st.columns(3)
    with c1:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    with c2:
        tenure = st.slider("Tenure (months)", 0, 72, 3)
        monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 75.0, 0.5)
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
    with c3:
        has_net = internet != "No"
        opts = ["Yes", "No"] if has_net else ["No internet service"]
        sec, bak, dev, tech, tv, mov = [st.selectbox(n, opts, index=1 if has_net else 0) for n in
                                        ["Online security", "Online backup", "Device protection", "Tech support", "Streaming TV", "Streaming movies"]]
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multi = st.selectbox("Multiple lines", ["No", "Yes"] if phone == "Yes" else ["No phone service"])
    fields = dict(gender="Male", SeniorCitizen=senior, Partner=partner, Dependents=dependents, PhoneService=phone,
                  MultipleLines=multi, InternetService=internet, OnlineSecurity=sec, OnlineBackup=bak, DeviceProtection=dev,
                  TechSupport=tech, StreamingTV=tv, StreamingMovies=mov, Contract=contract, PaperlessBilling=paperless,
                  PaymentMethod=payment, tenure=tenure, MonthlyCharges=monthly)
    prob = predict(bundle["pipeline"], fields)
    tier = risk_tier(pd.Series([prob]))[0]
    m1, m2 = st.columns(2)
    m1.metric("Churn probability", f"{prob:.0%}")
    m2.metric("Risk tier", tier)
    st.progress(min(max(prob, 0.0), 1.0))
    st.markdown("#### What could lower this customer's risk?")
    actions = [a for a in whatif_actions(bundle["pipeline"], fields) if a[2] < -0.005]
    if actions:
        st.dataframe(pd.DataFrame([{"Action": n, "New risk": f"{p:.0%}", "Change": f"{d * 100:+.0f} pts"} for n, p, d in actions]),
                     hide_index=True, width="stretch")
        st.caption("Tech Support / Online Security add $5 to the monthly bill in this simulation. Model-based estimates, not guarantees.")
    else:
        st.info("No single action changes this customer's risk meaningfully.")

# --------------------------------------------------------- retention planner
with t4:
    st.subheader("Retention campaign calculator")
    a, b, c, d = st.columns(4)
    cost = a.number_input("Offer cost per customer ($)", 1.0, 500.0, DEFAULT_ASSUMPTIONS["offer_cost"], 1.0)
    save = b.slider("Save rate", 0.05, 0.9, DEFAULT_ASSUMPTIONS["save_rate"], 0.05)
    months = c.slider("Extra months kept", 1, 36, DEFAULT_ASSUMPTIONS["months"])
    margin = d.slider("Profit margin", 0.1, 1.0, DEFAULT_ASSUMPTIONS["margin"], 0.05)
    curve = sweep(scored, offer_cost=cost, save_rate=save, months=months, margin=margin)
    best = curve.loc[curve["net"].idxmax()]
    pct = st.slider("% of customers to contact (highest risk first)", 1, 100, int(best["pct"]))
    chosen = campaign_value(scored, pct, cost, save, months, margin)
    x1, x2, x3, x4 = st.columns(4)
    x1.metric("Contacted", f"{chosen['contacted']:,}")
    x2.metric("Churners reached", f"{chosen['churners_reached']:,}")
    x3.metric("Cost", f"${chosen['cost']:,.0f}")
    x4.metric("Net profit", f"${chosen['net']:,.0f}")
    plot = curve.melt(id_vars="pct", value_vars=["net", "random_net"], var_name="strategy", value_name="net profit ($)")
    plot["strategy"] = plot["strategy"].map({"net": "Model targeting", "random_net": "Random targeting"})
    st.plotly_chart(px.line(plot, x="pct", y="net profit ($)", color="strategy", title="Net profit vs % contacted",
                            labels={"pct": "% of customers contacted"}), width="stretch")
    st.success(f"Best with these assumptions: contact the top **{best['pct']:.0f}%** → net profit **${best['net']:,.0f}**.")
    st.markdown("#### Highest-risk customer list")
    tier_pick = st.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High"])
    lst = scored[scored["risk_tier"].isin(tier_pick)].sort_values("churn_probability", ascending=False)
    st.dataframe(lst.drop(columns="churn").head(300), width="stretch", hide_index=True)
    st.download_button("Download list (CSV)", lst.drop(columns="churn").to_csv(index=False).encode(), "at_risk_customers.csv", "text/csv")

# --------------------------------------------------------------------- model
with t5:
    st.subheader(f"Model: {metrics['best_model']}")
    st.dataframe(pd.DataFrame(metrics["models"]), hide_index=True, width="stretch")
    t = metrics["test"]
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("AUC", t["auc"])
    q2.metric("Precision", t["precision"])
    q3.metric("Recall", t["recall"])
    q4.metric("Top-10% churn captured", f"{metrics['top_decile_churn_captured_pct']}%")
    i1, i2 = st.columns(2)
    i1.image(str(FIG_DIR / "09_roc_curves.png"))
    i2.image(str(FIG_DIR / "12_feature_importance.png"))
    i3, i4 = st.columns(2)
    i3.image(str(FIG_DIR / "14_gains_chart.png"))
    i4.image(str(FIG_DIR / "13_calibration.png"))
