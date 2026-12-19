"""EDA: statistical tests, Kaplan-Meier survival curves, charts and an auto-written insights report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import CATEGORICAL, CLEAN_PATH, COLORS, FIG_DIR, REPORTS, STATS_PATH

P, A, BAD, GOOD = COLORS["primary"], COLORS["accent"], COLORS["bad"], COLORS["good"]
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


# ---------------------------------------------------------------- statistics
def cramers_v(x, y):
    """Association strength between two categorical variables (0 = none, 1 = perfect)."""
    ct = pd.crosstab(x, y)
    chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
    k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (ct.values.sum() * k))) if k > 0 else 0.0, float(p)


def kaplan_meier(durations, events):
    """Kaplan-Meier survival estimate. durations = months as customer, events = 1 if churned."""
    d, e = np.asarray(durations), np.asarray(events)
    times = np.unique(d[e == 1])
    surv, s = [], 1.0
    for t in times:
        at_risk = (d >= t).sum()
        died = ((d == t) & (e == 1)).sum()
        s *= 1 - died / at_risk
        surv.append(s)
    return np.concatenate([[0], times]), np.concatenate([[1.0], surv])


def median_survival(times, surv):
    below = np.where(surv <= 0.5)[0]
    return float(times[below[0]]) if len(below) else None


def run_tests(df):
    rows = []
    for c in CATEGORICAL + ["tenure_group", "autopay"]:
        v, p = cramers_v(df[c].astype(str), df["churn"])
        rows.append({"feature": c, "test": "chi-square", "effect_size": round(v, 3), "p_value": p})
    for c in ["tenure", "MonthlyCharges", "num_services"]:
        a, b = df.loc[df.churn == 1, c], df.loc[df.churn == 0, c]
        u, p = stats.mannwhitneyu(a, b)
        rows.append({"feature": c, "test": "Mann-Whitney U", "effect_size": round(abs(2 * u / (len(a) * len(b)) - 1), 3), "p_value": p})
    out = pd.DataFrame(rows).sort_values("effect_size", ascending=False).reset_index(drop=True)
    out["significant_5pct"] = out["p_value"] < 0.05
    return out


# ------------------------------------------------------------------- charts
def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name)
    plt.close(fig)


def rate(df, col):
    return (df.groupby(col)["churn"].mean() * 100).sort_values(ascending=False)


def make_charts(df, tests):
    # 1. overview
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    counts = df["churn"].map({0: "Stayed", 1: "Churned"}).value_counts()
    ax[0].bar(counts.index, counts.values, color=[P, BAD])
    ax[0].set(title=f"Customers: {df['churn'].mean():.1%} churned", ylabel="Customers")
    r = rate(df, "Contract")
    ax[1].bar(r.index, r.values, color=[BAD, A, GOOD])
    ax[1].set(title="Churn rate by contract", ylabel="% churned")
    for i, v in enumerate(r.values):
        ax[1].text(i, v + 1, f"{v:.0f}%", ha="center")
    _save(fig, "01_churn_overview.png")

    # 2. survival curves
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for (name, g), c in zip(df.groupby("Contract"), [BAD, A, GOOD]):
        t, s = kaplan_meier(g["tenure"], g["churn"])
        ax.step(t, s, where="post", label=name, color=c, lw=2)
    ax.axhline(0.5, color="grey", ls=":")
    ax.set(title="Customer survival by contract (Kaplan-Meier)", xlabel="Months as customer",
           ylabel="Share still subscribed", ylim=(0, 1.02))
    ax.legend()
    _save(fig, "02_survival_by_contract.png")

    # 3. tenure distribution
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.hist([df.loc[df.churn == 0, "tenure"], df.loc[df.churn == 1, "tenure"]], bins=24, stacked=True,
            color=[P, BAD], label=["Stayed", "Churned"])
    ax.set(title="Tenure distribution: churn happens early", xlabel="Tenure (months)", ylabel="Customers")
    ax.legend()
    _save(fig, "03_tenure_distribution.png")

    # 4. monthly charges
    fig, ax = plt.subplots(figsize=(7.5, 4))
    data = [df.loc[(df.InternetService == s) & (df.churn == c), "MonthlyCharges"]
            for s in ["DSL", "Fiber optic", "No"] for c in (0, 1)]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6,
                    positions=[1, 2, 3.5, 4.5, 6, 7])
    for patch, c in zip(bp["boxes"], [P, BAD] * 3):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_xticks([1.5, 4, 6.5], ["DSL", "Fiber optic", "No internet"])
    ax.set(title="Monthly charges by internet type (blue = stayed, red = churned)", ylabel="$ per month")
    _save(fig, "04_monthly_charges.png")

    # 5. churn by service
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, col in zip(axes.ravel(), ["InternetService", "TechSupport", "OnlineSecurity", "PaymentMethod"]):
        r = rate(df, col)
        ax.barh(r.index[::-1], r.values[::-1], color=A)
        ax.set(title=f"Churn % by {col}")
        for i, v in enumerate(r.values[::-1]):
            ax.text(v + 0.5, i, f"{v:.0f}%", va="center", fontsize=9)
    _save(fig, "05_churn_by_service.png")

    # 6. effect sizes
    top = tests.head(12)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.barh(top["feature"][::-1], top["effect_size"][::-1], color=P)
    ax.set(title="Strongest associations with churn (effect size)", xlabel="Cramér's V / rank-biserial")
    _save(fig, "06_effect_sizes.png")

    # 7. correlation
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "num_services", "churn"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, shrink=0.8)
    ax.set_title("Correlation matrix")
    _save(fig, "07_correlation.png")


# ------------------------------------------------------------------- report
def build_report(df, tests):
    n, cr = len(df), df["churn"].mean()
    rev_total, rev_lost = df["MonthlyCharges"].sum(), df.loc[df.churn == 1, "MonthlyCharges"].sum()
    c = rate(df, "Contract")
    tg = rate(df, "tenure_group")
    fi, dsl = rate(df, "InternetService").get("Fiber optic"), rate(df, "InternetService").get("DSL")
    ts = rate(df[df.InternetService != "No"], "TechSupport")
    osec = rate(df[df.InternetService != "No"], "OnlineSecurity")
    pm = rate(df, "PaymentMethod")
    ap = rate(df, "autopay")
    m2m = df[df.Contract == "Month-to-month"]
    t, s = kaplan_meier(m2m["tenure"], m2m["churn"])
    med = median_survival(t, s)
    med_txt = (f"half of month-to-month customers have left by month {med:.0f}" if med is not None
               else "fewer than half of month-to-month customers leave within the observed 72 months")
    first_year_share = 100 * df.loc[df.churn == 1, "tenure"].le(12).mean()
    combo = df[(df.Contract == "Month-to-month") & (df.InternetService == "Fiber optic") & (df.PaymentMethod == "Electronic check")]
    combo_rate = 100 * combo["churn"].mean() if len(combo) else float("nan")
    top5 = tests[tests["test"] == "chi-square"].head(5)

    L = ["# Churn Insights\n",
         f"*Computed from `data/processed/clean_churn.csv` ({n:,} customers). Re-run `python run_pipeline.py` after swapping in real data and every number updates.*\n",
         "## 1. The problem\n",
         f"- Overall churn rate: **{cr:.1%}** ({int(df['churn'].sum()):,} of {n:,} customers).",
         f"- Revenue leaving: churned customers paid **${rev_lost:,.0f} per month**, i.e. **{100 * rev_lost / rev_total:.1f}%** of monthly recurring revenue (≈ **${rev_lost * 12:,.0f} per year**).\n",
         "## 2. Key findings\n",
         f"1. **Contract type is the biggest lever.** Month-to-month customers churn at **{c['Month-to-month']:.0f}%** vs **{c['One year']:.0f}%** on one-year and **{c['Two year']:.0f}%** on two-year contracts "
         f"(**{c['Month-to-month'] / max(c['Two year'], 0.1):.0f}x** difference). Survival analysis: {med_txt}.",
         f"2. **Churn happens early.** Customers in their first year churn at **{tg['0-12 m']:.0f}%** vs **{tg['49-72 m']:.0f}%** after four years. "
         f"**{first_year_share:.0f}%** of all churners leave within 12 months.",
         f"3. **Fiber-optic customers are riskier**: {fi:.0f}% churn vs {dsl:.0f}% for DSL, even though they pay more. Price and service quality are worth investigating.",
         f"4. **Support and security services protect against churn.** Among internet customers, churn is {ts.get('No', float('nan')):.0f}% without tech support vs {ts.get('Yes', float('nan')):.0f}% with it; "
         f"{osec.get('No', float('nan')):.0f}% without online security vs {osec.get('Yes', float('nan')):.0f}% with it.",
         f"5. **Payment method matters.** Electronic-check customers churn at **{pm.get('Electronic check', float('nan')):.0f}%**; customers on automatic payment churn at {ap.get(True, float('nan')):.0f}% vs {ap.get(False, float('nan')):.0f}% for manual payment.",
         f"6. **A high-risk combination:** month-to-month + fiber + electronic check customers churn at **{combo_rate:.0f}%** ({len(combo):,} customers).\n",
         "## 3. Statistical evidence\n",
         "Chi-square tests (categorical) and Mann-Whitney U tests (numeric) were run against churn. Effect size shows *how strong* the link is; p-values only show it is unlikely to be chance (with thousands of rows almost everything is significant, so rank by effect size).\n",
         "Top 5 categorical drivers by Cramér's V: " + ", ".join(f"**{r.feature}** ({r.effect_size:.2f})" for r in top5.itertuples()) + ".\n",
         "Full table: `reports/statistical_tests.csv`.\n",
         "## 4. Limitations\n",
         "- Associations, not proof of cause; the data is a single snapshot with no billing complaints, network quality or competitor-offer data.",
         "- Survival curves treat customers who are still active as censored (not yet churned)."]
    return "\n".join(L) + "\n"


def main():
    df = pd.read_csv(CLEAN_PATH)
    tests = run_tests(df)
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tests.to_csv(STATS_PATH, index=False)
    make_charts(df, tests)
    (REPORTS / "churn_insights.md").write_text(build_report(df, tests), encoding="utf-8")
    print(f"Saved EDA charts, {STATS_PATH.name} and churn_insights.md")


if __name__ == "__main__":
    main()
