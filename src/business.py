"""Retention-campaign simulation: how much money does targeting the riskiest customers save?"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CLEAN_PATH, COLORS, DEFAULT_ASSUMPTIONS, FIG_DIR, REPORTS, SCORED_PATH

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def campaign_value(scored, pct, offer_cost, save_rate, months, margin):
    """Back-test: contact the top `pct`% riskiest customers; compare with real outcomes.

    benefit = (monthly revenue of targeted customers who really would have churned)
              x save_rate x months kept x margin
    cost    = offer_cost x customers contacted
    """
    n = max(int(round(len(scored) * pct / 100)), 0)
    top = scored.sort_values("churn_probability", ascending=False).head(n)
    benefit = float(top.loc[top["churn"] == 1, "MonthlyCharges"].sum() * save_rate * months * margin)
    cost = float(n * offer_cost)
    return {"pct": pct, "contacted": n, "churners_reached": int(top["churn"].sum()),
            "benefit": benefit, "cost": cost, "net": benefit - cost}


def sweep(scored, **assumptions):
    rows = [campaign_value(scored, p, **assumptions) for p in range(0, 101, 1)]
    out = pd.DataFrame(rows)
    full = out.loc[out.pct == 100, "benefit"].iloc[0]
    out["random_net"] = out["pct"] / 100 * full - out["contacted"] * assumptions["offer_cost"]
    return out


def make_chart(curve, best):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(curve["pct"], curve["net"] / 1000, color=COLORS["primary"], lw=2.2, label="Target by model risk score")
    ax.plot(curve["pct"], curve["random_net"] / 1000, color=COLORS["grey"], lw=2, ls="--", label="Target at random")
    ax.axhline(0, color="black", lw=0.8)
    ax.scatter([best["pct"]], [best["net"] / 1000], color=COLORS["accent"], s=70, zorder=5,
               label=f"Best: top {best['pct']:.0f}% (+${best['net'] / 1000:,.0f}k)")
    ax.set(title="Retention campaign net profit", xlabel="% of customers contacted (highest risk first)", ylabel="Net profit ($ thousand)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "15_campaign_roi.png")
    plt.close(fig)


def build_playbook(df, scored, curve, best, assumptions):
    all_row = curve[curve.pct == 100].iloc[0]
    rev_at_risk = df.loc[df.churn == 1, "MonthlyCharges"].sum()
    r = lambda mask: 100 * df.loc[mask, "churn"].mean()
    n_in = lambda mask: int(mask.sum())

    m2m = df.Contract == "Month-to-month"
    first = df.tenure <= 12
    net = df.InternetService != "No"
    no_ts, yes_ts = net & (df.TechSupport == "No"), net & (df.TechSupport == "Yes")
    echeck = df.PaymentMethod == "Electronic check"
    lift = best["net"] - all_row["net"]

    md = ["# Retention Playbook\n",
          f"*Back-test on {len(df):,} customers using out-of-fold model scores and real outcomes. All money figures use the assumptions below; change them in the dashboard.*\n",
          "## 1. Assumptions\n",
          f"- Offer cost **${assumptions['offer_cost']:.0f}** per contacted customer; **{assumptions['save_rate']:.0%}** of would-be churners are kept; "
          f"kept customers stay **{assumptions['months']} more months**; profit margin **{assumptions['margin']:.0%}**.\n",
          "## 2. The size of the prize\n",
          f"- Churned customers represent **${rev_at_risk:,.0f}/month** of revenue (≈ ${rev_at_risk * 12:,.0f}/year).",
          f"- Contacting **everyone** nets **${all_row['net']:,.0f}**; contacting nobody nets $0.",
          f"- Contacting only the **top {best['pct']:.0f}% riskiest** customers ({int(best['contacted']):,} people, reaching {int(best['churners_reached']):,} actual churners) nets **${best['net']:,.0f}**, "
          f"which is **${lift:,.0f} more** than contacting everyone, because model targeting stops spending on customers who would have stayed anyway.\n",
          "## 3. Action plan (ranked by evidence)\n",
          "| # | Target group | Churn rate | Customers | Recommended action |", "|---|---|---|---|---|",
          f"| 1 | Month-to-month contracts | {r(m2m):.0f}% | {n_in(m2m):,} | Offer a discount or free add-on for moving to a 1- or 2-year contract (peer churn: {r(df.Contract != 'Month-to-month'):.0f}%) |",
          f"| 2 | First-year customers (≤12 months) | {r(first):.0f}% | {n_in(first):,} | Onboarding programme: welcome call at month 1, check-in at month 3, loyalty credit at month 6 |",
          f"| 3 | Internet customers without tech support | {r(no_ts):.0f}% | {n_in(no_ts):,} | Free 3-month tech-support trial (customers with it churn at {r(yes_ts):.0f}%) |",
          f"| 4 | Electronic-check payers | {r(echeck):.0f}% | {n_in(echeck):,} | Small bill credit for switching to automatic payment |",
          f"| 5 | Fiber-optic customers | {r(df.InternetService == 'Fiber optic'):.0f}% | {n_in(df.InternetService == 'Fiber optic'):,} | Review price/performance and outage history for fiber; proactive quality check-ins |",
          "",
          "## 4. How to run it\n",
          "1. Score all active customers monthly with the saved model (`models/churn_model.joblib`).",
          f"2. Send the retention offer to the top {best['pct']:.0f}% by risk score; route High-tier customers to a call, Medium-tier to email/SMS.",
          "3. Keep a **control group** (no offer) to measure the real save rate, because the 30% save rate here is an assumption, not a measured fact.",
          "4. Re-train quarterly and track precision, recall and campaign ROI.\n",
          "## 5. Limitations\n",
          "- The save rate and margin are assumptions; actual results depend on offer quality.",
          "- A/B testing is needed to prove causal impact before scaling."]
    return "\n".join(md) + "\n"


def main():
    df, scored = pd.read_csv(CLEAN_PATH), pd.read_csv(SCORED_PATH)
    curve = sweep(scored, **DEFAULT_ASSUMPTIONS)
    best = curve.loc[curve["net"].idxmax()]
    make_chart(curve, best)
    (REPORTS / "retention_playbook.md").write_text(build_playbook(df, scored, curve, best, DEFAULT_ASSUMPTIONS), encoding="utf-8")
    print(f"Best: contact top {best['pct']:.0f}% -> net ${best['net']:,.0f} (all customers: ${curve.loc[100, 'net']:,.0f})")


if __name__ == "__main__":
    main()
