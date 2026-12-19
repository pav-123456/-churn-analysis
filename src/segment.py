"""Customer segmentation with K-Means on tenure, monthly charges and number of services."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import CLEAN_PATH, COLORS, FIG_DIR, REPORTS, SEGMENT_SUMMARY_PATH, SEGMENTS_PATH

FEATS = ["tenure", "MonthlyCharges", "num_services"]


def segment_customers(df, k=4, seed=42):
    X = StandardScaler().fit_transform(df[FEATS])
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    sil = float(silhouette_score(X, km.labels_, sample_size=min(4000, len(df)), random_state=seed))
    prof = df.assign(_c=km.labels_).groupby("_c")[["tenure", "MonthlyCharges"]].mean()
    order = prof["MonthlyCharges"].rank(method="first")
    names, used = {}, {}
    for i, r in prof.iterrows():
        spend = "premium" if order[i] == len(prof) else "budget" if order[i] == 1 else "mid-spend"
        base = ("Established " if r["tenure"] >= df["tenure"].mean() else "Newer ") + spend
        used[base] = used.get(base, 0) + 1
        names[i] = base if used[base] == 1 else f"{base} ({used[base]})"
    seg = pd.Series(km.labels_).map(names)
    return seg, sil


def summarise(df, seg):
    d = df.assign(segment=seg.values)
    s = d.groupby("segment").agg(customers=("churn", "size"), churn_rate_pct=("churn", lambda x: round(100 * x.mean(), 1)),
                                 avg_tenure=("tenure", "mean"), avg_monthly=("MonthlyCharges", "mean"),
                                 avg_services=("num_services", "mean"), revenue=("MonthlyCharges", "sum")).round(1)
    s["revenue_share_pct"] = (100 * s["revenue"] / s["revenue"].sum()).round(1)
    return s.drop(columns="revenue").sort_values("churn_rate_pct", ascending=False)


def main():
    df = pd.read_csv(CLEAN_PATH)
    seg, sil = segment_customers(df)
    pd.DataFrame({"customerID": df["customerID"], "segment": seg}).to_csv(SEGMENTS_PATH, index=False)
    summary = summarise(df, seg)
    summary.to_csv(SEGMENT_SUMMARY_PATH)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    palette = ["#4f46e5", "#f59e0b", "#ef4444", "#22c55e", "#06b6d4", "#a855f7"]
    for c, name in zip(palette, sorted(seg.unique())):
        m = seg.values == name
        ax[0].scatter(df.loc[m, "tenure"], df.loc[m, "MonthlyCharges"], s=6, alpha=0.4, color=c, label=name)
    ax[0].set(title="Customer segments", xlabel="Tenure (months)", ylabel="Monthly charges ($)")
    ax[0].legend(markerscale=3, fontsize=8)
    ax[1].barh(summary.index[::-1], summary["churn_rate_pct"][::-1], color=COLORS["bad"])
    ax[1].set(title="Churn rate by segment", xlabel="% churned")
    for i, v in enumerate(summary["churn_rate_pct"][::-1]):
        ax[1].text(v + 0.5, i, f"{v:.0f}%", va="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_segments.png")
    plt.close(fig)

    md = ["# Customer Segments\n", f"K-Means (k=4) on tenure, monthly charges and number of services. Silhouette score: **{sil:.2f}**.\n",
          "| Segment | Customers | Churn % | Avg tenure | Avg $/month | Avg services | Revenue share % |", "|---|---|---|---|---|---|---|"]
    md += [f"| {i} | {r.customers:.0f} | {r.churn_rate_pct} | {r.avg_tenure} | {r.avg_monthly} | {r.avg_services} | {r.revenue_share_pct} |"
           for i, r in summary.iterrows()]
    worst = summary.index[0]
    md += ["", f"**Priority segment:** *{worst}* has the highest churn ({summary.loc[worst, 'churn_rate_pct']}%) "
               f"and holds {summary.loc[worst, 'revenue_share_pct']}% of monthly revenue."]
    (REPORTS / "segments.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
