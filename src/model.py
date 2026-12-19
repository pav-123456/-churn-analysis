"""Churn prediction: compare models, tune the decision threshold, explain, and score every customer."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (CATEGORICAL, CLEAN_PATH, COLORS, FEATURES, FIG_DIR, IMPORTANCE_PATH, METRICS_PATH, MODEL_PATH,
                     NUMERIC, REPORTS, SCORED_PATH, TARGET)

SEED = 42
P, A, BAD = COLORS["primary"], COLORS["accent"], COLORS["bad"]
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def preprocessor():
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
                              ("num", StandardScaler(), NUMERIC)])


def candidates():
    return {
        "Logistic Regression": Pipeline([("prep", preprocessor()), ("clf", LogisticRegression(max_iter=2000))]),
        "Random Forest": Pipeline([("prep", preprocessor()),
                                   ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=SEED))]),
        "Gradient Boosting": Pipeline([("prep", preprocessor()),
                                       ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=3, random_state=SEED))]),
    }


def best_f1_threshold(y, p):
    grid = np.arange(0.05, 0.85, 0.01)
    f1s = [f1_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def risk_tier(p):
    return pd.cut(p, [-1, 0.30, 0.60, 2], labels=["Low", "Medium", "High"]).astype(str)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name)
    plt.close(fig)


def gains_curve(y, p):
    order = np.argsort(-p)
    y_sorted = np.asarray(y)[order]
    x = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    return x, np.cumsum(y_sorted) / y_sorted.sum()


def train():
    df = pd.read_csv(CLEAN_PATH)
    X, y = df[FEATURES], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    rows, fitted = [], {}
    for name, pipe in candidates().items():
        cv_auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=1)
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        fitted[name] = (pipe, p)
        rows.append({"model": name, "cv_auc": round(cv_auc.mean(), 4), "cv_auc_std": round(cv_auc.std(), 4),
                     "test_auc": round(roc_auc_score(yte, p), 4), "test_pr_auc": round(average_precision_score(yte, p), 4),
                     "brier": round(brier_score_loss(yte, p), 4)})
    table = pd.DataFrame(rows).sort_values("cv_auc", ascending=False).reset_index(drop=True)
    best = table.loc[0, "model"]
    pipe, p_te = fitted[best]

    # threshold chosen on training data only (out-of-fold), then applied to the untouched test set
    oof = cross_val_predict(clone(candidates()[best]), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    thr = best_f1_threshold(ytr, oof)
    pred = p_te >= thr
    cm = confusion_matrix(yte, pred)
    x_g, g = gains_curve(yte, p_te)
    top_decile = float(g[int(0.1 * len(g)) - 1])

    metrics = {
        "best_model": best, "threshold": round(thr, 2), "models": table.to_dict("records"),
        "test": {"auc": round(roc_auc_score(yte, p_te), 3), "pr_auc": round(average_precision_score(yte, p_te), 3),
                 "accuracy": round(accuracy_score(yte, pred), 3), "precision": round(precision_score(yte, pred), 3),
                 "recall": round(recall_score(yte, pred), 3), "f1": round(f1_score(yte, pred), 3)},
        "confusion_matrix": cm.tolist(), "top_decile_churn_captured_pct": round(100 * top_decile, 1),
        "train_rows": int(len(Xtr)), "test_rows": int(len(Xte)), "base_churn_rate_pct": round(100 * y.mean(), 1),
    }

    # permutation importance on held-out data (model-agnostic, on the original columns)
    imp = permutation_importance(pipe, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
    importance = (pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean, "std": imp.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))
    importance.to_csv(IMPORTANCE_PATH, index=False)

    # ----- charts -----
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for (name, (_, p)), c in zip(fitted.items(), [P, A, BAD]):
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC {roc_auc_score(yte, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
    _save(fig, "09_roc_curves.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    pr, rc, _ = precision_recall_curve(yte, p_te)
    ax.plot(rc, pr, color=P, lw=2)
    ax.axhline(yte.mean(), color="grey", ls=":", label=f"Baseline ({yte.mean():.2f})")
    ax.set(title=f"Precision-recall: {best}", xlabel="Recall", ylabel="Precision")
    ax.legend()
    _save(fig, "10_precision_recall.png")

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Purples")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=14, color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Stay", "Churn"])
    ax.set_yticks([0, 1], ["Stay", "Churn"])
    ax.set(title=f"Confusion matrix (threshold {thr:.2f})", xlabel="Predicted", ylabel="Actual")
    _save(fig, "11_confusion_matrix.png")

    top = importance.head(10)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top["feature"][::-1], top["importance"][::-1], xerr=top["std"][::-1], color=P)
    ax.set(title="What drives the prediction? (permutation importance)", xlabel="Drop in AUC when feature is shuffled")
    _save(fig, "12_feature_importance.png")

    frac, mean_p = calibration_curve(yte, p_te, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(mean_p, frac, "o-", color=P, label=best)
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    ax.set(title="Calibration: do probabilities mean what they say?", xlabel="Predicted probability", ylabel="Actual churn rate")
    ax.legend()
    _save(fig, "13_calibration.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x_g * 100, g * 100, color=P, lw=2, label="Model")
    ax.plot([0, 100], [0, 100], "k--", label="Random")
    ax.set(title="Gains chart: churners captured by contacting top-risk customers", xlabel="% of customers contacted", ylabel="% of churners reached")
    ax.legend()
    _save(fig, "14_gains_chart.png")

    # ----- final model on all data + out-of-fold scores for every customer -----
    final = clone(candidates()[best]).fit(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "threshold": thr, "model_name": best, "features": FEATURES}, MODEL_PATH, compress=3)
    oof_all = cross_val_predict(clone(candidates()[best]), X, y, cv=cv, method="predict_proba")[:, 1]
    scored = df[["customerID", "Contract", "InternetService", "tenure", "MonthlyCharges", TARGET]].copy()
    scored["churn_probability"] = oof_all.round(4)
    scored["risk_tier"] = risk_tier(oof_all)
    scored.to_csv(SCORED_PATH, index=False)

    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    write_report(metrics, table, importance)
    return metrics


def write_report(m, table, imp):
    t = m["test"]
    md = ["# Model Report\n",
          f"**Task:** predict which customers will churn. **Best model:** {m['best_model']} (selected by 5-fold CV AUC on the training set; "
          f"{m['train_rows']:,} train / {m['test_rows']:,} test customers, base churn rate {m['base_churn_rate_pct']}%).\n",
          "## Model comparison\n", "| Model | CV AUC | Test AUC | Test PR-AUC | Brier |", "|---|---|---|---|---|"]
    md += [f"| {r['model']} | {r['cv_auc']} ± {r['cv_auc_std']} | {r['test_auc']} | {r['test_pr_auc']} | {r['brier']} |" for r in m["models"]]
    (tn, fp), (fn, tp) = m["confusion_matrix"]
    md += ["", f"## Test-set performance at threshold {m['threshold']}\n",
           f"- AUC **{t['auc']}**, PR-AUC {t['pr_auc']}, accuracy {t['accuracy']}.",
           f"- Of customers flagged as churners, **{t['precision']:.0%}** really churn (precision); the model finds **{t['recall']:.0%}** of actual churners (recall); F1 {t['f1']}.",
           f"- Confusion matrix: {tp} churners caught, {fn} missed, {fp} false alarms, {tn} correctly left alone.",
           f"- **Contacting the top 10% highest-risk customers reaches {m['top_decile_churn_captured_pct']}% of all churners** (random contact would reach 10%).\n",
           "## Top drivers (permutation importance)\n"]
    md += [f"{i + 1}. **{r.feature}** (AUC drop {r.importance:.3f})" for i, r in enumerate(imp.head(6).itertuples())]
    md += ["", "## Method notes\n",
           "- Stratified train/test split; the decision threshold is tuned on out-of-fold training predictions, so the test set is never used for tuning.",
           "- Probabilities are not re-weighted, so they can be used directly for expected-value maths in the retention simulation.",
           "- Every customer also gets an out-of-fold risk score (`data/processed/scored_customers.csv`) so the business simulation never scores a customer with a model that saw them.",
           "- Caveat: on the included synthetic data the linear signal is strong, so simple models perform as well as complex ones; on real data compare again."]
    (REPORTS / "model_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    m = train()
    print(json.dumps({k: m[k] for k in ("best_model", "threshold", "test", "top_decile_churn_captured_pct")}, indent=2))
    print(pd.DataFrame(m["models"]))


if __name__ == "__main__":
    main()
