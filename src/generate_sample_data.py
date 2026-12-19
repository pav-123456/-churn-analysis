"""Generate a realistic, deliberately MESSY telecom churn dataset.

The columns match the public IBM "Telco Customer Churn" file (Kaggle), so you can
drop the real CSV at data/raw/telco_customer_churn_raw.csv and re-run the pipeline
without changing any code.
"""
import numpy as np
import pandas as pd

from .config import RAW_PATH


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def generate(n=7043, seed=42, target_rate=0.265):
    rng = np.random.default_rng(seed)
    yes = lambda p: rng.random(n) < p

    gender = rng.choice(["Male", "Female"], n)
    senior = yes(0.16)
    partner = yes(0.48)
    dependents = rng.random(n) < np.where(partner, 0.40, 0.15)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24])
    mean_t = np.select([contract == "Month-to-month", contract == "One year"], [17, 38], 57)
    tenure = np.clip(rng.gamma(2.2, mean_t / 2.2, n).round(), 1, 72).astype(int)

    phone = yes(0.90)
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    phone = phone | (internet == "No")
    multiple = phone & yes(0.42)
    has_net = internet != "No"
    addon = {k: has_net & yes(p) for k, p in [("OnlineSecurity", .29), ("OnlineBackup", .35), ("DeviceProtection", .34),
                                               ("TechSupport", .29), ("StreamingTV", .38), ("StreamingMovies", .39)]}
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                         n, p=[0.34, 0.23, 0.22, 0.21])
    paperless = yes(0.59)

    monthly = np.where(phone, 20.0, 0.0) + np.where(multiple, 5.0, 0.0)
    monthly += np.select([internet == "DSL", internet == "Fiber optic"], [25.0, 50.0], 0.0)
    for k in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]:
        monthly += 5.0 * addon[k]
    for k in ["StreamingTV", "StreamingMovies"]:
        monthly += 10.0 * addon[k]
    monthly = np.clip(monthly + rng.normal(0, 2, n), 18.25, 118.75).round(2)
    total = (monthly * tenure * rng.uniform(0.97, 1.03, n)).round(2)

    # ---- churn probability: the "true" drivers hidden in the data ----------
    z = (np.select([contract == "Month-to-month", contract == "One year"], [1.2, -0.5], -1.5)
         + np.select([internet == "Fiber optic", internet == "DSL"], [0.9, -0.1], -0.9)
         - 0.045 * tenure - 0.6 * addon["TechSupport"] - 0.5 * addon["OnlineSecurity"]
         + 0.55 * (payment == "Electronic check") + 0.25 * paperless + 0.35 * senior
         + 0.012 * (monthly - 65) - 0.3 * dependents - 0.15 * partner)
    lo, hi = -10.0, 10.0
    for _ in range(60):  # find intercept that gives the target churn rate
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _sigmoid(mid + z).mean() < target_rate else (lo, mid)
    churn = rng.random(n) < _sigmoid((lo + hi) / 2 + z)

    ids = [f"{rng.integers(1000, 9999)}-{''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 5))}" for _ in range(n)]
    ids = list(dict.fromkeys(ids))
    while len(ids) < n:
        ids.append(f"{rng.integers(1000, 9999)}-{''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 5))}x")

    yn = lambda b: np.where(b, "Yes", "No")
    svc = lambda a: np.where(has_net, yn(a), "No internet service")
    df = pd.DataFrame({
        "customerID": ids[:n], "gender": gender, "SeniorCitizen": senior.astype(int), "Partner": yn(partner),
        "Dependents": yn(dependents), "tenure": tenure, "PhoneService": yn(phone),
        "MultipleLines": np.where(phone, yn(multiple), "No phone service"), "InternetService": internet,
        **{k: svc(v) for k, v in addon.items()}, "Contract": contract, "PaperlessBilling": yn(paperless),
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total.astype(object), "Churn": yn(churn),
    })

    # ---- inject real-world mess --------------------------------------------
    pick = lambda frac: rng.choice(n, int(n * frac), replace=False)
    zero = pick(11 / n)
    df.loc[zero, ["tenure", "Churn"]] = [0, "No"]
    df.loc[zero, "TotalCharges"] = " "           # blank string, a classic trap in the real file
    df.loc[pick(0.005), "Contract"] = "Month-to-month "
    df.loc[pick(0.005), "InternetService"] = "fiber optic"
    df.loc[pick(0.004), "PaymentMethod"] = "ELECTRONIC CHECK"
    df.loc[pick(0.003), "MonthlyCharges"] = np.nan
    dupes = df.sample(frac=0.005, random_state=seed)
    return pd.concat([df, dupes], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(RAW_PATH, index=False)
    print(f"Wrote {len(df):,} messy rows -> {RAW_PATH}")


if __name__ == "__main__":
    main()
