"""Customer-level 'what if' analysis: which action would reduce this customer's churn risk the most?"""
from .features import build_customer_row

# action name -> (field changes, extra monthly price in $)
ACTIONS = {
    "Move to a 1-year contract": ({"Contract": "One year"}, 0.0),
    "Move to a 2-year contract": ({"Contract": "Two year"}, 0.0),
    "Add Tech Support": ({"TechSupport": "Yes"}, 5.0),
    "Add Online Security": ({"OnlineSecurity": "Yes"}, 5.0),
    "Switch to bank-transfer autopay": ({"PaymentMethod": "Bank transfer (automatic)"}, 0.0),
    "Switch to credit-card autopay": ({"PaymentMethod": "Credit card (automatic)"}, 0.0),
}


def _applicable(name, f):
    needs_internet = name in ("Add Tech Support", "Add Online Security")
    if needs_internet and f["InternetService"] == "No":
        return False
    changes, _ = ACTIONS[name]
    return any(f.get(k) != v for k, v in changes.items())


def predict(pipeline, fields):
    return float(pipeline.predict_proba(build_customer_row(fields))[:, 1][0])


def whatif_actions(pipeline, fields):
    """Returns [(action, new_probability, change_in_probability)], best first. Negative change = lower risk."""
    base = predict(pipeline, fields)
    out = []
    for name, (changes, price) in ACTIONS.items():
        if not _applicable(name, fields):
            continue
        new = {**fields, **changes, "MonthlyCharges": float(fields["MonthlyCharges"]) + price}
        p = predict(pipeline, new)
        out.append((name, p, p - base))
    return sorted(out, key=lambda r: r[2])
