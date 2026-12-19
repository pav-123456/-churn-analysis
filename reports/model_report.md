# Model Report

**Task:** predict which customers will churn. **Best model:** Logistic Regression (selected by 5-fold CV AUC on the training set; 5,634 train / 1,409 test customers, base churn rate 26.9%).

## Model comparison

| Model | CV AUC | Test AUC | Test PR-AUC | Brier |
|---|---|---|---|---|
| Logistic Regression | 0.8593 ± 0.0073 | 0.8645 | 0.6724 | 0.13 |
| Gradient Boosting | 0.8526 ± 0.0075 | 0.86 | 0.661 | 0.1318 |
| Random Forest | 0.8505 ± 0.0085 | 0.8525 | 0.6398 | 0.1354 |

## Test-set performance at threshold 0.31

- AUC **0.865**, PR-AUC 0.672, accuracy 0.793.
- Of customers flagged as churners, **58%** really churn (precision); the model finds **80%** of actual churners (recall); F1 0.677.
- Confusion matrix: 305 churners caught, 75 missed, 216 false alarms, 813 correctly left alone.
- **Contacting the top 10% highest-risk customers reaches 26.6% of all churners** (random contact would reach 10%).

## Top drivers (permutation importance)

1. **Contract** (AUC drop 0.127)
2. **tenure** (AUC drop 0.091)
3. **MonthlyCharges** (AUC drop 0.026)
4. **avg_monthly_spend** (AUC drop 0.023)
5. **PaymentMethod** (AUC drop 0.011)
6. **InternetService** (AUC drop 0.006)

## Method notes

- Stratified train/test split; the decision threshold is tuned on out-of-fold training predictions, so the test set is never used for tuning.
- Probabilities are not re-weighted, so they can be used directly for expected-value maths in the retention simulation.
- Every customer also gets an out-of-fold risk score (`data/processed/scored_customers.csv`) so the business simulation never scores a customer with a model that saw them.
- Caveat: on the included synthetic data the linear signal is strong, so simple models perform as well as complex ones; on real data compare again.
