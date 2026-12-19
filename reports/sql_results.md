# SQL Analysis Results

Queries live in `sql/queries.sql` (SQLite; uses GROUP BY, CASE, CTEs and window functions).

## Churn By Contract

```sql
SELECT Contract,
       COUNT(*)                                   AS customers,
       ROUND(100.0 * AVG(churn), 1)               AS churn_pct,
       ROUND(AVG(MonthlyCharges), 2)              AS avg_monthly_charge
FROM customers
GROUP BY Contract
ORDER BY churn_pct DESC;
```

| Contract | customers | churn_pct | avg_monthly_charge |
|---|---|---|---|
| Month-to-month | 3875 | 43.6 | 61.32 |
| One year | 1470 | 10.4 | 61.86 |
| Two year | 1698 | 3.2 | 61.65 |

## Revenue At Risk By Contract

```sql
SELECT Contract,
       ROUND(SUM(MonthlyCharges), 0)                                        AS monthly_revenue,
       ROUND(SUM(CASE WHEN churn = 1 THEN MonthlyCharges ELSE 0 END), 0)     AS monthly_revenue_lost,
       ROUND(100.0 * SUM(CASE WHEN churn = 1 THEN MonthlyCharges ELSE 0 END) / SUM(MonthlyCharges), 1) AS pct_lost
FROM customers
GROUP BY Contract
ORDER BY monthly_revenue_lost DESC;
```

| Contract | monthly_revenue | monthly_revenue_lost | pct_lost |
|---|---|---|---|
| Month-to-month | 237599.0 | 120368.0 | 50.7 |
| One year | 90932.0 | 11365.0 | 12.5 |
| Two year | 104683.0 | 4082.0 | 3.9 |

## Payment Method Ranking

```sql
WITH r AS (
    SELECT PaymentMethod, COUNT(*) AS customers, 100.0 * AVG(churn) AS churn_pct
    FROM customers
    GROUP BY PaymentMethod
)
SELECT PaymentMethod, customers, ROUND(churn_pct, 1) AS churn_pct,
       RANK() OVER (ORDER BY churn_pct DESC) AS risk_rank
FROM r;
```

| PaymentMethod | customers | churn_pct | risk_rank |
|---|---|---|---|
| Electronic check | 2428 | 32.0 | 1 |
| Mailed check | 1619 | 24.5 | 2 |
| Credit card (automatic) | 1472 | 24.5 | 3 |
| Bank transfer (automatic) | 1524 | 23.8 | 4 |

## Tenure Cohorts

```sql
SELECT tenure_group,
       COUNT(*)                       AS customers,
       SUM(churn)                     AS churned,
       ROUND(100.0 * AVG(churn), 1)   AS churn_pct,
       ROUND(100.0 * SUM(SUM(churn)) OVER (ORDER BY tenure_group) / SUM(SUM(churn)) OVER (), 1) AS cumulative_pct_of_all_churn
FROM customers
GROUP BY tenure_group
ORDER BY tenure_group;
```

| tenure_group | customers | churned | churn_pct | cumulative_pct_of_all_churn |
|---|---|---|---|---|
| 0-12 m | 1933 | 919 | 47.5 | 48.4 |
| 13-24 m | 1947 | 650 | 33.4 | 82.7 |
| 25-48 m | 1877 | 294 | 15.7 | 98.2 |
| 49-72 m | 1286 | 35 | 2.7 | 100.0 |

## High Risk Segment

```sql
SELECT Contract, InternetService, PaymentMethod,
       COUNT(*)                       AS customers,
       ROUND(100.0 * AVG(churn), 1)   AS churn_pct
FROM customers
GROUP BY Contract, InternetService, PaymentMethod
HAVING COUNT(*) >= 50
ORDER BY churn_pct DESC
LIMIT 5;
```

| Contract | InternetService | PaymentMethod | customers | churn_pct |
|---|---|---|---|---|
| Month-to-month | Fiber optic | Electronic check | 554 | 70.9 |
| Month-to-month | Fiber optic | Mailed check | 387 | 60.5 |
| Month-to-month | Fiber optic | Bank transfer (automatic) | 380 | 58.4 |
| Month-to-month | Fiber optic | Credit card (automatic) | 360 | 57.8 |
| Month-to-month | DSL | Electronic check | 465 | 44.9 |

## Service Bundle Effect

```sql
SELECT CASE WHEN num_services <= 2 THEN '1-2 services'
            WHEN num_services <= 5 THEN '3-5 services'
            ELSE '6+ services' END   AS bundle,
       COUNT(*)                      AS customers,
       ROUND(100.0 * AVG(churn), 1)  AS churn_pct,
       ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge
FROM customers
GROUP BY bundle
ORDER BY churn_pct DESC;
```

| bundle | customers | churn_pct | avg_monthly_charge |
|---|---|---|---|
| 3-5 services | 4061 | 32.3 | 71.44 |
| 6+ services | 980 | 29.0 | 86.81 |
| 1-2 services | 2002 | 15.1 | 28.97 |

## Biggest Lost Customers

```sql
SELECT customerID, Contract, tenure, MonthlyCharges, ROUND(TotalCharges, 0) AS lifetime_revenue
FROM customers
WHERE churn = 1
ORDER BY TotalCharges DESC
LIMIT 5;
```

| customerID | Contract | tenure | MonthlyCharges | lifetime_revenue |
|---|---|---|---|---|
| 2199-YGEAH | Two year | 72 | 84.22 | 6242.0 |
| 2695-KSCBH | One year | 71 | 82.5 | 5960.0 |
| 6506-PAPDY | One year | 72 | 82.81 | 5947.0 |
| 2918-OTPAR | One year | 63 | 89.61 | 5747.0 |
| 4922-HADRQ | One year | 64 | 85.8 | 5511.0 |
