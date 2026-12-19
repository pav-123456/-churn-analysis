-- Table: customers (loaded from data/processed/clean_churn.csv). churn = 1 if the customer left.

-- name: churn_by_contract
SELECT Contract,
       COUNT(*)                                   AS customers,
       ROUND(100.0 * AVG(churn), 1)               AS churn_pct,
       ROUND(AVG(MonthlyCharges), 2)              AS avg_monthly_charge
FROM customers
GROUP BY Contract
ORDER BY churn_pct DESC;

-- name: revenue_at_risk_by_contract
SELECT Contract,
       ROUND(SUM(MonthlyCharges), 0)                                        AS monthly_revenue,
       ROUND(SUM(CASE WHEN churn = 1 THEN MonthlyCharges ELSE 0 END), 0)     AS monthly_revenue_lost,
       ROUND(100.0 * SUM(CASE WHEN churn = 1 THEN MonthlyCharges ELSE 0 END) / SUM(MonthlyCharges), 1) AS pct_lost
FROM customers
GROUP BY Contract
ORDER BY monthly_revenue_lost DESC;

-- name: payment_method_ranking
WITH r AS (
    SELECT PaymentMethod, COUNT(*) AS customers, 100.0 * AVG(churn) AS churn_pct
    FROM customers
    GROUP BY PaymentMethod
)
SELECT PaymentMethod, customers, ROUND(churn_pct, 1) AS churn_pct,
       RANK() OVER (ORDER BY churn_pct DESC) AS risk_rank
FROM r;

-- name: tenure_cohorts
SELECT tenure_group,
       COUNT(*)                       AS customers,
       SUM(churn)                     AS churned,
       ROUND(100.0 * AVG(churn), 1)   AS churn_pct,
       ROUND(100.0 * SUM(SUM(churn)) OVER (ORDER BY tenure_group) / SUM(SUM(churn)) OVER (), 1) AS cumulative_pct_of_all_churn
FROM customers
GROUP BY tenure_group
ORDER BY tenure_group;

-- name: high_risk_segment
SELECT Contract, InternetService, PaymentMethod,
       COUNT(*)                       AS customers,
       ROUND(100.0 * AVG(churn), 1)   AS churn_pct
FROM customers
GROUP BY Contract, InternetService, PaymentMethod
HAVING COUNT(*) >= 50
ORDER BY churn_pct DESC
LIMIT 5;

-- name: service_bundle_effect
SELECT CASE WHEN num_services <= 2 THEN '1-2 services'
            WHEN num_services <= 5 THEN '3-5 services'
            ELSE '6+ services' END   AS bundle,
       COUNT(*)                      AS customers,
       ROUND(100.0 * AVG(churn), 1)  AS churn_pct,
       ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge
FROM customers
GROUP BY bundle
ORDER BY churn_pct DESC;

-- name: biggest_lost_customers
SELECT customerID, Contract, tenure, MonthlyCharges, ROUND(TotalCharges, 0) AS lifetime_revenue
FROM customers
WHERE churn = 1
ORDER BY TotalCharges DESC
LIMIT 5;
