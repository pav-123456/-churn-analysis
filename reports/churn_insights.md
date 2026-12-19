# Churn Insights

*Computed from `data/processed/clean_churn.csv` (7,043 customers). Re-run `python run_pipeline.py` after swapping in real data and every number updates.*

## 1. The problem

- Overall churn rate: **26.9%** (1,898 of 7,043 customers).
- Revenue leaving: churned customers paid **$135,814 per month**, i.e. **31.4%** of monthly recurring revenue (≈ **$1,629,773 per year**).

## 2. Key findings

1. **Contract type is the biggest lever.** Month-to-month customers churn at **44%** vs **10%** on one-year and **3%** on two-year contracts (**13x** difference). Survival analysis: half of month-to-month customers have left by month 25.
2. **Churn happens early.** Customers in their first year churn at **48%** vs **3%** after four years. **48%** of all churners leave within 12 months.
3. **Fiber-optic customers are riskier**: 39% churn vs 22% for DSL, even though they pay more. Price and service quality are worth investigating.
4. **Support and security services protect against churn.** Among internet customers, churn is 34% without tech support vs 27% with it; 33% without online security vs 27% with it.
5. **Payment method matters.** Electronic-check customers churn at **32%**; customers on automatic payment churn at 24% vs 29% for manual payment.
6. **A high-risk combination:** month-to-month + fiber + electronic check customers churn at **71%** (554 customers).

## 3. Statistical evidence

Chi-square tests (categorical) and Mann-Whitney U tests (numeric) were run against churn. Effect size shows *how strong* the link is; p-values only show it is unlikely to be chance (with thousands of rows almost everything is significant, so rank by effect size).

Top 5 categorical drivers by Cramér's V: **Contract** (0.42), **tenure_group** (0.37), **InternetService** (0.26), **TechSupport** (0.20), **OnlineSecurity** (0.20).

Full table: `reports/statistical_tests.csv`.

## 4. Limitations

- Associations, not proof of cause; the data is a single snapshot with no billing complaints, network quality or competitor-offer data.
- Survival curves treat customers who are still active as censored (not yet churned).
