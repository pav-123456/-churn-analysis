# Retention Playbook

*Back-test on 7,043 customers using out-of-fold model scores and real outcomes. All money figures use the assumptions below; change them in the dashboard.*

## 1. Assumptions

- Offer cost **$25** per contacted customer; **30%** of would-be churners are kept; kept customers stay **12 more months**; profit margin **50%**.

## 2. The size of the prize

- Churned customers represent **$135,814/month** of revenue (≈ $1,629,773/year).
- Contacting **everyone** nets **$68,391**; contacting nobody nets $0.
- Contacting only the **top 41% riskiest** customers (2,888 people, reaching 1,554 actual churners) nets **$139,157**, which is **$70,766 more** than contacting everyone, because model targeting stops spending on customers who would have stayed anyway.

## 3. Action plan (ranked by evidence)

| # | Target group | Churn rate | Customers | Recommended action |
|---|---|---|---|---|
| 1 | Month-to-month contracts | 44% | 3,875 | Offer a discount or free add-on for moving to a 1- or 2-year contract (peer churn: 7%) |
| 2 | First-year customers (≤12 months) | 48% | 1,933 | Onboarding programme: welcome call at month 1, check-in at month 3, loyalty credit at month 6 |
| 3 | Internet customers without tech support | 34% | 3,894 | Free 3-month tech-support trial (customers with it churn at 27%) |
| 4 | Electronic-check payers | 32% | 2,428 | Small bill credit for switching to automatic payment |
| 5 | Fiber-optic customers | 39% | 3,078 | Review price/performance and outage history for fiber; proactive quality check-ins |

## 4. How to run it

1. Score all active customers monthly with the saved model (`models/churn_model.joblib`).
2. Send the retention offer to the top 41% by risk score; route High-tier customers to a call, Medium-tier to email/SMS.
3. Keep a **control group** (no offer) to measure the real save rate, because the 30% save rate here is an assumption, not a measured fact.
4. Re-train quarterly and track precision, recall and campaign ROI.

## 5. Limitations

- The save rate and margin are assumptions; actual results depend on offer quality.
- A/B testing is needed to prove causal impact before scaling.
