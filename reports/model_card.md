# Model Card: Underwriting Decision Safety Platform

> **Educational Decision-Support Disclaimer:** Strictly an educational ML engineering demonstration built on a historical benchmark. Not intended for live lending decisions or legal compliance.

## 1. Model Identity & Provenance
- **Model Version:** `0.1.0`
- **Training / Selection Timestamp (UTC):** `2026-12-07T13:03:24.790715+00:00`
- **Random Seed:** `42`
- **Selected Model:** `logistic_regression`
- **Hyperparameters:** `{'C': 0.25, 'class_weight': None, 'penalty': 'l2', 'solver': 'liblinear'}`
- **Calibration Method:** `uncalibrated`
- **Dataset:** Statlog (German Credit Data) ([UCI #144](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), `CC BY 4.0`)

## 2. Features
- **Raw Attributes:** `20` (checking_account_status, duration_months, credit_history, purpose, credit_amount, savings_account, employment_duration, installment_rate_pct, personal_status_sex, other_debtors_guarantors, present_residence_since, property, age_years, other_installment_plans, housing, existing_credits_count, job, dependents_count, telephone, foreign_worker)
- **Engineered Features:** `5` (credit_per_month, log_credit_amount, credit_to_age_ratio, has_checking_account, has_savings_account)
- **Total Transformed Features:** `66`

## 3. Decision Thresholds (Recommended Policy)
- **Reject Threshold:** `<= 0.45` (`REJECT_RECOMMENDATION`)
- **Approve Threshold:** `>= 0.8` (`APPROVE_RECOMMENDATION`)
- **Human Review Band:** strictly between reject and approve thresholds (`HUMAN_REVIEW`)

## 4. Key Evaluation Metrics
- **Validation (`n=150`):** ROC-AUC `0.7719`, PR-AUC `0.866`, Brier `0.1654`
- **Held-Out Test (`n=150`):** ROC-AUC `0.8138`, PR-AUC `0.9137`, Brier `0.1575`, ECE `0.07164`
- **Held-Out Test Locked Policy:** Coverage `0.72`, Human Review Rate `0.28`, Auto Accuracy `0.8333`, False Approval Rate `0.0556`

## 5. Top Global SHAP Drivers
- `duration_months` (Mean |SHAP| = `0.4000`)
- `has_checking_account` (Mean |SHAP| = `0.3982`)
- `log_credit_amount` (Mean |SHAP| = `0.2857`)
- `credit_history_A34` (Mean |SHAP| = `0.2677`)
- `installment_rate_pct` (Mean |SHAP| = `0.2127`)

## 6. Known Limitations & Ethical Considerations
- Historical dataset (1994) denominated in Deutsche Marks (DM), not modern currency.
- Small sample size (1,000 instances), limiting statistical power in rare subgroups.
- Attribute 9 ('personal_status_sex') conflates sex and marital status; code A95 ('female : single') is documented in german.doc but has 0 observations in german.data.
- Attribute 20 ('foreign_worker') is heavily imbalanced (~96.3% A201 'yes').
- No timestamps exist, preventing true temporal out-of-time validation.
- Dataset reflects historical institutional lending patterns rather than unbiased outcomes.
- Binning sensitivity: ECE changes depending on bin count (e.g., 5 vs 10 vs 20) and uniform vs quantile bin edges.
- Small-sample variance: With n=150 validation rows, extreme bins contain few observations, making bin frequencies noisy.
- Calibration-sharpness blind spot: A constant predictor predicting base rate 0.70 achieves near-zero ECE while having zero discrimination (ROC-AUC=0.50); Brier Score and Log Loss must be evaluated alongside ECE.
- Historical 1994 German Credit data reflects institutional biases of that era.
- personal_status_sex conflates gender and marital status (and A95 female:single has 0 rows).
- Validation split has n=150 rows, so rare subgroups (n < 30) have high variance.
- Satisfying any single mathematical fairness criterion (e.g., demographic parity vs equalized odds) cannot simultaneously satisfy all criteria when base rates differ.
- Educational demonstration only: does NOT make real lending decisions or grant legal compliance.
- Decision costs are hypothetical demonstration assumptions, not financial loss estimates.
- SHAP attributions do not prove causality or constitute legally sufficient adverse-action notices.
