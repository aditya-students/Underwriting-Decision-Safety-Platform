# Phase 10 SHAP Explainability Report

> **Responsible Explainability Disclaimer:** SHAP values quantify feature contributions to this statistical model's output. They do NOT prove causality and are NOT a legally sufficient adverse-action notice.

## Summary
- **Primary Model Explained:** `logistic_regression` (`LinearExplainer`)
- **Cross-Model SHAP Comparison:** `logistic_regression, random_forest, xgboost`
- **Evaluation Split:** `X_val` (`n=150`, `X_test` untouched)

## Top 15 Global Features (`logistic_regression`)
| Rank | Feature | Mean \|SHAP\| | Mean Signed SHAP |
|---:|---|---:|---:|
| 1 | `duration_months` | 0.4000 | -0.0276 |
| 2 | `has_checking_account` | 0.3982 | -0.0548 |
| 3 | `log_credit_amount` | 0.2857 | +0.0796 |
| 4 | `credit_history_A34` | 0.2677 | -0.0653 |
| 5 | `installment_rate_pct` | 0.2127 | +0.0522 |
| 6 | `savings_account_A61` | 0.1886 | +0.0449 |
| 7 | `purpose_A43` | 0.1752 | +0.0041 |
| 8 | `purpose_A41` | 0.1654 | +0.0211 |
| 9 | `checking_account_status_A11` | 0.1572 | +0.0059 |
| 10 | `purpose_A40` | 0.1558 | -0.0164 |
| 11 | `other_installment_plans_A143` | 0.1494 | -0.0202 |
| 12 | `credit_per_month` | 0.1446 | -0.0460 |
| 13 | `checking_account_status_A14` | 0.1439 | -0.0198 |
| 14 | `telephone_A192` | 0.1385 | +0.0029 |
| 15 | `age_years` | 0.1373 | -0.0045 |

## Illustrative Local Explanation (Validation Row #25, P(good)=0.5448)
| Feature | Transformed Value | SHAP Contribution |
|---|---:|---:|
| `has_checking_account` | 0.802 | -0.3614 |
| `has_savings_account` | -2.145 | +0.3381 |
| `checking_account_status_A11` | 1.000 | -0.3338 |
| `savings_account_A61` | 0.000 | +0.2695 |
| `log_credit_amount` | -0.809 | -0.2202 |
| `duration_months` | -0.493 | +0.2118 |
| `credit_history_A34` | 0.000 | -0.2099 |
| `installment_rate_pct` | 0.910 | -0.1942 |
| `age_years` | -1.015 | -0.1669 |
| `personal_status_sex_A93` | 0.000 | -0.1628 |
