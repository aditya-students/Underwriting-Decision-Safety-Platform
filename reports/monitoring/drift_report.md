# Offline Batch Drift & Monitoring Report

> **Monitoring Scope:** Offline batch monitoring compares a static reference dataset against discrete incoming batches. It is NOT real-time streaming telemetry and never auto-retrains or replaces models.

## Summary (`held_out_test_batch`)
- **Reference Rows:** `700` | **Current Batch Rows:** `150`
- **Evidently Dataset Drift Detected:** `False` (`2` columns, share `9.5%`)
- **Prediction Drift (KS Test on P(good)):** `stat=0.0767`, `p=0.440800`, `detected=False`
- **Batch Human Review Rate:** `28.0%`
- **Data Quality Missing / Duplicates:** `0` missing / `0` duplicates

## Labeled Performance Monitoring
- **ROC-AUC:** `0.8138` | **Brier:** `0.1575` | **ECE:** `0.07164` | **Auto Accuracy:** `0.8333`

## Per-Column Drift Diagnostics (Evidently)
| Column | Method | Score / p-value | Threshold | Drift Detected |
|---|---|---:|---:|---|
| `duration_months` | `K-S p_value` | 0.8829 | 0.05 | No |
| `credit_amount` | `K-S p_value` | 0.8624 | 0.05 | No |
| `age_years` | `K-S p_value` | 0.9135 | 0.05 | No |
| `predicted_prob_good` | `K-S p_value` | 0.4408 | 0.05 | No |
| `checking_account_status` | `chi-square p_value` | 0.4659 | 0.05 | No |
| `credit_history` | `chi-square p_value` | 0.1207 | 0.05 | No |
| `purpose` | `chi-square p_value` | 0.2930 | 0.05 | No |
| `savings_account` | `chi-square p_value` | 0.0026 | 0.05 | YES |
| `employment_duration` | `chi-square p_value` | 0.1498 | 0.05 | No |
| `installment_rate_pct` | `chi-square p_value` | 0.4405 | 0.05 | No |
| `personal_status_sex` | `chi-square p_value` | 0.9328 | 0.05 | No |
| `other_debtors_guarantors` | `chi-square p_value` | 0.2267 | 0.05 | No |
| `present_residence_since` | `chi-square p_value` | 0.3208 | 0.05 | No |
| `property` | `chi-square p_value` | 0.0348 | 0.05 | YES |
| `other_installment_plans` | `chi-square p_value` | 0.8460 | 0.05 | No |
| `housing` | `chi-square p_value` | 0.8391 | 0.05 | No |
| `existing_credits_count` | `chi-square p_value` | 0.4101 | 0.05 | No |
| `job` | `chi-square p_value` | 0.5366 | 0.05 | No |
| `dependents_count` | `Z-test p_value` | 0.3679 | 0.05 | No |
| `telephone` | `Z-test p_value` | 0.5460 | 0.05 | No |
| `foreign_worker` | `Z-test p_value` | 0.9535 | 0.05 | No |
