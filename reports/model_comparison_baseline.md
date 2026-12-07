# Phase 5 Baseline Model Comparison (Validation Split Only)

> **Leakage & Selection Note:** Models were evaluated via 5-fold stratified cross-validation on `X_train` (`n=700`) and compared on `X_val` (`n=150`). The held-out test set remains untouched.

## Summary
- **Random Seed:** `42`
- **Top Validation Model (by ROC-AUC):** `logistic_regression`
- **Imbalance Policy:** Preserved empirical `70/30` class priors (`class_weight=None`) rather than synthetic oversampling to avoid distorting probability calibration; simpler linear models are evaluated on equal footing against tree ensembles.

## Validation Comparison Table
| Model | CV ROC-AUC (Mean ± Std) | Val ROC-AUC | Val PR-AUC | Val F1 | Val Brier Score | Val Log Loss | Fit Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.7764 ± 0.0226 | 0.7623 | 0.8609 | 0.8341 | 0.1685 | 0.5214 | 0.060s |
| `random_forest` | 0.7863 ± 0.0239 | 0.7468 | 0.8777 | 0.8340 | 0.1768 | 0.5240 | 0.551s |
| `gradient_boosting` | 0.7738 ± 0.0106 | 0.7183 | 0.8537 | 0.7909 | 0.1963 | 0.5856 | 0.861s |
| `hist_gradient_boosting` | 0.7603 ± 0.0135 | 0.6739 | 0.8239 | 0.7857 | 0.2502 | 0.9157 | 0.606s |
| `xgboost` | 0.7520 ± 0.0114 | 0.6383 | 0.7995 | 0.7748 | 0.2608 | 0.9357 | 0.167s |
| `majority_baseline` | 0.5000 ± 0.0000 | 0.5000 | 0.7000 | 0.8235 | 0.3000 | 10.3619 | 0.028s |
