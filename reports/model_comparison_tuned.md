# Phase 6 Hyperparameter Tuning & Validation Report

> **Selection Discipline:** Hyperparameters were searched using `RandomizedSearchCV` (`n_iter=20`, `5`-fold stratified CV on `X_train`) and ranked strictly on `X_val` (`n=150`). The held-out test set remains untouched.

## Selected Validation Model
- **Model:** `logistic_regression`
- **Validation ROC-AUC:** `0.7719`
- **Validation PR-AUC:** `0.8660`
- **Validation Brier Score:** `0.1654`
- **Best Parameters:** `{'C': 0.25, 'class_weight': None, 'penalty': 'l2', 'solver': 'liblinear'}`

## Tuned Model Comparison (Validation Split)
| Model | CV Best ROC-AUC | Val ROC-AUC | Val PR-AUC | Val F1 | Val Brier Score | Val Log Loss | Search Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.7802 | 0.7719 | 0.8660 | 0.8496 | 0.1654 | 0.5101 | 4.60s |
| `random_forest` | 0.7961 | 0.7505 | 0.8818 | 0.8417 | 0.1774 | 0.5262 | 98.03s |
| `xgboost` | 0.7902 | 0.7501 | 0.8751 | 0.7982 | 0.1791 | 0.5301 | 16.95s |
| `gradient_boosting` | 0.7865 | 0.7422 | 0.8566 | 0.8089 | 0.1804 | 0.5409 | 75.74s |
| `hist_gradient_boosting` | 0.7748 | 0.7242 | 0.8655 | 0.8034 | 0.1853 | 0.5442 | 30.12s |
| `majority_baseline` | 0.5000 | 0.5000 | 0.7000 | 0.8235 | 0.3000 | 10.3619 | 0.03s |
