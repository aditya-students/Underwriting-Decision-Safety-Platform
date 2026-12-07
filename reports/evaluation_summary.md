# End-to-End Evaluation Summary

## 1. Selected Model & Hyperparameters
- **Model:** `logistic_regression`
- **Calibration Method:** `uncalibrated`
- **Best Hyperparameters:** `{'C': 0.25, 'class_weight': None, 'penalty': 'l2', 'solver': 'liblinear'}`
- **Random Seed:** `42`

## 2. Validation vs. Held-Out Test Performance (`threshold = 0.50`)
| Metric | Validation (`n=150`) | Held-Out Test (`n=150`) |
|---|---:|---:|
| ROC-AUC | 0.7719 | 0.8138 |
| PR-AUC | 0.866 | 0.9137 |
| Accuracy | 0.7733 | 0.7467 |
| F1-Score | 0.8496 | 0.8257 |
| Brier Score | 0.1654 | 0.1575 |
| Log Loss | 0.5101 | 0.4722 |
| ECE (10 uniform bins) | - | 0.07164 |

## 3. Recommended Abstention & Cost Policy (`reject <= 0.45`, `approve >= 0.8`)
| Metric | Validation | Held-Out Test |
|---|---:|---:|
| Automated Coverage | 0.6 | 0.72 |
| Human Review Rate | 0.4 | 0.28 |
| Auto-Decision Accuracy | 0.8333 | 0.8333 |
| False Approval Rate | 0.0778 | 0.0556 |
| Expected Cost / App (Hypothetical) | 0.5167 | 0.456 |

- **Abstention Policies Evaluated on Validation:** `5`
