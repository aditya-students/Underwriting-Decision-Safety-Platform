# Final Locked Held-Out Test Evaluation

> **Zero-Leakage Guarantee:** This evaluation ran **once** on the held-out test set (`n=150`) after freezing the model (`logistic_regression`), calibration (`uncalibrated`), and thresholds (`reject <= 0.45`, `approve >= 0.80`).

## Overall Test Set Discrimination & Calibration (`threshold = 0.50`)
- **ROC-AUC:** `0.8138`
- **PR-AUC:** `0.9137`
- **Accuracy:** `0.7467` | **Precision:** `0.7965` | **Recall:** `0.8571` | **F1:** `0.8257`
- **Brier Score:** `0.1575` | **Log Loss:** `0.4722`
- **ECE (10 uniform bins):** `0.0716` | **MCE:** `0.3393`

## Locked Abstention & Hypothetical Cost Results on Held-Out Test Set
- **Recommended Policy (`recommended_cost_optimal`):** Coverage `72.0%`, Human Review Rate `28.0%`, Auto Accuracy `0.8333`, False Approval Rate `0.0556`, Expected Cost `0.4560`

| Policy | Review Band | Coverage | Human Review Rate | Auto Accuracy | False Approval Rate | Expected Cost / App |
|---|---|---:|---:|---:|---:|---:|
| `recommended_cost_optimal` | [0.45, 0.80] | 72.0% | 28.0% | 0.8333 | 0.0556 | 0.4560 |
| `no_abstention_baseline` | [0.50, 0.50] | 100.0% | 0.0% | 0.7467 | 0.1533 | 0.9167 |
| `conservative` | [0.25, 0.88] | 39.3% | 60.7% | 0.9322 | 0.0339 | 0.4030 |
| `balanced` | [0.35, 0.80] | 64.7% | 35.3% | 0.866 | 0.0619 | 0.4557 |
| `quality_first` | [0.30, 0.85] | 50.0% | 50.0% | 0.8933 | 0.0533 | 0.4350 |
| `high_coverage` | [0.45, 0.70] | 81.3% | 18.7% | 0.8197 | 0.082 | 0.5473 |
