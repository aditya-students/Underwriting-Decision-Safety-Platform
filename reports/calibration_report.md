# Phase 7 Probability Calibration & Reliability Report

> **Leakage Prevention Note:** Calibration mappings (`sigmoid`, `isotonic`) were fitted strictly on `X_train` (`n=700`) via `5`-fold stratified `CalibratedClassifierCV`. All metrics below were computed on `X_val` (`n=150`), keeping `X_test` untouched.

## Summary
- **Base Model:** `logistic_regression`
- **Selected Calibration Method:** `uncalibrated` (lowest validation Brier Score)
- **ECE Configuration:** `10` uniform bins

## Calibration Comparison (Validation Split)
| Method | Brier Score | Log Loss | ECE | MCE | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `uncalibrated` | 0.1654 | 0.5101 | 0.0728 | 0.2449 | 0.7719 |
| `sigmoid` | 0.1658 | 0.5072 | 0.0516 | 0.2403 | 0.7757 |
| `isotonic` | 0.1662 | 0.7313 | 0.0560 | 0.1610 | 0.7768 |

## ECE Binning Sensitivity (`uncalibrated` on Validation Split)
| Requested Bins | Strategy | Non-Empty Bins | ECE | MCE |
|---:|---|---:|---:|---:|
| 5 | `uniform` | 5 | 0.0337 | 0.1635 |
| 5 | `quantile` | 5 | 0.0433 | 0.0821 |
| 10 | `uniform` | 9 | 0.0728 | 0.2449 |
| 10 | `quantile` | 10 | 0.0783 | 0.2173 |
| 15 | `uniform` | 13 | 0.0750 | 0.1984 |
| 15 | `quantile` | 15 | 0.0845 | 0.1740 |
| 20 | `uniform` | 17 | 0.0959 | 0.3253 |
| 20 | `quantile` | 20 | 0.1379 | 0.3124 |

## Limitations of Expected Calibration Error (ECE)
- Binning sensitivity: ECE changes depending on bin count (e.g., 5 vs 10 vs 20) and uniform vs quantile bin edges.
- Small-sample variance: With n=150 validation rows, extreme bins contain few observations, making bin frequencies noisy.
- Calibration-sharpness blind spot: A constant predictor predicting base rate 0.70 achieves near-zero ECE while having zero discrimination (ROC-AUC=0.50); Brier Score and Log Loss must be evaluated alongside ECE.
