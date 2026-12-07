# Phase 8 Uncertainty & Abstention Policy Report

> **Decision-Safety Disclaimer:** Policies were evaluated strictly on `X_val` (`n=150`) using calibrated probabilities; the held-out `test` set remains untouched. Confidence-based abstention reduces automated error rates by deferring ambiguous cases, **not** by guaranteeing correctness on automated decisions.

## Policy Comparison (Validation Split)
| Policy | Review Band `(reject, approve)` | Coverage | Human Review Rate | Auto Accuracy | Auto Precision | Auto Recall | Error Rate | False Approval Rate | False Rejection Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_abstention_baseline` | [0.50, 0.50] | 100.0% | 0.0% | 0.7733 | 0.7934 | 0.9143 | 0.2267 | 0.1667 | 0.06 |
| `conservative` | [0.25, 0.88] | 30.7% | 69.3% | 0.8913 | 0.9048 | 0.9744 | 0.1087 | 0.087 | 0.0217 |
| `balanced` | [0.35, 0.80] | 49.3% | 50.7% | 0.8649 | 0.8889 | 0.9492 | 0.1351 | 0.0946 | 0.0405 |
| `quality_first` | [0.30, 0.85] | 38.0% | 62.0% | 0.8596 | 0.898 | 0.9362 | 0.1404 | 0.0877 | 0.0526 |
| `high_coverage` | [0.45, 0.70] | 77.3% | 22.7% | 0.8103 | 0.8427 | 0.9036 | 0.1897 | 0.1207 | 0.069 |
