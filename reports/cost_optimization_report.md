# Phase 9 Cost-Sensitive Policy Optimization Report

> **Hypothetical Cost Disclaimer:** All decision costs are hypothetical demonstration assumptions inspired by the German Credit 5:1 cost asymmetry, NOT real financial loss or operational estimates. Threshold optimization was performed strictly on `X_val` (`n=150`), keeping `X_test` untouched.

## Hypothetical Cost Assumptions
- **False Positive (Bad Approved):** `5.0`
- **False Negative (Good Rejected):** `1.0`
- **Human Review:** `0.5`
- **Automated Decision:** `0.05`
- **Max Review Capacity:** `40%`

## Recommended Validation Policy
- **Thresholds:** `reject <= 0.45`, `approve >= 0.80`
- **Expected Decision Cost / Application:** `0.5167`
- **Review Volume:** `60 / 150` (`40.0%`)
- **Automated Coverage:** `60.0%`
- **Auto-Decision Accuracy:** `0.8333`

## Named Policy Cost Comparison (Validation Split)
| Policy | Review Band | Expected Cost / App | Review Volume (Rate) | Coverage | Auto Accuracy | Within Capacity |
|---|---|---:|---:|---:|---:|---|
| `no_abstention_baseline` | [0.50, 0.50] | 0.9433 | 0 (0.0%) | 100.0% | 0.7733 | Yes |
| `conservative` | [0.25, 0.88] | 0.5020 | 104 (69.3%) | 30.7% | 0.8913 | No |
| `balanced` | [0.35, 0.80] | 0.5313 | 76 (50.7%) | 49.3% | 0.8649 | No |
| `quality_first` | [0.30, 0.85] | 0.5157 | 93 (62.0%) | 38.0% | 0.8596 | No |
| `high_coverage` | [0.45, 0.70] | 0.6720 | 34 (22.7%) | 77.3% | 0.8103 | Yes |

## Review-Capacity Sensitivity Analysis
| Max Capacity | Optimal Band `(reject, approve)` | Expected Cost / App | Review Rate | Coverage | Auto Accuracy |
|---:|---|---:|---:|---:|---:|
| 15% | [0.45, 0.60] | 0.7240 | 12.0% | 88.0% | 0.8106 |
| 25% | [0.45, 0.70] | 0.6720 | 22.7% | 77.3% | 0.8103 |
| 40% | [0.45, 0.80] | 0.5167 | 40.0% | 60.0% | 0.8333 |
| 60% | [0.45, 0.85] | 0.4920 | 49.3% | 50.7% | 0.8289 |
| 100% | [0.45, 0.85] | 0.4920 | 49.3% | 50.7% | 0.8289 |
