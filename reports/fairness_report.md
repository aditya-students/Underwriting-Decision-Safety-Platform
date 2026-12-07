# Phase 10 Fairness & Subgroup Diagnostics Report

> **Responsible ML Disclaimer:** Subgroup diagnostics are exploratory statistical checks on a small historical benchmark (1994 German Credit). They do NOT certify fairness or establish legal/regulatory compliance.

## Overview
- **Evaluation Split:** `X_val` (`n=150`, `X_test` untouched)
- **Abstention Policy Evaluated:** `recommended_cost_optimal` (`reject <= 0.45`, `approve >= 0.80`)
- **Minimum Subgroup Size Threshold:** `30`

## Fairlearn Disparity Summary (Threshold = 0.50)
| Protected Attribute | Demographic Parity Diff | Demographic Parity Ratio | Equalized Odds Diff | Small-Sample Groups (`n < 30`) |
|---|---:|---:|---:|---|
| `personal_status_sex` | 0.5000 | 0.5000 | 0.6667 | ['A91', 'A94'] |
| `age_group` | 0.1949 | 0.7792 | 0.1364 | ['50+'] |
| `foreign_worker` | 0.2042 | 0.7958 | 0.4545 | ['A202'] |

## Subgroup Calibration, Error & Abstention Metrics
| Attribute | Subgroup | Sample Size | Selection Rate | FPR | FNR | Brier | Human Review Rate | Auto Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `personal_status_sex` | `A91` (male : divorced/separated) | 4 (LOW N) | 0.500 | 0.333 | 0.000 | 0.207 | 25.0% | 1.0 |
| `personal_status_sex` | `A92` (female : divorced/separated/married) | 53  | 0.792 | 0.529 | 0.083 | 0.166 | 41.5% | 0.8387 |
| `personal_status_sex` | `A93` (male : single) | 78  | 0.795 | 0.500 | 0.103 | 0.151 | 35.9% | 0.82 |
| `personal_status_sex` | `A94` (male : married/widowed) | 15 (LOW N) | 1.000 | 1.000 | 0.000 | 0.226 | 60.0% | 0.8333 |
| `age_group` | `25-34` (25-34) | 45  | 0.844 | 0.556 | 0.083 | 0.158 | 44.4% | 0.8 |
| `age_group` | `35-49` (35-49) | 51  | 0.882 | 0.636 | 0.050 | 0.120 | 35.3% | 0.9394 |
| `age_group` | `50+` (50+) | 22 (LOW N) | 0.727 | 0.545 | 0.091 | 0.239 | 27.3% | 0.75 |
| `age_group` | `<25` (<25) | 32  | 0.688 | 0.500 | 0.167 | 0.196 | 50.0% | 0.75 |
| `foreign_worker` | `A201` (yes) | 142  | 0.796 | 0.545 | 0.092 | 0.172 | 41.5% | 0.8193 |
| `foreign_worker` | `A202` (no) | 8 (LOW N) | 1.000 | 1.000 | 0.000 | 0.051 | 12.5% | 1.0 |

## Dataset & Metric Limitations
- Historical 1994 German Credit data reflects institutional biases of that era.
- personal_status_sex conflates gender and marital status (and A95 female:single has 0 rows).
- Validation split has n=150 rows, so rare subgroups (n < 30) have high variance.
- Satisfying any single mathematical fairness criterion (e.g., demographic parity vs equalized odds) cannot simultaneously satisfy all criteria when base rates differ.
