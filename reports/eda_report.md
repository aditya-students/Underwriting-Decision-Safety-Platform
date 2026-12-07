# Exploratory Data Analysis (EDA) Report

> **Scope Note:** Analysis computed directly from the UCI Statlog German Credit benchmark (`1000` rows × `22` columns). Patterns reflect historical credit-risk benchmark records, not modern automated lending outcomes.

## 1. Dataset Overview & Class Imbalance
- **Generated (UTC):** `2026-12-07T12:42:58.047209+00:00`
- **Dimensions:** `1000` rows × `22` columns
- **Missing Values:** `0` total across all columns
- **Exact Duplicate Rows:** `0`
- **Target Distribution (`credit_risk`):** `{'good': 700, 'bad': 300}` (`{'good': 0.7, 'bad': 0.3}`)
- **Class Imbalance Ratio (good : bad):** `2.3333:1` (70/30 imbalance; moderate enough that stratified splits and calibration/threshold metrics matter more than aggressive synthetic oversampling)

## 2. Numerical Feature Distributions & Outlier Analysis
| Feature | Mean | Median | Std | Range | Skewness | Tukey IQR Outliers |
|---|---:|---:|---:|---:|---:|---:|
| `duration_months` | 20.90 | 18.0 | 12.06 | 4–72 | 1.09 | 70 (7.0%) |
| `credit_amount` | 3271.26 | 2319.5 | 2822.74 | 250–18424 | 1.95 | 72 (7.2%) |
| `installment_rate_pct` | 2.97 | 3.0 | 1.12 | 1–4 | -0.53 | 0 (0.0%) |
| `present_residence_since` | 2.85 | 3.0 | 1.10 | 1–4 | -0.27 | 0 (0.0%) |
| `age_years` | 35.55 | 33.0 | 11.38 | 19–75 | 1.02 | 23 (2.3%) |
| `existing_credits_count` | 1.41 | 1.0 | 0.58 | 1–4 | 1.27 | 6 (0.6%) |
| `dependents_count` | 1.16 | 1.0 | 0.36 | 1–2 | 1.91 | 0 (0.0%) |

- `credit_amount` and `duration_months` exhibit strong positive skewness, producing upper-tail Tukey IQR outliers that represent larger or longer-term historical credit records rather than data corruption.

## 3. Numerical Feature-Target Relationships
| Feature | Good Mean (Median) | Bad Mean (Median) | Mann-Whitney U p-value |
|---|---:|---:|---:|
| `duration_months` | 19.21 (18.0) | 24.86 (24.0) | 0.000000 |
| `credit_amount` | 2985.46 (2244.0) | 3938.13 (2574.5) | 0.005918 |
| `installment_rate_pct` | 2.92 (3.0) | 3.10 (4.0) | 0.019860 |
| `present_residence_since` | 2.84 (3.0) | 2.85 (3.0) | 0.935782 |
| `age_years` | 36.22 (34.0) | 33.96 (31.0) | 0.000391 |
| `existing_credits_count` | 1.42 (1.0) | 1.37 (1.0) | 0.134819 |
| `dependents_count` | 1.16 (1.0) | 1.15 (1.0) | 0.924236 |

## 4. Categorical Feature Associations with Credit Risk
| Feature | Unique Values | Cramér's V | Chi-Square p-value |
|---|---:|---:|---:|
| `checking_account_status` | 4 | 0.3476 | 0.000000 |
| `credit_history` | 5 | 0.2403 | 0.000000 |
| `savings_account` | 5 | 0.1792 | 0.000000 |
| `purpose` | 10 | 0.1561 | 0.000116 |
| `property` | 4 | 0.1440 | 0.000029 |
| `housing` | 3 | 0.1273 | 0.000112 |
| `employment_duration` | 5 | 0.1199 | 0.001045 |
| `other_installment_plans` | 3 | 0.1042 | 0.001629 |
| `personal_status_sex` | 4 | 0.0813 | 0.022238 |
| `foreign_worker` | 2 | 0.0695 | 0.015831 |
| `other_debtors_guarantors` | 3 | 0.0682 | 0.036056 |
| `telephone` | 2 | 0.0131 | 0.278876 |
| `job` | 4 | 0.0000 | 0.596582 |

- `checking_account_status` shows the strongest categorical association with credit risk (Cramér's V = `0.3476`, chi-square p = `0.000000`).

## 5. Generated Figures (`reports/figures/eda/`)
- `target_distribution.png` / `.html` — Class distribution & imbalance
- `missing_and_duplicates.png` — Missing value & duplicate diagnostics
- `numerical_distributions.png` / `.html` — Histograms & KDEs for all 7 numerical attributes
- `numerical_outliers_boxplot.png` / `.html` — Boxplots for Tukey IQR outlier inspection
- `categorical_distributions.png` — Category frequency breakdown across all 13 qualitative attributes
- `correlation_heatmap.png` / `.html` — Pearson correlations across numerical attributes & binary target
- `feature_relationships.png` / `.html` — Bivariate scatter analysis (`duration_months` & `age_years` vs `credit_amount`)
- `feature_target_numerical.png` — Numerical feature boxplots split by `good` vs `bad`
- `feature_target_categorical.png` / `.html` — Bad-risk rate breakdowns and Cramér's V ranking
