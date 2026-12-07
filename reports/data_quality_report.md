# Data Quality & Provenance Report

> **Disclaimer:** Historical credit-risk classification benchmark for educational decision-safety demonstration only. Does NOT represent modern loan approval decisions.

## 1. Provenance & Attribution
- **Dataset:** Statlog (German Credit Data)
- **Source:** UCI Machine Learning Repository ([UCI Dataset #144](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data))
- **Donor:** Prof. Dr. Hans Hofmann, Institut für Statistik und Ökonometrie, Universität Hamburg
- **License:** CC BY 4.0
- **Raw File SHA-256:** `b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871`
- **Generated (UTC):** `2026-12-07T12:39:33.550123+00:00`

## 2. Dataset Summary
- **Validation Status:** `PASSED`
- **Shape:** `1000` rows x `21` columns (`20` features + `credit_risk`)
- **Total Missing Values:** `0`
- **Exact Duplicate Rows:** `0`
- **Duplicate Feature-Only Rows:** `0`

## 3. Target Distribution (`credit_risk`)
- Mapping: `1 -> good` (positive class `1`), `2 -> bad` (negative class `0`)
- Counts: `{'good': 700, 'bad': 300}`
- Proportions: `{'good': 0.7, 'bad': 0.3}`

## 4. Numerical Features & Outlier Summary
| Feature | Min | Max | Mean | Median | Std | IQR Outliers | Invalid Values |
|---|---:|---:|---:|---:|---:|---:|---:|
| `duration_months` | 4.0 | 72.0 | 20.903 | 18.0 | 12.0588 | 70 | 0 |
| `credit_amount` | 250.0 | 18424.0 | 3271.258 | 2319.5 | 2822.7369 | 72 | 0 |
| `installment_rate_pct` | 1.0 | 4.0 | 2.973 | 3.0 | 1.1187 | 0 | 0 |
| `present_residence_since` | 1.0 | 4.0 | 2.845 | 3.0 | 1.1037 | 0 | 0 |
| `age_years` | 19.0 | 75.0 | 35.546 | 33.0 | 11.3755 | 23 | 0 |
| `existing_credits_count` | 1.0 | 4.0 | 1.407 | 1.0 | 0.5777 | 6 | 0 |
| `dependents_count` | 1.0 | 2.0 | 1.155 | 1.0 | 0.3621 | 0 | 0 |

## 5. Validation Findings
- **[INFO]** (duration_months): Numerical column 'duration_months' has 70 Tukey IQR outlier(s).
- **[INFO]** (credit_amount): Numerical column 'credit_amount' has 72 Tukey IQR outlier(s).
- **[INFO]** (age_years): Numerical column 'age_years' has 23 Tukey IQR outlier(s).
- **[INFO]** (existing_credits_count): Numerical column 'existing_credits_count' has 6 Tukey IQR outlier(s).
- **[INFO]** (purpose): Documented code(s) for 'purpose' not observed in data: ['A47']
- **[INFO]** (personal_status_sex): Documented code(s) for 'personal_status_sex' not observed in data: ['A95']

## 6. Known Biases & Limitations
- Historical dataset (1994) denominated in Deutsche Marks (DM), not modern currency.
- Small sample size (1,000 instances), limiting statistical power in rare subgroups.
- Attribute 9 ('personal_status_sex') conflates sex and marital status; code A95 ('female : single') is documented in german.doc but has 0 observations in german.data.
- Attribute 20 ('foreign_worker') is heavily imbalanced (~96.3% A201 'yes').
- No timestamps exist, preventing true temporal out-of-time validation.
- Dataset reflects historical institutional lending patterns rather than unbiased outcomes.
