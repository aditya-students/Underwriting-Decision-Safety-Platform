# Dataset Documentation: Statlog (German Credit Data)

> **Intended Use:** Historical credit-risk classification benchmark for educational decision-safety demonstration only. Does NOT represent modern loan approval decisions.

## 1. Provenance & Usage Terms
- **Source:** UCI Machine Learning Repository ([Dataset #144](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data))
- **Donor:** Prof. Dr. Hans Hofmann, Institut für Statistik und Ökonometrie, Universität Hamburg
- **License:** CC BY 4.0
- **Raw SHA-256:** `b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871`
- **Instances:** `1000` | **Features:** `20` (`7` numerical, `13` categorical)

## 2. Target Variable Mapping (`credit_risk`)
- Raw `1` -> `"good"` (`credit_risk_binary = 1`, positive class; `700` instances = `70.0%`)
- Raw `2` -> `"bad"` (`credit_risk_binary = 0`, negative class; `300` instances = `30.0%`)
- Documented original cost asymmetry (`german.doc`): misclassifying actual `bad` (`2`) as `good` (`1`) carries `5x` the cost of misclassifying actual `good` (`1`) as `bad` (`2`).

## 3. Feature Schema (20 Original Attributes)
| # | Feature | Type | Description | Domain / Codes |
|---:|---|---|---|---|
| 1 | `checking_account_status` | Categorical | Status of existing checking account (Attribute 1) | `A11, A12, A13, A14` |
| 2 | `duration_months` | Numerical | Loan duration in months (Attribute 2) | [1, 120] |
| 3 | `credit_history` | Categorical | Credit history (Attribute 3) | `A30, A31, A32, A33, A34` |
| 4 | `purpose` | Categorical | Credit purpose (Attribute 4) | `A40, A41, A42, A43, A44, A45, A46, A47, A48, A49, A410` |
| 5 | `credit_amount` | Numerical | Credit amount in Deutsche Marks (Attribute 5) | [1, 1000000] |
| 6 | `savings_account` | Categorical | Savings account / bonds (Attribute 6) | `A61, A62, A63, A64, A65` |
| 7 | `employment_duration` | Categorical | Present employment since (Attribute 7) | `A71, A72, A73, A74, A75` |
| 8 | `installment_rate_pct` | Numerical | Installment rate in percentage tier of disposable income (Attribute 8) | [1, 4] |
| 9 | `personal_status_sex` | Categorical | Personal status and sex (Attribute 9) | `A91, A92, A93, A94, A95` |
| 10 | `other_debtors_guarantors` | Categorical | Other debtors / guarantors (Attribute 10) | `A101, A102, A103` |
| 11 | `present_residence_since` | Numerical | Present residence duration tier (Attribute 11) | [1, 4] |
| 12 | `property` | Categorical | Property ownership (Attribute 12) | `A121, A122, A123, A124` |
| 13 | `age_years` | Numerical | Applicant age in years (Attribute 13) | [18, 120] |
| 14 | `other_installment_plans` | Categorical | Other installment plans (Attribute 14) | `A141, A142, A143` |
| 15 | `housing` | Categorical | Housing status (Attribute 15) | `A151, A152, A153` |
| 16 | `existing_credits_count` | Numerical | Number of existing credits at this bank (Attribute 16) | [1, 50] |
| 17 | `job` | Categorical | Employment skill / job category (Attribute 17) | `A171, A172, A173, A174` |
| 18 | `dependents_count` | Numerical | Number of people liable to provide maintenance for (Attribute 18) | [1, 20] |
| 19 | `telephone` | Categorical | Registered telephone indicator (Attribute 19) | `A191, A192` |
| 20 | `foreign_worker` | Categorical | Foreign worker indicator (Attribute 20) | `A201, A202` |

## 4. Data Quality Snapshot
- **Validation Passed:** `True`
- **Missing Values:** `0`
- **Exact Duplicates:** `0`

## 5. Known Biases & Limitations
- Historical dataset (1994) denominated in Deutsche Marks (DM), not modern currency.
- Small sample size (1,000 instances), limiting statistical power in rare subgroups.
- Attribute 9 ('personal_status_sex') conflates sex and marital status; code A95 ('female : single') is documented in german.doc but has 0 observations in german.data.
- Attribute 20 ('foreign_worker') is heavily imbalanced (~96.3% A201 'yes').
- No timestamps exist, preventing true temporal out-of-time validation.
- Dataset reflects historical institutional lending patterns rather than unbiased outcomes.
