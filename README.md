# Underwriting Decision Safety Platform

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow&logoColor=white)
![Evidently](https://img.shields.io/badge/Evidently-Offline%20Batch%20Drift-ED4C40)
![Tests](https://img.shields.io/badge/Pytest-116%20Passed-2EA44F?logo=pytest&logoColor=white)
![Coverage](https://img.shields.io/badge/Branch%20Coverage-95.67%25-2EA44F)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

> **Educational & Research Demonstration Disclaimer:** This project is strictly an educational machine learning engineering demonstration built on a historical benchmark dataset (1994 UCI Statlog German Credit). It does **not** make real lending or underwriting decisions, does **not** use real financial loss figures, does **not** provide legal or regulatory compliance certification, and must **not** be used for production credit underwriting.

---

## Executive Summary & Problem Statement

Standard binary classifiers output deterministic hard labels (`0` or `1`) at a naive `0.50` probability cutoff regardless of epistemic uncertainty, probability miscalibration, or asymmetric decision costs. In real-world credit-risk decision support, **false approvals (`bad` misclassified as `good`) carry substantially higher risk than false rejections (`good` misclassified as `bad`)**, and low-confidence predictions near the decision boundary should not be automated blindly.

The **Underwriting Decision Safety Platform** addresses a fundamental ML safety question:

> *"Can a credit-risk classifier produce well-calibrated probability estimates, quantify prediction uncertainty, and safely abstain by routing ambiguous cases to human review under explicit error-cost and operational-capacity constraints?"*

Instead of maximizing raw accuracy alone, this platform implements an end-to-end **three-way selective classification architecture**:
- **`APPROVE_RECOMMENDATION`** — High-confidence low-risk case (`P(good) >= approve_threshold`, default `0.80`)
- **`REJECT_RECOMMENDATION`** — High-confidence high-risk case (`P(good) <= reject_threshold`, default `0.45`)
- **`HUMAN_REVIEW`** — Uncertain gray-zone case deferred for human underwriting (`reject_threshold < P(good) < approve_threshold`)


## 📊 Project Screenshot

### Picture 1
![SS1 1](./reports/Picture1.png)

### Picture 2
![SS2t 2](./reports/Picture2.png)

### Core Failure Modes Addressed
| Failure Mode in Standard ML Pipelines | Platform Solution |
|---|---|
| Blind automation near `P = 0.50` decision boundaries | Selective classification abstention band (`HUMAN_REVIEW`) with confidence, Shannon entropy, and margin diagnostics |
| Ignoring `5:1` asymmetric misclassification costs | Constrained expected-cost optimization under operational human-review capacity limits (`<= 40%`) |
| Unverified raw scores treated as true likelihoods | Out-of-fold probability calibration (`uncalibrated`, `sigmoid`, `isotonic`) + ECE binning sensitivity audits |
| Overfitting complex tree ensembles on small tabular data | Equal-footing validation benchmarking against regularized linear models & majority baseline with strict test-set isolation |
| Opaque predictions & unmeasured demographic disparities | Local/global SHAP attributions (`LinearExplainer` + `TreeExplainer` comparison) + Fairlearn subgroup diagnostics with small-`n` warnings |
| Notebook-only prototypes without serving or telemetry | Decoupled FastAPI backend (`7` endpoints), 14-section Streamlit dashboard, MLflow registry logging, Evidently offline batch drift monitoring, Docker Compose, and CI/CD |

---

## Project Impact in Numbers

All metrics below are directly measured from the reproducible pipeline run (`random_seed = 42`) on the UCI Statlog German Credit dataset (`700` train / `150` validation / `150` locked held-out test). Expected decision costs reflect **illustrative hypothetical policy assumptions** (`FP = 5.0`, `FN = 1.0`, `Review = 0.5`, `Auto = 0.05`).

| Dimension | Baseline (`[0.50, 0.50]`, Unabstained) | Decision-Safety Policy (`[0.45, 0.80]`) | Conservative Policy (`[0.25, 0.88]`) | Quantitative Impact |
|---|---:|---:|---:|---|
| **Locked Test Auto-Decision Accuracy** | `74.67%` | **`83.33%`** | `93.22%` | **`+8.66 pp`** (`[0.45, 0.80]`) / **`+18.55 pp`** (`conservative`) |
| **Locked Test False Approval Rate** | `15.33%` | **`5.56%`** | `3.39%` | **`-63.7%`** relative reduction (`[0.45, 0.80]`) |
| **Locked Test Hypothetical Cost / App** | `0.9167` | **`0.4560`** | `0.4030` | **`-50.3%`** expected cost reduction on held-out test |
| **Locked Test Coverage / Human Review** | `100.0%` / `0.0%` | **`72.0%` / `28.0%`** | `39.3%` / `60.7%` | Automates `72%` of held-out cases safely within `40%` review cap |
| **Validation (`n=150`) Error Rate** | `22.67%` | **`16.67%`** | `10.87%` | **`-26.5%`** (`[0.45, 0.80]`) / **`-52.1%`** (`conservative`) relative error cut |
| **Validation False Approval Rate** | `16.67%` | **`7.78%`** | `8.70%` | **`-53.3%`** relative false-approval drop on validation |
| **Validation Hypothetical Cost / App** | `0.9433` | **`0.5167`** | `0.5020` | **`-45.2%`** expected cost reduction within `<= 40%` capacity |

### Additional Engineering & Modeling Impact Highlights
- **Held-Out Test Generalization (`n=150`, evaluated once):** `ROC-AUC = 0.8138`, `PR-AUC = 0.9137`, `Brier Score = 0.1575`, `Log Loss = 0.4722`, `ECE = 0.0716`.
- **Hyperparameter Tuning Impact on Gradient Boosted Trees:** Tuning regularized tree depth and subsampling lifted `xgboost` validation `ROC-AUC` from `0.6383 -> 0.7501` (`+0.1118`) and reduced its Brier Score from `0.2608 -> 0.1791` (`-0.0817`), while regularized `logistic_regression` (`C=0.25, L2, liblinear`) still won validation selection (`ROC-AUC = 0.7719`, `Brier = 0.1654`, `4.60s` search time vs `98.03s` for Random Forest).
- **Probability Calibration Diagnostic:** Sigmoid scaling reduced validation ECE from `0.0728 -> 0.0516` (`-29.1%` relative reduction), whereas `uncalibrated` L2 Logistic Regression achieved the lowest validation Brier Score (`0.1654`), prompting principled Brier-based model selection and transparent reporting of ECE binning variance (`0.0337` to `0.1379`).
- **Software Quality & Verification:** **`116` passing tests** across `18` test files with **`95.67%` branch coverage** (`>= 85%` CI enforcement), zero Ruff lint/format violations across `88` files, and zero Mypy type errors across `69` checked source modules.

---

## System Architecture

```mermaid
flowchart LR
    RAW["UCI Statlog German Credit<br/>(data/raw/german.data, 1000 x 21)"] --> VAL["Data Loader & Validator<br/>(Schema, SHA-256, Quality Report)"]
    VAL --> EDA["EDA Engine<br/>(Statistical Tests + 15 Figures)"]
    VAL --> SPLIT["Stratified Split<br/>(700 Train / 150 Val / 150 Test)"]
    SPLIT --> PIPE["Leakage-Safe Sklearn Pipeline<br/>(5 Domain Ratios + ColumnTransformer -> 66 Features)"]
    PIPE --> MOD["Model Suite & 5-Fold Tuning<br/>(Baseline, LR, RF, GB, HGB, XGBoost)"]
    MOD --> CAL["Probability Calibration<br/>(Uncalibrated vs Sigmoid vs Isotonic)"]
    CAL --> DEC["Abstention & Cost Engine<br/>(Approve / Reject / Human Review)"]
    DEC --> XAI["SHAP (Linear & Tree) + Fairlearn Audits"]
    DEC --> CARD["Locked Test Eval & Model Card"]
    CAL --> MLF["MLflow Tracking (SQLite / PostgreSQL)"]
    CAL --> API["FastAPI Service (7 REST Endpoints)"]
    DEC --> API
    XAI --> API
    API --> UI["Streamlit Dashboard (14 Interactive Views)"]
    VAL --> MON["Evidently Offline Batch Drift Monitor"]
```

---

## Key Platform Features

- **Immutable Raw Data & Strict Provenance:** Keeps `data/raw/german.data` untouched (`SHA-256: b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871`), enforces Pydantic/schema bounds across all 20 documented attributes, and maps `credit_risk` (`1 -> good`, `2 -> bad`) without target leakage.
- **Leakage-Safe Feature Engineering:** Fits median/mode imputation, standard scaling, and `OneHotEncoder(handle_unknown="ignore")` strictly inside `X_train` (`n=700`), expanding `20` raw attributes + `5` domain-engineered features (`credit_per_month`, `log_credit_amount`, `credit_to_age_ratio`, `has_checking_account`, `has_savings_account`) into `66` model features.
- **Validation-Only Model Selection:** Benchmarks `majority_baseline`, `logistic_regression`, `random_forest`, `gradient_boosting`, `hist_gradient_boosting`, and `xgboost` via 5-fold stratified CV and `RandomizedSearchCV(n_iter=20)` strictly on `train`/`val`, locking `test` (`n=150`) until all design choices are frozen.
- **Calibration & Reliability Diagnostics:** Evaluates `uncalibrated`, `sigmoid` (Platt scaling), and `isotonic` calibration using 5-fold `CalibratedClassifierCV` on `X_train`, paired with ECE sensitivity sweeps across `5`, `10`, `15`, and `20` uniform vs. quantile bins.
- **Selective Classification & Constrained Cost Engine:** Evaluates 5 abstention policies, generates coverage-vs-accuracy Pareto curves, and searches asymmetric `(reject_threshold, approve_threshold)` grids under operational human-review capacity limits (`15%` to `100%`).
- **Explainability & Subgroup Auditing:** Computes global and local `LinearExplainer` SHAP attributions (`logistic_regression`), compares feature rankings with `random_forest` and `xgboost`, and audits `personal_status_sex`, `age_group`, and `foreign_worker` via Fairlearn `MetricFrame` with explicit `min_subgroup_size = 30` uncertainty warnings.
- **Decoupled Serving & Interactive UI:** Exposes 7 documented FastAPI endpoints with Swagger UI (`/docs`) and powers a 14-section Streamlit workbench communicating exclusively over HTTP (`API_BASE_URL`).
- **MLOps, Drift Monitoring & Containerization:** Logs parameters, metrics, and models (with explicit `skops_trusted_types` safety) to MLflow, monitors feature/prediction/labeled drift offline with Evidently + two-sample KS tests, and packages everything cleanly in Docker Compose + GitHub Actions CI.

---

## Dataset Source, Schema & EDA Highlights

- **Dataset:** Statlog (German Credit Data) — [UCI Machine Learning Repository (#144)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
- **Donor:** Prof. Dr. Hans Hofmann, Institut für Statistik und Ökonometrie, Universität Hamburg (`CC BY 4.0`)
- **Dimensions:** `1,000` rows × `21` raw columns (`7` numerical attributes, `13` categorical attributes, `1` target column `credit_risk`)
- **Data Integrity:** `0` missing values, `0` exact duplicates, `0` schema range violations
- **Class Distribution:** `700` `good` (`70.0%`, binary `1`) vs `300` `bad` (`30.0%`, binary `0`) — `2.3333:1` imbalance ratio (natural empirical priors preserved so probability estimates remain unskewed prior to calibration)
- **Stratified Splits (`seed=42`):** `700` Train (`70%`) / `150` Validation (`15%`) / `150` Held-Out Test (`15%`)

### Top Statistical Associations (`reports/eda_report.md`)
- **Categorical Drivers (Cramér's V & Chi-Square):**
  1. `checking_account_status`: `Cramér's V = 0.3476` (`p < 0.0001`)
  2. `credit_history`: `Cramér's V = 0.2403` (`p < 0.0001`)
  3. `savings_account`: `Cramér's V = 0.1792` (`p < 0.0001`)
  4. `purpose`: `Cramér's V = 0.1561` (`p = 0.000116`)
- **Numerical Drivers (Mann-Whitney U test, Good vs Bad):**
  - `duration_months`: `Good mean = 19.21` vs `Bad mean = 24.86` (`p < 0.0001`, skewness `1.09`)
  - `age_years`: `Good mean = 36.22` vs `Bad mean = 33.96` (`p = 0.000391`, range `19–75`)
  - `credit_amount`: `Good mean = 2,985.46 DM` vs `Bad mean = 3,938.13 DM` (`p = 0.005918`, skewness `1.95`)
  - `installment_rate_pct`: `Good mean = 2.92` vs `Bad mean = 3.10` (`p = 0.019860`)

<p align="center">
  <img src="reports/figures/eda/feature_target_categorical.png" alt="EDA Categorical Feature Risk Associations" width="49%" />
  <img src="reports/figures/eda/correlation_heatmap.png" alt="EDA Numerical Correlation Heatmap" width="49%" />
</p>

---

## Complete Experimental Results & Metrics

### 1. Baseline vs. Tuned Model Comparison (`X_val`, `n=150`; `X_test` Untouched)

Models were evaluated via `5`-fold stratified CV on `X_train` (`n=700`), tuned with `RandomizedSearchCV` (`n_iter=20`, scoring `roc_auc`), and ranked strictly on `X_val` (`n=150`).

| Model | Baseline Val ROC-AUC | Baseline Val Brier | CV Best ROC-AUC | Tuned Val ROC-AUC (Delta) | Tuned Val PR-AUC | Tuned Val F1 | Tuned Val Acc | Tuned Val Brier (Delta) | Tuned Log Loss | Search Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`logistic_regression`** | 0.7623 | 0.1685 | 0.7802 | **0.7719** (`+0.0096`) | 0.8660 | **0.8496** | **0.7733** | **0.1654** (`-0.0031`) | **0.5101** | 4.60s |
| `random_forest` | 0.7468 | 0.1768 | **0.7961** | 0.7505 (`+0.0037`) | **0.8818** | 0.8417 | 0.7467 | 0.1774 (`+0.0006`) | 0.5262 | 98.03s |
| `xgboost` | 0.6383 | 0.2608 | 0.7902 | 0.7501 (`+0.1118`) | 0.8751 | 0.7982 | 0.6933 | 0.1791 (`-0.0817`) | 0.5301 | 16.95s |
| `gradient_boosting` | 0.7183 | 0.1963 | 0.7865 | 0.7422 (`+0.0239`) | 0.8566 | 0.8089 | 0.7133 | 0.1804 (`-0.0159`) | 0.5409 | 75.74s |
| `hist_gradient_boosting` | 0.6739 | 0.2502 | 0.7748 | 0.7242 (`+0.0503`) | 0.8655 | 0.8034 | 0.6933 | 0.1853 (`-0.0649`) | 0.5442 | 30.12s |
| `majority_baseline` | 0.5000 | 0.3000 | 0.5000 | 0.5000 (`0.0000`) | 0.7000 | 0.8235 | 0.7000 | 0.3000 (`0.0000`) | 10.3619 | 0.03s |

> **Selected Model:** Regularized **`logistic_regression`** (`C=0.25`, `penalty='l2'`, `solver='liblinear'`, `class_weight=None`). While tree ensembles memorized small folds slightly better in CV (`0.7961` RF vs `0.7802` LR), L2 Logistic Regression generalized best on `X_val` in both discrimination (`0.7719`) and probability quality (`Brier = 0.1654`), in `4.60s`.

<p align="center">
  <img src="reports/figures/models/tuned_model_comparison_metrics.png" alt="Tuned Model Validation Comparison" width="49%" />
  <img src="reports/figures/models/tuned_roc_pr_curves.png" alt="Tuned Validation ROC and PR Curves" width="49%" />
</p>

---

### 2. Probability Calibration & ECE Binning Sensitivity (`X_val`, `n=150`)

Calibration curves (`sigmoid` and `isotonic`) were fitted strictly on `X_train` via `5`-fold `CalibratedClassifierCV` to prevent leakage.

| Calibration Method | Val Brier Score | Val Log Loss | Val ECE (`10` uniform bins) | Val MCE | Val ROC-AUC | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`uncalibrated`** | **0.1654** | 0.5101 | 0.0728 | 0.2449 | 0.7719 | **Selected** (lowest validation Brier Score; L2 Logistic Regression is already naturally calibrated) |
| `sigmoid` | 0.1658 | **0.5072** | **0.0516** | 0.2403 | 0.7757 | `-29.1%` relative ECE reduction vs uncalibrated |
| `isotonic` | 0.1662 | 0.7313 | 0.0560 | **0.1610** | **0.7768** | Non-parametric step-function overfits `n=700` extreme tails (Log Loss spikes to `0.7313`) |

<details>
<summary><strong>ECE Binning Sensitivity Audit (Uncalibrated Model on Validation Split)</strong> — Click to expand</summary>

| Requested Bins | Binning Strategy | Non-Empty Bins | ECE | MCE |
|---:|---|---:|---:|---:|
| 5 | `uniform` | 5 | 0.0337 | 0.1635 |
| 5 | `quantile` | 5 | 0.0433 | 0.0821 |
| 10 | `uniform` | 9 | 0.0728 | 0.2449 |
| 10 | `quantile` | 10 | 0.0783 | 0.2173 |
| 15 | `uniform` | 13 | 0.0750 | 0.1984 |
| 15 | `quantile` | 15 | 0.0845 | 0.1740 |
| 20 | `uniform` | 17 | 0.0959 | 0.3253 |
| 20 | `quantile` | 20 | 0.1379 | 0.3124 |

*Takeaway:* Because ECE varies from `0.0337` to `0.1379` depending on bin edges on small samples (`n=150`), proper scoring rules (`Brier Score` and `Log Loss`) must always accompany ECE.

</details>

<p align="center">
  <img src="reports/figures/calibration/reliability_diagram.png" alt="Reliability Diagram on Validation Split" width="49%" />
  <img src="reports/figures/calibration/ece_binning_sensitivity.png" alt="ECE Binning Sensitivity Analysis" width="49%" />
</p>

---

### 3. Selective Classification (Abstention) & Cost Optimization (`X_val`, `n=150`)

#### Named Policy Comparison (Validation Split)
| Policy | Review Band `(reject, approve)` | Auto Coverage | Review Rate (Count) | Auto Accuracy | Auto Precision | Auto Recall | Error Rate | False Approval Rate | False Rejection Rate | Expected Cost / App | Meets `<= 40%` Cap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `no_abstention_baseline` | `[0.50, 0.50]` | 100.0% | 0.0% (0) | 0.7733 | 0.7934 | 0.9143 | 0.2267 | 0.1667 | 0.0600 | 0.9433 | Yes |
| `high_coverage` | `[0.45, 0.70]` | 77.3% | 22.7% (34) | 0.8103 | 0.8427 | 0.9036 | 0.1897 | 0.1207 | 0.0690 | 0.6720 | Yes |
| **`recommended_cost_optimal`** | **`[0.45, 0.80]`** | **60.0%** | **40.0% (60)** | **0.8333** | — | — | **0.1667** | **0.0778** | **0.0889** | **0.5167** | **Yes** |
| `balanced` | `[0.35, 0.80]` | 49.3% | 50.7% (76) | 0.8649 | 0.8889 | 0.9492 | 0.1351 | 0.0946 | 0.0405 | 0.5313 | No |
| `quality_first` | `[0.30, 0.85]` | 38.0% | 62.0% (93) | 0.8596 | 0.8980 | 0.9362 | 0.1404 | 0.0877 | 0.0526 | 0.5157 | No |
| `conservative` | `[0.25, 0.88]` | 30.7% | 69.3% (104) | **0.8913** | **0.9048** | **0.9744** | **0.1087** | 0.0870 | **0.0217** | **0.5020** | No |

#### Review-Capacity Sensitivity Analysis (`X_val`, Hypothetical Cost Matrix)
| Max Human Review Capacity | Optimal Band `(reject, approve)` | Expected Cost / App | Achieved Review Rate | Auto Coverage | Auto Accuracy |
|---:|---|---:|---:|---:|---:|
| `15%` | `[0.45, 0.60]` | `0.7240` | `12.0%` | `88.0%` | `0.8106` |
| `25%` | `[0.45, 0.70]` | `0.6720` | `22.7%` | `77.3%` | `0.8103` |
| **`40%` (Default)** | **`[0.45, 0.80]`** | **`0.5167`** | **`40.0%`** | **`60.0%`** | **`0.8333`** |
| `60%` | `[0.45, 0.85]` | `0.4920` | `49.3%` | `50.7%` | `0.8289` |
| `100%` | `[0.45, 0.85]` | `0.4920` | `49.3%` | `50.7%` | `0.8289` |

<p align="center">
  <img src="reports/figures/decision/coverage_vs_quality_curve.png" alt="Coverage vs Auto-Decision Accuracy Curve" width="49%" />
  <img src="reports/figures/decision/cost_threshold_heatmap.png" alt="Hypothetical Expected Cost Threshold Heatmap" width="49%" />
</p>

---

### 4. Final Locked Held-Out Test Evaluation (`X_test`, `n=150`)

Evaluated **exactly once** after freezing `logistic_regression` (`C=0.25, L2, liblinear`), `uncalibrated` probabilities, and the `[0.45, 0.80]` decision thresholds from validation:

- **Overall Discrimination & Calibration (`threshold = 0.50`):**
  `ROC-AUC = 0.8138` | `PR-AUC = 0.9137` | `Accuracy = 0.7467` | `Precision = 0.7965` | `Recall = 0.8571` | `F1 = 0.8257` | `Brier Score = 0.1575` | `Log Loss = 0.4722` | `ECE = 0.0716` | `MCE = 0.3393`

| Policy (`X_test`, `n=150`) | Review Band | Auto Coverage | Human Review Rate | Auto Accuracy | False Approval Rate | Expected Cost / App |
|---|---|---:|---:|---:|---:|---:|
| `no_abstention_baseline` | `[0.50, 0.50]` | 100.0% | 0.0% | 0.7467 | 0.1533 | 0.9167 |
| **`recommended_cost_optimal` (Locked)** | **`[0.45, 0.80]`** | **72.0%** | **28.0%** | **0.8333** | **0.0556** | **0.4560** |
| `high_coverage` | `[0.45, 0.70]` | 81.3% | 18.7% | 0.8197 | 0.0820 | 0.5473 |
| `balanced` | `[0.35, 0.80]` | 64.7% | 35.3% | 0.8660 | 0.0619 | 0.4557 |
| `quality_first` | `[0.30, 0.85]` | 50.0% | 50.0% | 0.8933 | 0.0533 | 0.4350 |
| `conservative` | `[0.25, 0.88]` | 39.3% | 60.7% | **0.9322** | **0.0339** | **0.4030** |

---

### 5. SHAP Explainability (`LinearExplainer` + Cross-Model Comparison)

> **Disclaimer:** SHAP attributions explain statistical feature contributions for this specific model pipeline. They do **not** imply causal mechanisms or satisfy legal adverse-action notice requirements.

- **Top Global SHAP Drivers (`logistic_regression` on `X_val`):**
  1. `duration_months` (`Mean |SHAP| = 0.4000`, mean signed `-0.0276`)
  2. `has_checking_account` (`0.3982`, `-0.0548`)
  3. `log_credit_amount` (`0.2857`, `+0.0796`)
  4. `credit_history_A34` (`0.2677`, `-0.0653`)
  5. `installment_rate_pct` (`0.2127`, `+0.0522`)
  6. `savings_account_A61` (`0.1886`), `purpose_A43` (`0.1752`), `purpose_A41` (`0.1654`), `checking_account_status_A11` (`0.1572`), `purpose_A40` (`0.1558`)
- **Boundary Deferral Example (Validation Row `#25`, `P(good) = 0.5448` -> `HUMAN_REVIEW`):**
  Top downward risk drivers (`has_checking_account`: `-0.3614`, `checking_account_status_A11`: `-0.3338`, `log_credit_amount`: `-0.2202`, `credit_history_A34`: `-0.2099`) nearly offset upward protective drivers (`has_savings_account`: `+0.3381`, `savings_account_A61`: `+0.2695`, `duration_months`: `+0.2118`), pushing the applicant into the human-review gray zone instead of making a coin-flip decision.

<p align="center">
  <img src="reports/figures/explainability/shap_global_bar.png" alt="SHAP Global Top Features Bar Chart" width="49%" />
  <img src="reports/figures/explainability/shap_local_explanation.png" alt="SHAP Local Explanation for Validation Row 25" width="49%" />
</p>

---

### 6. Fairlearn Subgroup Diagnostics (`X_val`, `min_subgroup_size = 30`)

> **Disclaimer:** Subgroup checks are exploratory statistical audits on a small historical dataset (`1994`, `n=150` validation rows). They do **not** certify fairness or legal compliance.

| Protected Attribute | Demographic Parity Diff | Demographic Parity Ratio | Equalized Odds Diff | Small-Sample Warnings (`n < 30`) | Key Subgroup Observation |
|---|---:|---:|---:|---|---|
| `personal_status_sex` | `0.5000` | `0.5000` | `0.6667` | `['A91' (n=4), 'A94' (n=15)]` | Adequately sized `A92` (`female`, `n=53`) and `A93` (`male:single`, `n=78`) show near-parity (`selection_rate` `0.792` vs `0.795`, `auto_accuracy` `0.8387` vs `0.8200`, review rates `41.5%` vs `35.9%`) |
| `age_group` | `0.1949` | `0.7792` | `0.1364` | `['50+' (n=22)]` | Younger applicants `<25` (`n=32`) experience higher uncertainty deferral (`50.0%` human review, `0.7500` auto accuracy) than `35-49` (`n=51`, `35.3%` review, `0.9394` auto accuracy) |
| `foreign_worker` | `0.2042` | `0.7958` | `0.4545` | `['A202' (n=8)]` | Severely imbalanced feature (`142` `A201` vs `8` `A202` in `X_val`; disparity ratios driven by `n=8`) |

<p align="center">
  <img src="reports/figures/fairness/fairness_subgroup_rates.png" alt="Fairness Subgroup Selection and Human Review Rates" width="60%" />
</p>

---

### 7. Offline Batch Drift Monitoring (`Evidently 0.7` + Two-Sample KS Test)

Comparing reference training distribution (`n=700`) against the held-out test batch (`n=150`) cleanly verifies pipeline telemetry without automatic retraining:
- **Dataset Drift Detected:** `False` (`2 / 21` monitored columns = `9.5%`; `savings_account` chi-square `p=0.0026`, `property` chi-square `p=0.0348`)
- **Prediction Drift (`P(good)`):** `KS stat = 0.0767`, `p = 0.4408` -> `detected = False`
- **Batch Routing & Quality:** `28.0%` human review rate, `0` missing values, `0` exact duplicates
- **Labeled Batch Performance:** `ROC-AUC = 0.8138`, `Brier = 0.1575`, `ECE = 0.07164`, `Auto Accuracy = 0.8333`

<p align="center">
  <img src="reports/figures/monitoring/feature_and_prediction_drift.png" alt="Feature and Prediction Drift Monitoring Chart" width="68%" />
</p>

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Data & Numerics** | Python `3.12`, Pandas, NumPy, SciPy, PyYAML, Parquet |
| **Machine Learning & Calibration** | Scikit-learn (`Pipeline`, `ColumnTransformer`, `RandomizedSearchCV`, `CalibratedClassifierCV`), XGBoost, Joblib |
| **Explainability & Fairness** | SHAP (`LinearExplainer`, `TreeExplainer`, `KernelExplainer`), Fairlearn (`MetricFrame`, disparity metrics) |
| **Backend API** | FastAPI, Pydantic v2, Uvicorn |
| **Frontend Dashboard** | Streamlit (`14` sections), HTTPX, Plotly, Matplotlib, Seaborn |
| **MLOps & Monitoring** | MLflow (`3.x`, SQLite / PostgreSQL), Evidently (`0.7`), Docker, Docker Compose |
| **Testing & CI/CD** | Pytest, `pytest-cov` (`95.67%` branch coverage), Ruff, Mypy, GitHub Actions |

---

## Repository Structure

```text
Underwriting-Decision-Safety-Platform/
├── .github/workflows/
│   └── ci.yml                             # Ruff, Mypy, E2E smoke test, Pytest coverage gate
├── app/
│   ├── api/
│   │   ├── main.py                        # FastAPI entrypoint & lifespan loading
│   │   ├── routes/                        # /health, /model-info, /metrics, /predict, /explain, /decision-policy/evaluate
│   │   ├── schemas/underwriting.py        # Strict Pydantic v2 validation for 20 attributes
│   │   └── services/model_service.py      # Inference, SHAP explanation & policy simulation service
│   └── dashboard/
│       ├── streamlit_app.py               # 14-section interactive decision-safety workbench
│       ├── api_client.py                  # Decoupled HTTPX API client
│       ├── components/ui.py               # Shared KPI banners, formatting & disclaimers
│       └── pages/                         # Analytics, safety/ops, and applicant triage views
├── configs/
│   ├── config.yaml                        # Paths, splits, random seed (42), MLflow config
│   ├── model_config.yaml                  # CV folds, RandomizedSearchCV n_iter, model grids
│   └── policy_config.yaml                 # Abstention policies, hypothetical costs, fairness settings
├── data/raw/
│   ├── german.data                        # Immutable UCI Statlog German Credit dataset (1,000 rows)
│   └── german.doc                         # Original UCI documentation
├── notebooks/
│   └── 01_eda.ipynb                       # Exploratory data analysis notebook
├── reports/                               # Generated JSON/CSV/MD/HTML reports + 47 PNG/HTML figures
│   ├── figures/{eda,models,calibration,decision,explainability,fairness,monitoring}/
│   ├── monitoring/{drift_report.md,drift_report.json,evidently_drift_report.html}
│   └── model_card.{md,json,html}          # Formal model card + evaluation & audit reports
├── scripts/                               # 15 modular CLI pipeline scripts + run_e2e_pipeline.py
├── src/underwriting/
│   ├── data/                              # Schema, loader, validator, EDA engine
│   ├── features/                          # Domain feature engineer, stratified splitter, preprocessor
│   ├── evaluation/                        # Classification & calibration metrics (Brier, ECE, MCE)
│   ├── models/                            # Model registry, baseline trainer, tuning, MLflow tracking
│   ├── calibration/                       # Out-of-fold sigmoid/isotonic calibrators & ECE sensitivity
│   ├── decision/                          # 3-way abstention routing & constrained cost optimization
│   ├── explainability/                    # SHAP global/local & cross-model comparison
│   ├── fairness/                          # Fairlearn subgroup diagnostics with min_n=30 checks
│   ├── monitoring/                        # Evidently offline batch drift & KS prediction tests
│   ├── reporting/                         # Locked held-out test eval & multi-format model card
│   └── utils/                             # Typed config loader, exceptions, logging
├── tests/                                 # 18 unit & integration test files (116 tests)
├── Dockerfile                             # FastAPI backend container
├── Dockerfile.dashboard                   # Streamlit frontend container
├── docker-compose.yml                     # MLflow + FastAPI + Dashboard (+ optional Postgres)
├── Makefile                               # Developer lint/format/typecheck/test shortcuts
├── pyproject.toml                         # Build metadata, Ruff, Mypy, Coverage >= 85% config
└── requirements.txt                       # Pinned environment dependencies
```

---

## Setup, Pipeline Execution & Serving

### 1. Environment Setup (Windows PowerShell)

```powershell
uv venv .venv --python 3.12.6
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
uv pip install -e . --no-deps
Copy-Item .env.example .env
```

*(On Linux/macOS, activate via `source .venv/bin/activate` and invoke `python` / `uvicorn` / `streamlit` directly.)*

### 2. Reproduce the Full End-to-End ML Pipeline

Execute all stages — validation, EDA, leakage-safe splitting, baseline & hyperparameter tuning, calibration, abstention optimization, SHAP, Fairlearn, locked held-out evaluation, model card generation, MLflow logging, and Evidently monitoring — with one command:

```powershell
.\.venv\Scripts\python.exe scripts\run_e2e_pipeline.py
```

Or run individual modular stages step by step:

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\validate_data.py
.\.venv\Scripts\python.exe scripts\run_eda.py
.\.venv\Scripts\python.exe scripts\prepare_features.py
.\.venv\Scripts\python.exe scripts\train.py
.\.venv\Scripts\python.exe scripts\tune_models.py
.\.venv\Scripts\python.exe scripts\calibrate_models.py
.\.venv\Scripts\python.exe scripts\evaluate_abstention.py
.\.venv\Scripts\python.exe scripts\optimize_policy.py
.\.venv\Scripts\python.exe scripts\run_explainability_and_fairness.py
.\.venv\Scripts\python.exe scripts\evaluate.py
.\.venv\Scripts\python.exe scripts\generate_reports.py
.\.venv\Scripts\python.exe scripts\log_mlflow.py
.\.venv\Scripts\python.exe scripts\run_monitoring.py
```

### 3. Launch the FastAPI Backend & Swagger UI

```powershell
.\.venv\Scripts\uvicorn.exe app.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI / Swagger docs are available at `http://localhost:8000/docs`.

| Method & Path | Description |
|---|---|
| `GET /health` | Service readiness, loaded model identity & version |
| `GET /model-info` | Active model, hyperparameters, calibration method, policies & 20-feature schema |
| `GET /metrics` | Serialized validation, held-out test, calibration, abstention, cost, SHAP & fairness metrics |
| `POST /predict` | Calibrated `prob_good`, predictive entropy, margin & 3-way routing recommendation |
| `POST /predict/batch` | Batch scoring (up to `500` records) with aggregate human-review summary |
| `POST /explain` | Top positive/negative local SHAP attributions alongside routing outcome |
| `POST /decision-policy/evaluate` | Live threshold & hypothetical cost simulation on validation or held-out test split |

<details>
<summary><strong>Example <code>POST /predict</code> JSON Request Payload</strong></summary>

```json
{
  "applicant": {
    "checking_account_status": "A12",
    "duration_months": 24,
    "credit_history": "A32",
    "purpose": "A43",
    "credit_amount": 2500,
    "savings_account": "A61",
    "employment_duration": "A73",
    "installment_rate_pct": 3,
    "personal_status_sex": "A93",
    "other_debtors_guarantors": "A101",
    "present_residence_since": 2,
    "property": "A121",
    "age_years": 34,
    "other_installment_plans": "A143",
    "housing": "A152",
    "existing_credits_count": 1,
    "job": "A173",
    "dependents_count": 1,
    "telephone": "A192",
    "foreign_worker": "A201"
  }
}
```

</details>

### 4. Launch the 14-Section Streamlit Workbench

With the FastAPI server running on port `8000`:

```powershell
.\.venv\Scripts\streamlit.exe run app\dashboard\streamlit_app.py --server.port 8501
```

Available dashboard sections at `http://localhost:8501`:
1. **Overview** — Platform KPIs, problem framing & architectural overview
2. **Dataset Explorer** — Schema, target distribution & statistical EDA visuals
3. **Model Comparison** — Baseline vs. tuned validation benchmark & training time
4. **Model Performance** — Locked held-out test ROC-AUC, PR-AUC, F1 & Brier metrics
5. **Probability Calibration** — Reliability diagrams & ECE uniform/quantile binning sensitivity
6. **Coverage vs Quality** — Abstention Pareto frontier & decision probability zones
7. **Decision Policy Simulator** — Live custom `(reject, approve)` threshold simulation via FastAPI
8. **Cost Optimization** — Constrained cost matrix curves & capacity sensitivity table
9. **SHAP Explainability** — Global feature drivers, cross-model comparison & local waterfalls
10. **Fairness Diagnostics** — Fairlearn subgroup rates, disparity gaps & low-`n` warnings
11. **Applicant Triage Demo** — Interactive 20-attribute applicant form wired to `/predict` & `/explain`
12. **Data Quality** — Schema validation audit, outlier inventory & missing/duplicate checks
13. **Drift Monitoring** — Evidently offline batch drift telemetry & KS prediction drift check
14. **Model Information** — Formal model card, hyperparameters & limitations

### 5. Docker & Docker Compose Stack

```powershell
# Launch MLflow (port 5000), FastAPI (port 8000), and Streamlit Dashboard (port 8501)
docker compose up --build

# Optional: include PostgreSQL persistent backend for MLflow
docker compose --profile postgres up --build
```

*(Before running with `--profile postgres`, set `POSTGRES_PASSWORD` in `.env`.)*

### 6. Quality Checks, Testing & CI/CD

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs Ruff lint/format verification, Mypy static typing, an end-to-end pipeline smoke test, and Pytest with a strict `>= 85%` branch coverage threshold:

```powershell
.\.venv\Scripts\ruff.exe check src tests scripts app
.\.venv\Scripts\ruff.exe format --check src tests scripts app
.\.venv\Scripts\mypy.exe src scripts app
.\.venv\Scripts\pytest.exe -v --cov=src/underwriting --cov-report=term-missing
```

---

## Known Limitations & Future Scope

### Known Limitations
- **Historical 1994 Benchmark:** `german.data` reflects 1994 credit records denominated in Deutsche Marks (`DM`) and historical institutional lending biases, not contemporary credit portfolios or macro conditions.
- **Small Sample Size (`1,000` total; `150` validation / `150` test):** Creates variance in extreme probability calibration bins and low statistical power in rare subgroups (`A91 n=4`, `A94 n=15`, `A202 n=8`, `50+ n=22`).
- **Conflated Sensitive Attributes & Missing Codes:** `personal_status_sex` combines gender and marital status into a single categorical variable, and documented code `A95` (`female : single`) has `0` observations in `german.data`.
- **No Temporal Ordering:** Records lack application timestamps, preventing true out-of-time backtesting or temporal concept-drift measurement.
- **Illustrative Cost Assumptions:** Cost parameters (`FP=5.0`, `FN=1.0`, `Review=0.5`, `Auto=0.05`) are educational demonstration inputs rather than audited financial loss or underwriter staffing cost studies.
- **Non-Causal Explainability & Fairness Impossibility:** SHAP values measure model feature attribution rather than real-world causality and do not satisfy regulatory adverse-action notice requirements; simultaneously optimizing conflicting mathematical fairness criteria (demographic parity vs. equalized odds) is mathematically impossible when subgroup base rates differ.
- **Offline Batch Monitoring Only:** Evidently drift detection runs on discrete batch snapshots without real-time streaming or automated retraining.

### Future Scope
- **Out-of-Time Evaluation:** Benchmark the three-way abstention pipeline on large-scale, time-stamped credit datasets with macro-regime shifts.
- **Distribution-Free Conformal Prediction:** Pair calibrated probabilities with conformal prediction sets for finite-sample uncertainty guarantees.
- **Human-in-the-Loop Outcome Capture:** Persist adjudicated outcomes from `HUMAN_REVIEW` queues to recalibrate thresholds and detect label shift over time.
- **Cloud Deployment Blueprints:** Add production IaC/container manifests (e.g., Cloud Run / ECS with managed secret stores) when deploying beyond local demonstration.

---

## License & Attribution

- **Source Code License:** Released under the [MIT License](LICENSE).
- **Dataset Attribution:** Statlog (German Credit Data), Prof. Dr. Hans Hofmann, UCI Machine Learning Repository, licensed under CC BY 4.0.
