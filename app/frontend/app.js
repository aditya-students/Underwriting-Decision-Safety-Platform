(() => {
  "use strict";

  const TAB_TITLES = {
    overview: "Executive Decision Safety Overview",
    triage: "Live Applicant Triage & SHAP Attribution",
    simulator: "Interactive Decision Policy & Cost Simulator",
    models: "Model Suite & Probability Calibration Lab",
    xai: "SHAP Explainability & Fairlearn Subgroup Audit",
    telemetry: "Dataset Quality & Offline Batch Drift Monitor",
    gallery: "Generated Analytical Figures & Model Card",
  };

  const FEATURE_SPECS = [
    // Primary group
    {
      group: "primary",
      name: "checking_account_status",
      label: "Checking Account Status",
      type: "select",
      options: [
        ["A11", "A11: < 0 DM (Overdrawn)"],
        ["A12", "A12: 0 to < 200 DM"],
        ["A13", "A13: >= 200 DM / Salary >= 1 yr"],
        ["A14", "A14: No Checking Account"],
      ],
    },
    { group: "primary", name: "duration_months", label: "Loan Duration (Months)", type: "number", min: 1, max: 120, step: 1 },
    { group: "primary", name: "credit_amount", label: "Credit Amount (DM)", type: "number", min: 1, max: 1000000, step: 50 },
    {
      group: "primary",
      name: "credit_history",
      label: "Credit History",
      type: "select",
      options: [
        ["A30", "A30: No credits / all paid duly"],
        ["A31", "A31: All credits at bank paid duly"],
        ["A32", "A32: Existing credits paid duly till now"],
        ["A33", "A33: Delay in paying off in past"],
        ["A34", "A34: Critical account / other credits"],
      ],
    },
    {
      group: "primary",
      name: "purpose",
      label: "Loan Purpose",
      type: "select",
      options: [
        ["A40", "A40: Car (new)"],
        ["A41", "A41: Car (used)"],
        ["A42", "A42: Furniture / equipment"],
        ["A43", "A43: Radio / television"],
        ["A44", "A44: Domestic appliances"],
        ["A45", "A45: Repairs"],
        ["A46", "A46: Education"],
        ["A48", "A48: Retraining"],
        ["A49", "A49: Business"],
        ["A410", "A410: Others"],
      ],
    },
    { group: "primary", name: "installment_rate_pct", label: "Installment Rate Tier (1-4)", type: "number", min: 1, max: 4, step: 1 },

    // Financial group
    {
      group: "financial",
      name: "savings_account",
      label: "Savings / Bonds",
      type: "select",
      options: [
        ["A61", "A61: < 100 DM"],
        ["A62", "A62: 100 to < 500 DM"],
        ["A63", "A63: 500 to < 1000 DM"],
        ["A64", "A64: >= 1000 DM"],
        ["A65", "A65: Unknown / no savings"],
      ],
    },
    {
      group: "financial",
      name: "employment_duration",
      label: "Employment Tenure",
      type: "select",
      options: [
        ["A71", "A71: Unemployed"],
        ["A72", "A72: < 1 year"],
        ["A73", "A73: 1 to < 4 years"],
        ["A74", "A74: 4 to < 7 years"],
        ["A75", "A75: >= 7 years"],
      ],
    },
    {
      group: "financial",
      name: "property",
      label: "Collateral / Property",
      type: "select",
      options: [
        ["A121", "A121: Real estate"],
        ["A122", "A122: Savings agreement / life insurance"],
        ["A123", "A123: Car or other"],
        ["A124", "A124: Unknown / no property"],
      ],
    },
    {
      group: "financial",
      name: "other_installment_plans",
      label: "Other Installment Plans",
      type: "select",
      options: [
        ["A141", "A141: Bank"],
        ["A142", "A142: Stores"],
        ["A143", "A143: None"],
      ],
    },
    {
      group: "financial",
      name: "other_debtors_guarantors",
      label: "Co-Applicant / Guarantor",
      type: "select",
      options: [
        ["A101", "A101: None"],
        ["A102", "A102: Co-applicant"],
        ["A103", "A103: Guarantor"],
      ],
    },
    { group: "financial", name: "existing_credits_count", label: "Existing Credits at Bank", type: "number", min: 1, max: 50, step: 1 },

    // Demographic & context group
    { group: "demographic", name: "age_years", label: "Age (Years)", type: "number", min: 18, max: 120, step: 1 },
    {
      group: "demographic",
      name: "housing",
      label: "Housing Status",
      type: "select",
      options: [
        ["A151", "A151: Rent"],
        ["A152", "A152: Own"],
        ["A153", "A153: For free"],
      ],
    },
    { group: "demographic", name: "present_residence_since", label: "Residence Duration Tier (1-4)", type: "number", min: 1, max: 4, step: 1 },
    {
      group: "demographic",
      name: "job",
      label: "Job Classification",
      type: "select",
      options: [
        ["A171", "A171: Unemployed / unskilled non-resident"],
        ["A172", "A172: Unskilled resident"],
        ["A173", "A173: Skilled employee / official"],
        ["A174", "A174: Management / self-employed"],
      ],
    },
    {
      group: "demographic",
      name: "personal_status_sex",
      label: "Personal Status / Sex (Historical)",
      type: "select",
      options: [
        ["A91", "A91: Male divorced/separated"],
        ["A92", "A92: Female divorced/separated/married"],
        ["A93", "A93: Male single"],
        ["A94", "A94: Male married/widowed"],
      ],
    },
    { group: "demographic", name: "dependents_count", label: "Dependents Count", type: "number", min: 1, max: 20, step: 1 },
    {
      group: "demographic",
      name: "telephone",
      label: "Registered Telephone",
      type: "select",
      options: [
        ["A191", "A191: None"],
        ["A192", "A192: Registered in applicant name"],
      ],
    },
    {
      group: "demographic",
      name: "foreign_worker",
      label: "Foreign Worker Indicator",
      type: "select",
      options: [
        ["A201", "A201: Yes"],
        ["A202", "A202: No"],
      ],
    },
  ];

  const PRESETS = {
    low_risk: {
      checking_account_status: "A14",
      duration_months: 12,
      credit_amount: 1450,
      credit_history: "A34",
      purpose: "A43",
      installment_rate_pct: 2,
      savings_account: "A64",
      employment_duration: "A75",
      property: "A121",
      other_installment_plans: "A143",
      other_debtors_guarantors: "A103",
      existing_credits_count: 1,
      age_years: 42,
      housing: "A152",
      present_residence_since: 4,
      job: "A173",
      personal_status_sex: "A93",
      dependents_count: 1,
      telephone: "A192",
      foreign_worker: "A201",
    },
    borderline: {
      checking_account_status: "A12",
      duration_months: 24,
      credit_amount: 3200,
      credit_history: "A32",
      purpose: "A40",
      installment_rate_pct: 3,
      savings_account: "A61",
      employment_duration: "A73",
      property: "A122",
      other_installment_plans: "A143",
      other_debtors_guarantors: "A101",
      existing_credits_count: 1,
      age_years: 31,
      housing: "A152",
      present_residence_since: 2,
      job: "A173",
      personal_status_sex: "A93",
      dependents_count: 1,
      telephone: "A191",
      foreign_worker: "A201",
    },
    high_risk: {
      checking_account_status: "A11",
      duration_months: 48,
      credit_amount: 12500,
      credit_history: "A30",
      purpose: "A40",
      installment_rate_pct: 4,
      savings_account: "A61",
      employment_duration: "A72",
      property: "A124",
      other_installment_plans: "A141",
      other_debtors_guarantors: "A101",
      existing_credits_count: 2,
      age_years: 23,
      housing: "A151",
      present_residence_since: 1,
      job: "A172",
      personal_status_sex: "A92",
      dependents_count: 2,
      telephone: "A191",
      foreign_worker: "A201",
    },
  };

  const GALLERY_FIGURES = [
    { cat: "decision", title: "Coverage vs. Auto Accuracy Curve", src: "/figures/decision/coverage_vs_quality_curve.png" },
    { cat: "decision", title: "Cost vs. Coverage Pareto Frontier", src: "/figures/decision/cost_vs_coverage_tradeoff.png" },
    { cat: "decision", title: "Expected Cost Threshold Heatmap", src: "/figures/decision/cost_threshold_heatmap.png" },
    { cat: "decision", title: "Decision Probability Zones", src: "/figures/decision/probability_decision_zones.png" },
    { cat: "models", title: "Tuned Model Validation Metrics", src: "/figures/models/tuned_model_comparison_metrics.png" },
    { cat: "models", title: "Tuned ROC & PR Curves", src: "/figures/models/tuned_roc_pr_curves.png" },
    { cat: "calibration", title: "Probability Reliability Diagram", src: "/figures/calibration/reliability_diagram.png" },
    { cat: "calibration", title: "ECE Binning Sensitivity", src: "/figures/calibration/ece_binning_sensitivity.png" },
    { cat: "explainability", title: "SHAP Global Importance", src: "/figures/explainability/shap_global_bar.png" },
    { cat: "explainability", title: "SHAP Beeswarm Distribution", src: "/figures/explainability/shap_summary_beeswarm.png" },
    { cat: "explainability", title: "SHAP Local Boundary Case (#25)", src: "/figures/explainability/shap_local_explanation.png" },
    { cat: "explainability", title: "Cross-Model SHAP Ranking", src: "/figures/explainability/shap_model_comparison.png" },
    { cat: "fairness", title: "Subgroup Selection & Review Rates", src: "/figures/fairness/fairness_subgroup_rates.png" },
    { cat: "fairness", title: "Subgroup Calibration & Auto Accuracy", src: "/figures/fairness/fairness_calibration_and_accuracy_by_group.png" },
    { cat: "eda", title: "Categorical Risk Associations", src: "/figures/eda/feature_target_categorical.png" },
    { cat: "eda", title: "Numerical Correlation Heatmap", src: "/figures/eda/correlation_heatmap.png" },
    { cat: "monitoring", title: "Feature & Prediction Batch Drift", src: "/figures/monitoring/feature_and_prediction_drift.png" },
  ];

  const state = {
    health: null,
    modelInfo: null,
    metrics: null,
    galleryCategory: "all",
  };

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pct(val, digits = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return `${(Number(val) * 100).toFixed(digits)}%`;
  }

  function num(val, digits = 4) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return Number(val).toFixed(digits);
  }

  async function apiGet(path) {
    const res = await fetch(path);
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`GET ${path} failed (${res.status}): ${txt}`);
    }
    return res.json();
  }

  async function apiPost(path, payload) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        detail = err.detail ? JSON.stringify(err.detail) : detail;
      } catch (_) {
        // fall back to generic status
      }
      throw new Error(detail);
    }
    return res.json();
  }

  function initTabs() {
    const buttons = document.querySelectorAll("#nav-tabs .nav-btn");
    const panels = document.querySelectorAll(".tab-panel");
    const heading = document.getElementById("page-title");

    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        buttons.forEach((b) => {
          const active = b.dataset.tab === target;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
        heading.textContent = TAB_TITLES[target] || "Underwriting Decision Safety";
      });
    });
  }

  function renderHeaderTelemetry() {
    const dot = document.getElementById("status-dot");
    const statusText = document.getElementById("status-text");
    const statusMeta = document.getElementById("status-meta");
    const pillModel = document.getElementById("pill-model");
    const pillBand = document.getElementById("pill-band");

    if (state.health && state.health.model_loaded) {
      dot.className = "pulse-dot online";
      statusText.textContent = `API ${state.health.status.toUpperCase()}`;
      statusMeta.textContent = `${state.health.model_name} • ${state.health.calibration_method} • v${state.health.model_version}`;
    } else {
      dot.className = "pulse-dot offline";
      statusText.textContent = "API Unavailable";
      statusMeta.textContent = "Check FastAPI server";
    }

    if (state.modelInfo) {
      const def = state.modelInfo.default_thresholds;
      pillModel.textContent = `Model: ${state.modelInfo.model_name} (${state.modelInfo.calibration_method})`;
      pillBand.textContent = `Review Band: [${num(def.reject_threshold, 2)}, ${num(def.approve_threshold, 2)}]`;
      document.getElementById("seed-meta").textContent =
        `UCI Statlog #144 • Seed ${state.modelInfo.random_seed} • ${state.modelInfo.raw_features.length} Raw -> 66 Features`;
    }
  }

  /* ---------- TAB 1: OVERVIEW ---------- */
  function renderOverview() {
    const reports = state.metrics?.reports || {};
    const finalTest = reports.final_test_evaluation || {};
    const overall = finalTest.test_classification_metrics || {};
    const locked = finalTest.locked_recommended_policy_test_results || {};
    const allTest = finalTest.all_policy_test_results || [];
    const baselineTest = allTest.find((p) => p.policy_name === "no_abstention_baseline") || {};

    const falseApprDrop =
      baselineTest.false_approval_rate > 0
        ? ((baselineTest.false_approval_rate - locked.false_approval_rate) / baselineTest.false_approval_rate) * 100
        : 0;
    const costDrop =
      baselineTest.expected_decision_cost > 0
        ? ((baselineTest.expected_decision_cost - locked.expected_decision_cost) / baselineTest.expected_decision_cost) * 100
        : 0;

    const kpis = [
      {
        label: "Locked Test ROC-AUC (n=150)",
        value: num(overall.roc_auc, 4),
        delta: `PR-AUC ${num(overall.pr_auc, 4)} • Brier ${num(overall.brier_score, 4)}`,
        cls: "cyan",
      },
      {
        label: "Test Auto-Decision Accuracy",
        value: pct(locked.auto_decision_accuracy, 2),
        delta: `+${((locked.auto_decision_accuracy - baselineTest.auto_decision_accuracy) * 100).toFixed(2)} pp vs unabstained`,
        cls: "",
      },
      {
        label: "False Approval Rate (Test)",
        value: pct(locked.false_approval_rate, 2),
        delta: `-${falseApprDrop.toFixed(1)}% relative drop (from ${pct(baselineTest.false_approval_rate, 2)})`,
        cls: "",
      },
      {
        label: "Hypothetical Cost / App (Test)",
        value: num(locked.expected_decision_cost, 4),
        delta: `-${costDrop.toFixed(1)}% vs ${num(baselineTest.expected_decision_cost, 4)} baseline`,
        cls: "",
      },
      {
        label: "Test Coverage / Review Rate",
        value: `${pct(locked.overall_coverage, 0)} / ${pct(locked.human_review_rate, 0)}`,
        delta: `${locked.auto_decision_count} auto • ${locked.human_review_count} deferred to review`,
        cls: "warn",
      },
    ];

    document.getElementById("overview-kpis").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${esc(k.label)}</div>
        <div class="kpi-value">${esc(k.value)}</div>
        <div class="kpi-delta ${esc(k.cls)}">${esc(k.delta)}</div>
      </div>`
      )
      .join("");

    // SVG Stacked Three-Way Routing Visual
    const policiesToPlot = ["no_abstention_baseline", "high_coverage", "recommended_cost_optimal", "balanced", "conservative"]
      .map((name) => allTest.find((r) => r.policy_name === name))
      .filter(Boolean);

    const w = 560;
    const rowH = 44;
    const h = 36 + policiesToPlot.length * rowH;
    const barX = 188;
    const barW = 290;

    const rowsSvg = policiesToPlot
      .map((p, idx) => {
        const y = 26 + idx * rowH;
        const total = p.total_count || 150;
        const appW = (p.approve_count / total) * barW;
        const revW = (p.human_review_count / total) * barW;
        const rejW = (p.reject_count / total) * barW;
        return `
          <text x="0" y="${y + 15}" fill="#e2e8f0" font-size="11.5" font-family="JetBrains Mono, monospace">${esc(p.policy_name)}</text>
          <rect x="${barX}" y="${y}" width="${appW.toFixed(1)}" height="20" rx="3" fill="#10b981"/>
          <rect x="${(barX + appW).toFixed(1)}" y="${y}" width="${revW.toFixed(1)}" height="20" fill="#f59e0b"/>
          <rect x="${(barX + appW + revW).toFixed(1)}" y="${y}" width="${rejW.toFixed(1)}" height="20" rx="3" fill="#ef4444"/>
          <text x="${barX + barW + 10}" y="${y + 15}" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">Acc ${pct(p.auto_decision_accuracy, 1)}</text>
        `;
      })
      .join("");

    document.getElementById("routing-comparison-viz").innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" aria-label="Three-Way Routing Comparison">
        <g font-size="10.5" fill="#94a3b8" font-family="Inter, sans-serif">
          <rect x="${barX}" y="4" width="10" height="10" rx="2" fill="#10b981"/><text x="${barX + 14}" y="13">Approve (${locked.approve_count})</text>
          <rect x="${barX + 105}" y="4" width="10" height="10" rx="2" fill="#f59e0b"/><text x="${barX + 119}" y="13">Human Review</text>
          <rect x="${barX + 218}" y="4" width="10" height="10" rx="2" fill="#ef4444"/><text x="${barX + 232}" y="13">Reject</text>
        </g>
        ${rowsSvg}
      </svg>`;

    const modelCardEval = reports.model_card?.evaluation_metrics || {};
    const valCls = modelCardEval.validation || {};
    const valCost = reports.cost_optimization?.recommended_policy || {};
    const rows = [
      ["ROC-AUC (threshold-free)", num(valCls.roc_auc, 4), num(overall.roc_auc, 4)],
      ["PR-AUC", num(valCls.pr_auc, 4), num(overall.pr_auc, 4)],
      ["Brier Score (lower better)", num(valCls.brier_score, 4), num(overall.brier_score, 4)],
      ["Log Loss (lower better)", num(valCls.log_loss, 4), num(overall.log_loss, 4)],
      ["Automated Coverage [0.45, 0.80]", pct(valCost.automated_coverage, 1), pct(locked.overall_coverage, 1)],
      ["Human Review Rate [0.45, 0.80]", pct(valCost.human_review_rate, 1), pct(locked.human_review_rate, 1)],
      ["Auto-Decision Accuracy", pct(valCost.auto_decision_accuracy, 2), pct(locked.auto_decision_accuracy, 2)],
      ["False Approval Rate", pct(valCost.false_approval_rate, 2), pct(locked.false_approval_rate, 2)],
      ["Hypothetical Expected Cost / App", num(valCost.expected_decision_cost, 4), num(locked.expected_decision_cost, 4)],
    ];

    document.getElementById("split-alignment-table").innerHTML = `
      <table>
        <thead><tr><th>Metric</th><th class="num">Validation (n=150)</th><th class="num">Locked Test (n=150)</th></tr></thead>
        <tbody>
          ${rows.map((r) => `<tr><td>${esc(r[0])}</td><td class="num">${esc(r[1])}</td><td class="num"><strong>${esc(r[2])}</strong></td></tr>`).join("")}
        </tbody>
      </table>`;
  }

  /* ---------- TAB 2: LIVE APPLICANT TRIAGE & SHAP ---------- */
  function buildTriageForm() {
    const containers = {
      primary: document.getElementById("fields-primary"),
      financial: document.getElementById("fields-financial"),
      demographic: document.getElementById("fields-demographic"),
    };

    Object.values(containers).forEach((el) => { el.innerHTML = ""; });

    FEATURE_SPECS.forEach((spec) => {
      const wrap = document.createElement("div");
      wrap.className = "field-group";

      const lbl = document.createElement("label");
      lbl.htmlFor = `f-${spec.name}`;
      lbl.textContent = spec.label;
      wrap.appendChild(lbl);

      if (spec.type === "select") {
        const sel = document.createElement("select");
        sel.id = `f-${spec.name}`;
        sel.name = spec.name;
        spec.options.forEach(([val, txt]) => {
          const opt = document.createElement("option");
          opt.value = val;
          opt.textContent = txt;
          sel.appendChild(opt);
        });
        wrap.appendChild(sel);
      } else {
        const inp = document.createElement("input");
        inp.type = "number";
        inp.id = `f-${spec.name}`;
        inp.name = spec.name;
        inp.min = String(spec.min);
        inp.max = String(spec.max);
        inp.step = String(spec.step);
        wrap.appendChild(inp);
      }
      containers[spec.group].appendChild(wrap);
    });

    applyPreset("borderline");

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyPreset(btn.dataset.preset);
        runTriage();
      });
    });

    document.getElementById("triage-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runTriage();
    });

    document.getElementById("run-batch-btn").addEventListener("click", runQuickBatch);
  }

  function applyPreset(presetKey) {
    const preset = PRESETS[presetKey];
    if (!preset) return;
    Object.entries(preset).forEach(([k, v]) => {
      const el = document.getElementById(`f-${k}`);
      if (el) el.value = String(v);
    });
  }

  function collectApplicantPayload() {
    const applicant = {};
    FEATURE_SPECS.forEach((spec) => {
      const el = document.getElementById(`f-${spec.name}`);
      applicant[spec.name] = spec.type === "number" ? Number(el.value) : el.value;
    });
    return applicant;
  }

  async function runTriage() {
    const btn = document.getElementById("run-triage-btn");
    btn.disabled = true;
    btn.textContent = "Scoring...";
    try {
      const applicant = collectApplicantPayload();
      const policyName = document.getElementById("triage-policy-select").value;
      const body = { applicant, policy: { policy_name: policyName } };

      const [pred, exp] = await Promise.all([
        apiPost("/predict", body),
        apiPost("/explain", { ...body, top_k: 10 }),
      ]);

      renderTriagePrediction(pred);
      renderLocalShapWaterfall("local-shap-chart", exp.top_contributions, exp.base_value);
      document.getElementById("shap-explainer-pill").textContent = exp.explainer_type;
      document.getElementById("shap-local-sub").textContent =
        `Top ${exp.top_contributions.length} feature drivers (Base log-odds = ${num(exp.base_value, 3)})`;
      document.getElementById("shap-local-disclaimer").textContent = exp.disclaimer;
    } catch (err) {
      document.getElementById("triage-decision-badge").textContent = `Error: ${err.message}`;
      document.getElementById("triage-decision-badge").className = "decision-badge badge-coral";
    } finally {
      btn.disabled = false;
      btn.textContent = "Evaluate & Explain Applicant";
    }
  }

  function renderTriagePrediction(pred) {
    const badge = document.getElementById("triage-decision-badge");
    badge.textContent = pred.decision;
    if (pred.decision === "APPROVE_RECOMMENDATION") badge.className = "decision-badge badge-emerald";
    else if (pred.decision === "REJECT_RECOMMENDATION") badge.className = "decision-badge badge-coral";
    else badge.className = "decision-badge badge-amber";

    const r = pred.thresholds_used.reject_threshold;
    const a = pred.thresholds_used.approve_threshold;
    document.getElementById("triage-threshold-note").textContent =
      `Policy '${pred.thresholds_used.policy_name}' • Reject <= ${num(r, 2)} | Approve >= ${num(a, 2)}`;

    document.getElementById("zone-reject").style.width = `${r * 100}%`;
    document.getElementById("zone-review").style.width = `${(a - r) * 100}%`;
    document.getElementById("zone-approve").style.width = `${(1 - a) * 100}%`;

    const p = Math.max(0.01, Math.min(0.99, pred.prob_good));
    document.getElementById("gauge-marker").style.left = `${(p * 100).toFixed(2)}%`;
    document.getElementById("marker-label").textContent = num(pred.prob_good, 3);
    document.getElementById("tick-reject").textContent = num(r, 2);
    document.getElementById("tick-approve").textContent = num(a, 2);

    const kpis = [
      ["P(Good Credit)", pct(pred.prob_good, 2)],
      ["P(Bad Risk)", pct(pred.prob_bad, 2)],
      ["Confidence", pct(pred.confidence, 2)],
      ["Entropy (bits)", num(pred.predictive_entropy_bits, 4)],
      ["Boundary Margin", num(pred.decision_boundary_margin, 4)],
      ["Human Review", pred.human_review_required ? "YES (Deferred)" : "NO (Automated)"],
    ];

    document.getElementById("triage-metrics-grid").innerHTML = kpis
      .map(
        ([lbl, val]) => `
      <div class="mini-kpi">
        <div class="mini-kpi-label">${esc(lbl)}</div>
        <div class="mini-kpi-val">${esc(val)}</div>
      </div>`
      )
      .join("");
  }

  function renderLocalShapWaterfall(containerId, items, baseVal) {
    if (!items || !items.length) {
      document.getElementById(containerId).innerHTML = "<p class='panel-sub'>No SHAP contributions available.</p>";
      return;
    }
    const maxAbs = Math.max(...items.map((d) => Math.abs(d.shap_value)), 0.05);
    const w = 560;
    const rowH = 26;
    const h = 24 + items.length * rowH;
    const center = 355;
    const halfW = 140;

    const rows = items
      .map((item, idx) => {
        const y = 16 + idx * rowH;
        const val = item.shap_value;
        const barLen = (Math.abs(val) / maxAbs) * halfW;
        const barX = val >= 0 ? center : center - barLen;
        const fill = val >= 0 ? "#10b981" : "#ef4444";
        const label = item.feature.length > 26 ? `${item.feature.slice(0, 24)}..` : item.feature;
        const signVal = `${val >= 0 ? "+" : ""}${val.toFixed(3)}`;
        return `
          <text x="0" y="${y + 14}" fill="#cbd5e1" font-size="11" font-family="JetBrains Mono, monospace">${esc(label)}</text>
          <rect x="${barX.toFixed(1)}" y="${y + 2}" width="${Math.max(barLen, 2).toFixed(1)}" height="14" rx="3" fill="${fill}"/>
          <text x="${val >= 0 ? (center + barLen + 6).toFixed(1) : (center - barLen - 46).toFixed(1)}" y="${y + 13}" fill="#e2e8f0" font-size="10.5" font-family="JetBrains Mono, monospace">${esc(signVal)}</text>
        `;
      })
      .join("");

    document.getElementById(containerId).innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" aria-label="Local SHAP Attribution Waterfall">
        <line x1="${center}" y1="10" x2="${center}" y2="${h - 6}" stroke="rgba(148,163,184,0.35)" stroke-dasharray="3 3"/>
        <text x="${center - 54}" y="10" fill="#64748b" font-size="10">Risk (-) | Protective (+)${baseVal !== undefined ? ` | Base ${num(baseVal, 2)}` : ""}</text>
        ${rows}
      </svg>`;
  }

  async function runQuickBatch() {
    const box = document.getElementById("batch-result-box");
    box.innerHTML = "<p class='panel-sub'>Scoring 3 archetypes...</p>";
    try {
      const policyName = document.getElementById("triage-policy-select").value;
      const resp = await apiPost("/predict/batch", {
        applicants: [PRESETS.low_risk, PRESETS.borderline, PRESETS.high_risk],
        policy: { policy_name: policyName },
      });
      const labels = ["Strong Low-Risk", "Borderline Gray-Zone", "High-Risk Profile"];
      const s = resp.summary;
      box.innerHTML = `
        <div class="panel-sub">
          Batch Total: <strong>${s.total}</strong> |
          Approve: <strong class="txt-emerald">${s.approve_count}</strong> |
          Human Review: <strong class="txt-amber">${s.human_review_count}</strong> (${pct(s.human_review_rate, 1)}) |
          Reject: <strong class="txt-coral">${s.reject_count}</strong>
        </div>
        <div class="batch-list">
          ${resp.predictions
            .map(
              (p, i) => `
            <div class="batch-item">
              <div><strong>${esc(labels[i])}</strong></div>
              <div>P(good): <code>${num(p.prob_good, 3)}</code></div>
              <div style="margin-top:4px">${esc(p.decision)}</div>
            </div>`
            )
            .join("")}
        </div>`;
    } catch (err) {
      box.innerHTML = `<p class="warn-text">Batch error: ${esc(err.message)}</p>`;
    }
  }

  /* ---------- TAB 3: POLICY & COST SIMULATOR ---------- */
  function initSimulatorControls() {
    const sliders = [
      ["sim-reject", "val-sim-reject", (v) => Number(v).toFixed(2)],
      ["sim-approve", "val-sim-approve", (v) => Number(v).toFixed(2)],
      ["sim-capacity", "val-sim-capacity", (v) => `${Math.round(Number(v) * 100)}%`],
    ];
    sliders.forEach(([id, outId, fmt]) => {
      const inp = document.getElementById(id);
      const out = document.getElementById(outId);
      inp.addEventListener("input", () => {
        out.textContent = fmt(inp.value);
      });
    });

    document.getElementById("run-sim-btn").addEventListener("click", runSimulation);
  }

  async function runSimulation() {
    const payload = {
      split: document.getElementById("sim-split").value,
      reject_threshold: Number(document.getElementById("sim-reject").value),
      approve_threshold: Number(document.getElementById("sim-approve").value),
      max_review_rate: Number(document.getElementById("sim-capacity").value),
      false_positive_cost: Number(document.getElementById("sim-fp-cost").value),
      false_negative_cost: Number(document.getElementById("sim-fn-cost").value),
      human_review_cost: Number(document.getElementById("sim-rev-cost").value),
      automated_decision_cost: Number(document.getElementById("sim-auto-cost").value),
    };

    try {
      const res = await apiPost("/decision-policy/evaluate", payload);
      const capBadge = document.getElementById("sim-capacity-badge");
      capBadge.textContent = res.meets_capacity_constraint ? "Within Capacity" : "Exceeds Review Cap";
      capBadge.className = `badge ${res.meets_capacity_constraint ? "badge-emerald" : "badge-coral"}`;

      document.getElementById("sim-result-sub").textContent =
        `Split: ${res.split} (n=${res.total_count}) • Band [${num(res.reject_threshold, 2)}, ${num(res.approve_threshold, 2)}]`;

      const kpis = [
        ["Auto Accuracy", pct(res.auto_decision_accuracy, 2)],
        ["Coverage", pct(res.overall_coverage, 1)],
        ["Review Rate", pct(res.human_review_rate, 1)],
        ["False Approval Rate", pct(res.false_approval_rate, 2)],
        ["Expected Cost / App", num(res.expected_decision_cost, 4)],
        ["Total Expected Cost", num(res.total_expected_cost, 2)],
      ];

      document.getElementById("sim-kpis").innerHTML = kpis
        .map(
          ([l, v]) => `
        <div class="mini-kpi">
          <div class="mini-kpi-label">${esc(l)}</div>
          <div class="mini-kpi-val">${esc(v)}</div>
        </div>`
        )
        .join("");

      const total = res.total_count || 150;
      const w = 500;
      const bw = 460;
      const appW = (res.approve_count / total) * bw;
      const revW = (res.human_review_count / total) * bw;
      const rejW = (res.reject_count / total) * bw;

      document.getElementById("sim-breakdown-chart").innerHTML = `
        <svg viewBox="0 0 ${w} 76" aria-label="Simulated Routing Counts">
          <text x="10" y="16" fill="#94a3b8" font-size="11.5">Approve (${res.approve_count}) | Human Review (${res.human_review_count}) | Reject (${res.reject_count})</text>
          <rect x="10" y="28" width="${appW.toFixed(1)}" height="24" rx="4" fill="#10b981"/>
          <rect x="${(10 + appW).toFixed(1)}" y="28" width="${revW.toFixed(1)}" height="24" fill="#f59e0b"/>
          <rect x="${(10 + appW + revW).toFixed(1)}" y="28" width="${rejW.toFixed(1)}" height="24" rx="4" fill="#ef4444"/>
          <text x="10" y="68" fill="#64748b" font-size="10.5" font-family="JetBrains Mono, monospace">Precision ${pct(res.auto_decision_precision, 1)} • Recall ${pct(res.auto_decision_recall, 1)} • Error Rate ${pct(res.error_rate, 1)}</text>
        </svg>`;

      document.getElementById("sim-disclaimer").textContent = res.disclaimer;
    } catch (err) {
      document.getElementById("sim-disclaimer").textContent = `Simulation error: ${err.message}`;
    }
  }

  function renderPolicyTables() {
    const reports = state.metrics?.reports || {};
    const named = reports.cost_optimization?.named_policy_comparison || [];
    const abstention = reports.abstention?.policies || [];
    const errByPolicy = Object.fromEntries(abstention.map((a) => [a.policy_name, a]));

    document.getElementById("named-policies-table").innerHTML = `
      <table>
        <thead><tr><th>Policy</th><th>Band</th><th class="num">Coverage</th><th class="num">Review</th><th class="num">Auto Acc</th><th class="num">FA Rate</th><th class="num">Exp Cost</th></tr></thead>
        <tbody>
          ${named
            .map((p) => {
              const ex = errByPolicy[p.policy_name] || {};
              return `
              <tr>
                <td><code>${esc(p.policy_name)}</code></td>
                <td>[${num(p.reject_threshold, 2)}, ${num(p.approve_threshold, 2)}]</td>
                <td class="num">${pct(p.overall_coverage, 1)}</td>
                <td class="num">${pct(p.human_review_rate, 1)}</td>
                <td class="num">${pct(p.auto_decision_accuracy, 2)}</td>
                <td class="num">${pct(ex.false_approval_rate, 2)}</td>
                <td class="num"><strong>${num(p.expected_decision_cost, 4)}</strong></td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

    const cap = reports.cost_optimization?.capacity_sensitivity || [];
    document.getElementById("capacity-sensitivity-table").innerHTML = `
      <table>
        <thead><tr><th class="num">Max Cap</th><th>Optimal Band</th><th class="num">Review Rate</th><th class="num">Coverage</th><th class="num">Auto Acc</th><th class="num">Exp Cost</th></tr></thead>
        <tbody>
          ${cap
            .map(
              (c) => `
            <tr class="${c.max_review_rate === 0.4 ? "highlight-row" : ""}">
              <td class="num">${pct(c.max_review_rate, 0)}</td>
              <td>[${num(c.recommended_reject_threshold, 2)}, ${num(c.recommended_approve_threshold, 2)}]</td>
              <td class="num">${pct(c.human_review_rate, 1)}</td>
              <td class="num">${pct(c.automated_coverage, 1)}</td>
              <td class="num">${pct(c.auto_decision_accuracy, 2)}</td>
              <td class="num"><strong>${num(c.expected_decision_cost, 4)}</strong></td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  /* ---------- TAB 4: MODELS & CALIBRATION ---------- */
  function renderModelsAndCalibration() {
    const reports = state.metrics?.reports || {};
    const tunedModels = reports.model_comparison_tuned?.models || [];
    const calResults = reports.calibration?.results || [];
    const eceSens = reports.calibration?.ece_binning_sensitivity || [];

    function drawModelBars() {
      const metricKey = document.getElementById("model-metric-select").value;
      const lowerBetter = metricKey === "val_brier_score";
      const sorted = [...tunedModels].sort((a, b) =>
        lowerBetter ? a[metricKey] - b[metricKey] : b[metricKey] - a[metricKey]
      );
      const maxVal = Math.max(...sorted.map((m) => m[metricKey]), 0.1);
      const w = 540;
      const rowH = 38;
      const h = 16 + sorted.length * rowH;

      const bars = sorted
        .map((m, idx) => {
          const y = 10 + idx * rowH;
          const bw = (m[metricKey] / maxVal) * 280;
          const isWinner = m.model_name === "logistic_regression";
          const fill = isWinner ? "#38bdf8" : "#64748b";
          return `
            <text x="0" y="${y + 17}" fill="${isWinner ? "#f8fafc" : "#cbd5e1"}" font-size="11.5" font-family="JetBrains Mono, monospace">${esc(m.model_name)}</text>
            <rect x="180" y="${y + 4}" width="${bw.toFixed(1)}" height="18" rx="4" fill="${fill}"/>
            <text x="${(188 + bw).toFixed(1)}" y="${y + 17}" fill="#e2e8f0" font-size="11.5" font-family="JetBrains Mono, monospace">${num(m[metricKey], 4)}</text>
          `;
        })
        .join("");

      document.getElementById("model-bar-chart").innerHTML =
        `<svg viewBox="0 0 ${w} ${h}" aria-label="Model Comparison Bar Chart">${bars}</svg>`;
    }

    function drawReliabilityDiagram() {
      const method = document.getElementById("cal-method-select").value;
      const bins = reports.calibration?.calibration_bins?.[method] || [];
      const padL = 46;
      const padB = 34;
      const padT = 16;
      const padR = 20;
      const size = 250;
      const svgW = padL + size + padR;
      const svgH = padT + size + padB;

      const pts = bins
        .filter((b) => b.count > 0 && b.mean_predicted_prob !== null && b.observed_positive_freq !== null)
        .map((b) => ({
          x: padL + b.mean_predicted_prob * size,
          y: padT + (1 - b.observed_positive_freq) * size,
          cnt: b.count,
        }));

      const poly = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      const circles = pts
        .map(
          (p) =>
            `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${Math.min(9, 3 + Math.sqrt(p.cnt) * 0.8).toFixed(1)}" fill="#38bdf8" stroke="#0f172a" stroke-width="1.5"/>`
        )
        .join("");

      document.getElementById("reliability-chart").innerHTML = `
        <svg viewBox="0 0 ${svgW} ${svgH}" style="max-width:390px;margin:0 auto" aria-label="Calibration Reliability Diagram">
          <rect x="${padL}" y="${padT}" width="${size}" height="${size}" fill="rgba(148,163,184,0.04)" stroke="rgba(148,163,184,0.2)"/>
          <line x1="${padL}" y1="${padT + size}" x2="${padL + size}" y2="${padT}" stroke="#64748b" stroke-dasharray="5 4"/>
          ${pts.length > 1 ? `<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="${poly}"/>` : ""}
          ${circles}
          <text x="${padL + size / 2 - 58}" y="${svgH - 8}" fill="#94a3b8" font-size="11">Mean Predicted P(good)</text>
          <text x="12" y="${padT + size / 2 + 40}" fill="#94a3b8" font-size="11" transform="rotate(-90 12 ${padT + size / 2 + 40})">Observed Good Rate</text>
          <text x="${padL + 6}" y="${padT + 16}" fill="#64748b" font-size="10">Dashed = Perfect Calibration</text>
        </svg>`;
    }

    document.getElementById("model-metric-select").addEventListener("change", drawModelBars);
    document.getElementById("cal-method-select").addEventListener("change", drawReliabilityDiagram);
    drawModelBars();
    drawReliabilityDiagram();

    document.getElementById("models-leaderboard-table").innerHTML = `
      <table>
        <thead><tr><th>Model</th><th class="num">CV ROC-AUC</th><th class="num">Val ROC-AUC</th><th class="num">Delta vs Base</th><th class="num">Val PR-AUC</th><th class="num">Val F1</th><th class="num">Val Brier</th><th class="num">Log Loss</th><th class="num">Time</th></tr></thead>
        <tbody>
          ${tunedModels
            .map(
              (m) => `
            <tr class="${m.model_name === "logistic_regression" ? "highlight-row" : ""}">
              <td><code>${esc(m.model_name)}</code></td>
              <td class="num">${num(m.cv_best_roc_auc, 4)}</td>
              <td class="num"><strong>${num(m.val_roc_auc, 4)}</strong></td>
              <td class="num">${m.delta_val_roc_auc >= 0 ? "+" : ""}${num(m.delta_val_roc_auc, 4)}</td>
              <td class="num">${num(m.val_pr_auc, 4)}</td>
              <td class="num">${num(m.val_f1_score, 4)}</td>
              <td class="num">${num(m.val_brier_score, 4)}</td>
              <td class="num">${num(m.val_log_loss, 4)}</td>
              <td class="num">${num(m.fit_time_seconds, 2)}s</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    document.getElementById("calibration-summary-table").innerHTML = `
      <table>
        <thead><tr><th>Method</th><th class="num">Brier</th><th class="num">Log Loss</th><th class="num">ECE (10u)</th><th class="num">MCE</th><th class="num">ROC-AUC</th></tr></thead>
        <tbody>
          ${calResults
            .map(
              (c) => `
            <tr class="${c.method === "uncalibrated" ? "highlight-row" : ""}">
              <td><code>${esc(c.method)}</code></td>
              <td class="num"><strong>${num(c.val_brier_score, 4)}</strong></td>
              <td class="num">${num(c.val_log_loss, 4)}</td>
              <td class="num">${num(c.val_ece, 4)}</td>
              <td class="num">${num(c.val_mce, 4)}</td>
              <td class="num">${num(c.val_roc_auc, 4)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    document.getElementById("ece-sensitivity-table").innerHTML = `
      <table>
        <thead><tr><th class="num">Bins</th><th>Strategy</th><th class="num">Non-Empty</th><th class="num">ECE</th><th class="num">MCE</th></tr></thead>
        <tbody>
          ${eceSens
            .map(
              (e) => `
            <tr>
              <td class="num">${e.n_bins_requested}</td>
              <td><code>${esc(e.strategy)}</code></td>
              <td class="num">${e.non_empty_bins}</td>
              <td class="num">${num(e.ece, 4)}</td>
              <td class="num">${num(e.mce, 4)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  /* ---------- TAB 5: SHAP & FAIRNESS ---------- */
  function renderExplainabilityAndFairness() {
    const reports = state.metrics?.reports || {};
    const shap = reports.shap || {};
    const top15 = shap.top_15_global_features || [];

    if (top15.length) {
      const maxAbs = Math.max(...top15.map((d) => d.mean_abs_shap), 0.1);
      const w = 540;
      const rowH = 25;
      const h = 14 + top15.length * rowH;
      const rows = top15
        .map((d, idx) => {
          const y = 10 + idx * rowH;
          const bw = (d.mean_abs_shap / maxAbs) * 260;
          const feat = d.feature.length > 26 ? `${d.feature.slice(0, 24)}..` : d.feature;
          return `
            <text x="0" y="${y + 14}" fill="#cbd5e1" font-size="11" font-family="JetBrains Mono, monospace">${d.rank}. ${esc(feat)}</text>
            <rect x="200" y="${y + 3}" width="${bw.toFixed(1)}" height="14" rx="3" fill="#818cf8"/>
            <text x="${(208 + bw).toFixed(1)}" y="${y + 14}" fill="#e2e8f0" font-size="11" font-family="JetBrains Mono, monospace">${num(d.mean_abs_shap, 4)}</text>
          `;
        })
        .join("");
      document.getElementById("global-shap-chart").innerHTML = `<svg viewBox="0 0 ${w} ${h}">${rows}</svg>`;
    }

    const localEx = shap.local_example || {};
    renderLocalShapWaterfall("boundary-shap-chart", localEx.top_contributions || [], localEx.base_value);

    const fairness = reports.fairness || {};
    const disp = fairness.attribute_disparities || [];
    document.getElementById("fairness-disparity-cards").innerHTML = disp
      .map(
        (d) => `
      <div class="disparity-card">
        <h4>${esc(d.attribute)}</h4>
        <div class="disparity-metrics">
          <span>DP Diff: <strong>${num(d.demographic_parity_difference, 4)}</strong></span>
          <span>EO Diff: <strong>${num(d.equalized_odds_difference, 4)}</strong></span>
        </div>
        <p class="warn-text">${esc(d.uncertainty_warning || "All subgroups meet min sample threshold.")}</p>
      </div>`
      )
      .join("");

    const subgroups = fairness.subgroup_metrics || [];
    document.getElementById("fairness-subgroup-table").innerHTML = `
      <table>
        <thead><tr><th>Attribute</th><th>Subgroup</th><th class="num">n</th><th class="num">Sel Rate</th><th class="num">FPR</th><th class="num">FNR</th><th class="num">Brier</th><th class="num">Review Rate</th><th class="num">Auto Acc</th></tr></thead>
        <tbody>
          ${subgroups
            .map(
              (s) => `
            <tr>
              <td><code>${esc(s.attribute)}</code></td>
              <td>${esc(s.group)} (${esc(s.group_label)}) ${s.low_sample_warning ? '<span class="badge badge-amber">LOW N</span>' : ""}</td>
              <td class="num">${s.sample_size}</td>
              <td class="num">${num(s.selection_rate, 3)}</td>
              <td class="num">${num(s.false_positive_rate, 3)}</td>
              <td class="num">${num(s.false_negative_rate, 3)}</td>
              <td class="num">${num(s.brier_score, 3)}</td>
              <td class="num">${pct(s.human_review_rate, 1)}</td>
              <td class="num"><strong>${num(s.auto_decision_accuracy, 4)}</strong></td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  /* ---------- TAB 6: DATA & DRIFT TELEMETRY ---------- */
  function renderDataAndDrift() {
    const reports = state.metrics?.reports || {};
    const drift = reports.drift || {};
    const eda = reports.eda_summary || {};
    const numStats = eda.numerical_stats || {};

    const badge = document.getElementById("drift-status-badge");
    badge.textContent = `Dataset Drift: ${drift.dataset_drift_detected ? "DETECTED" : "False"}`;
    badge.className = `badge ${drift.dataset_drift_detected ? "badge-coral" : "badge-emerald"}`;

    const kpis = [
      { label: "Reference / Batch Rows", value: `${drift.reference_rows ?? "--"} / ${drift.current_rows ?? "--"}`, delta: `Batch: ${drift.batch_name || "--"}`, cls: "cyan" },
      { label: "Drifted Columns Share", value: `${drift.n_drifted_features ?? 0} / 21`, delta: `${pct(drift.drift_share, 1)} (< 50% threshold)`, cls: "" },
      { label: "Prediction KS Drift p-value", value: num(drift.prediction_drift_p_value, 4), delta: `KS = ${num(drift.prediction_drift_ks_stat, 4)} (No Drift)`, cls: "" },
      { label: "Batch Review Rate", value: pct(drift.current_human_review_rate, 1), delta: `Missing: ${drift.data_quality?.missing_values_total ?? 0} • Dupes: ${drift.data_quality?.duplicate_feature_rows ?? 0}`, cls: "warn" },
    ];
    document.getElementById("drift-kpis").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${esc(k.label)}</div>
        <div class="kpi-value">${esc(k.value)}</div>
        <div class="kpi-delta ${esc(k.cls)}">${esc(k.delta)}</div>
      </div>`
      )
      .join("");

    const colDrift = drift.feature_drift || [];
    document.getElementById("drift-table").innerHTML = `
      <table>
        <thead><tr><th>Column</th><th>Test Method</th><th class="num">p-value</th><th class="num">Alpha</th><th>Status</th></tr></thead>
        <tbody>
          ${colDrift
            .map(
              (c) => `
            <tr>
              <td><code>${esc(c.column)}</code></td>
              <td>${esc(c.method)}</td>
              <td class="num">${num(c.score, 4)}</td>
              <td class="num">${num(c.threshold, 2)}</td>
              <td><span class="badge ${c.drift_detected ? "badge-amber" : "badge-emerald"}">${c.drift_detected ? "Drift" : "Stable"}</span></td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    const numRows = Object.entries(numStats);
    document.getElementById("eda-stats-table").innerHTML = `
      <table>
        <thead><tr><th>Numerical Feature</th><th class="num">Mean</th><th class="num">Median</th><th class="num">Std</th><th class="num">Min–Max</th><th class="num">Skew</th></tr></thead>
        <tbody>
          ${numRows
            .map(
              ([name, s]) => `
            <tr>
              <td><code>${esc(name)}</code></td>
              <td class="num">${num(s.mean, 2)}</td>
              <td class="num">${num(s.median, 1)}</td>
              <td class="num">${num(s.std, 2)}</td>
              <td class="num">${num(s.min, 0)}–${num(s.max, 0)}</td>
              <td class="num">${num(s.skewness, 2)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  /* ---------- TAB 7: FIGURE GALLERY & MODEL CARD ---------- */
  function renderGalleryAndModelCard() {
    const grid = document.getElementById("figure-gallery-grid");
    const modal = document.getElementById("lightbox-modal");
    const modalImg = document.getElementById("lightbox-img");
    const modalTitle = document.getElementById("lightbox-title");

    function paintGallery() {
      const items =
        state.galleryCategory === "all"
          ? GALLERY_FIGURES
          : GALLERY_FIGURES.filter((f) => f.cat === state.galleryCategory);

      grid.innerHTML = items
        .map(
          (f) => `
        <div class="fig-card" data-src="${esc(f.src)}" data-title="${esc(f.title)}">
          <img src="${esc(f.src)}" alt="${esc(f.title)}" loading="lazy" />
          <div class="fig-card-body">
            <span class="fig-card-title">${esc(f.title)}</span>
            <span class="badge badge-cyan">${esc(f.cat)}</span>
          </div>
        </div>`
        )
        .join("");

      grid.querySelectorAll(".fig-card").forEach((card) => {
        card.addEventListener("click", () => {
          modalImg.src = card.dataset.src;
          modalTitle.textContent = card.dataset.title;
          modal.classList.add("open");
          modal.setAttribute("aria-hidden", "false");
        });
      });
    }

    document.querySelectorAll("#gallery-filters .chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.galleryCategory = btn.dataset.cat;
        document.querySelectorAll("#gallery-filters .chip-btn").forEach((b) =>
          b.classList.toggle("active", b.dataset.cat === state.galleryCategory)
        );
        paintGallery();
      });
    });

    const closeModal = () => {
      modal.classList.remove("open");
      modal.setAttribute("aria-hidden", "true");
    };
    document.getElementById("lightbox-close-btn").addEventListener("click", closeModal);
    document.getElementById("lightbox-close-bg").addEventListener("click", closeModal);

    paintGallery();

    const card = state.metrics?.reports?.model_card || {};
    const md = card.model_details || {};
    const prov = card.dataset_provenance || {};
    const lims = card.known_limitations || [];

    document.getElementById("model-card-meta").textContent =
      `${card.project_name || "Underwriting Decision Safety Platform"} • Version ${card.model_version || "0.1.0"} • Model Card ${card.model_card_version || "1.0.0"}`;

    document.getElementById("model-card-body").innerHTML = `
      <div>
        <h4>Model Identity &amp; Dataset Provenance</h4>
        <ul class="lim-list">
          <li><strong>Selected Classifier:</strong> <code>${esc(md.selected_model)}</code> (${esc(md.calibration_method)})</li>
          <li><strong>Hyperparameters:</strong> <code>${esc(JSON.stringify(md.hyperparameters || {}))}</code></li>
          <li><strong>Dataset:</strong> ${esc(prov.title)} (${esc(prov.license)}) — 1,000 rows, 20 raw -&gt; 66 transformed features</li>
          <li><strong>Raw File SHA-256:</strong> <code>${esc(String(prov.raw_file_sha256 || "").slice(0, 20))}...</code></li>
          <li><strong>Intended Use:</strong> ${esc(prov.intended_use)}</li>
        </ul>
      </div>
      <div>
        <h4>Known Limitations &amp; Responsible-Use Safeguards</h4>
        <ul class="lim-list">
          ${lims.slice(0, 9).map((l) => `<li>${esc(l)}</li>`).join("")}
        </ul>
      </div>`;
  }

  /* ---------- BOOTSTRAP ---------- */
  async function init() {
    initTabs();
    buildTriageForm();
    initSimulatorControls();

    try {
      const [health, modelInfo, metrics] = await Promise.all([
        apiGet("/health"),
        apiGet("/model-info"),
        apiGet("/metrics"),
      ]);
      state.health = health;
      state.modelInfo = modelInfo;
      state.metrics = metrics;

      renderHeaderTelemetry();
      renderOverview();
      renderPolicyTables();
      renderModelsAndCalibration();
      renderExplainabilityAndFairness();
      renderDataAndDrift();
      renderGalleryAndModelCard();

      // Run initial live interactive sections against FastAPI
      await Promise.all([runTriage(), runSimulation()]);
    } catch (err) {
      document.getElementById("status-dot").className = "pulse-dot offline";
      document.getElementById("status-text").textContent = "Backend Error";
      document.getElementById("status-meta").textContent = err.message;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
