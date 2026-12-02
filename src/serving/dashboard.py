"""
Cockpit Ejecutivo e Interactivo de Pricing Causal y Optimización de LTV
(`src/serving/dashboard.py`).

Proporciona dos modos de visualización:
1. **Aplicación Interactiva Streamlit** (`streamlit run src/serving/dashboard.py`):
   Conecta con `models/bayesian_pricing_artifacts.joblib` y los reportes en `reports/`.
2. **Dashboard Ejecutivo HTML5 Autónomo** (`python -m src.serving.dashboard --export-html`):
   Exporta `reports/telco_causal_pricing_dashboard.html` (servido en `GET /dashboard`
   de FastAPI) con gráficos Plotly.js y simulador contrafactual en navegador.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.train_pipeline import run_pipeline

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACT_PATH = MODELS_DIR / "bayesian_pricing_artifacts.joblib"
DASHBOARD_HTML_PATH = REPORTS_DIR / "telco_causal_pricing_dashboard.html"


def _ensure_artifacts_loaded() -> Dict[str, Any]:
    if not ARTIFACT_PATH.exists() or not (REPORTS_DIR / "ltv_optimization_summary.csv").exists():
        run_pipeline(draws=1000, tune=800, max_portfolio_churn=0.045)
    bundle = joblib.load(ARTIFACT_PATH)
    opt_df = pd.read_csv(REPORTS_DIR / "ltv_optimization_summary.csv")
    cate_df = pd.read_csv(REPORTS_DIR / "cate_iv_curve.csv")
    diag_df = pd.read_csv(REPORTS_DIR / "pymc_diagnostics.csv")

    sens_path = REPORTS_DIR / "sensitivity_analysis_report.json"
    if not sens_path.exists():
        from src.analysis.sensitivity_analysis import run_sensitivity_suite
        sens_rep = run_sensitivity_suite()
    else:
        sens_rep = json.loads(sens_path.read_text(encoding="utf-8"))

    txt_path = REPORTS_DIR / "textual_analysis_report.json"
    if not txt_path.exists():
        from odysseus_nlp.textual_corpus_analysis import run_textual_corpus_analysis
        txt_rep = run_textual_corpus_analysis()
    else:
        txt_rep = json.loads(txt_path.read_text(encoding="utf-8"))

    nlp_bench_path = REPORTS_DIR / "sklearn_nlp_benchmark.json"
    if not nlp_bench_path.exists():
        from odysseus_nlp.sklearn_nlp_baseline import run_sklearn_nlp_benchmark
        nlp_bench = run_sklearn_nlp_benchmark(export_json=True)
    else:
        nlp_bench = json.loads(nlp_bench_path.read_text(encoding="utf-8"))

    dec_path = REPORTS_DIR / "intelligent_decisions_portfolio.csv"
    if not dec_path.exists():
        from src.optimization.decision_artifact import TelcoIntelligentDecisionArtifact
        TelcoIntelligentDecisionArtifact().decide_portfolio(export_csv=True)
    dec_df = pd.read_csv(dec_path)

    return {
        "bundle": bundle,
        "opt_df": opt_df,
        "cate_df": cate_df,
        "diag_df": diag_df,
        "sens_rep": sens_rep,
        "txt_rep": txt_rep,
        "nlp_bench": nlp_bench,
        "dec_df": dec_df,
    }


def generate_standalone_html_dashboard(
    output_path: Path = DASHBOARD_HTML_PATH,
) -> Path:
    """Genera el Dashboard Ejecutivo HTML5 autónomo con Plotly.js y Simulador Contrafactual."""
    data = _ensure_artifacts_loaded()
    bundle = data["bundle"]
    opt_df: pd.DataFrame = data["opt_df"]
    cate_df: pd.DataFrame = data["cate_df"]
    diag_df: pd.DataFrame = data["diag_df"]
    sens_rep: Dict[str, Any] = data["sens_rep"]
    txt_rep: Dict[str, Any] = data["txt_rep"]
    nlp_bench: Dict[str, Any] = data["nlp_bench"]
    dec_df: pd.DataFrame = data["dec_df"]

    dec_agg = (
        dec_df.groupby("recommended_action_id")
        .agg(customers=("customer_id", "count"), net_gain=("net_ltv_gain_eur", "sum"), avg_churn=("expected_monthly_churn_pct", "mean"))
        .reset_index()
        .round(2)
    )
    tier_risk_agg = (
        dec_df.groupby("sensitivity_tier")
        .agg(
            mean_gain=("net_ltv_gain_eur", "mean"),
            mean_p05=("ltv_gain_p05_eur", "mean") if "ltv_gain_p05_eur" in dec_df.columns else ("net_ltv_gain_eur", "mean"),
            mean_p95=("ltv_gain_p95_eur", "mean") if "ltv_gain_p95_eur" in dec_df.columns else ("net_ltv_gain_eur", "mean"),
            customers=("customer_id", "count"),
        )
        .reset_index()
        .round(2)
    )
    dec_base_tot = float(dec_df["baseline_ltv_12m_eur"].sum())
    dec_opt_tot = float(dec_df["expected_net_ltv_12m_eur"].sum())
    dec_uplift_pct = ((dec_opt_tot / max(1e-6, dec_base_tot)) - 1.0) * 100.0
    dec_net_gain = dec_opt_tot - dec_base_tot

    tot_base = float((opt_df["n_customers"] * opt_df["baseline_ltv"]).sum())
    tot_opt = float((opt_df["n_customers"] * opt_df["optimal_ltv"]).sum())
    uplift_pct = ((tot_opt / max(1e-6, tot_base)) - 1.0) * 100.0
    f_stat = bundle["dml_summary"]["first_stage_f_statistic"]

    bayes_post = bundle["bayes_summary"]["segment_posteriors"]
    hyper = bundle["bayes_summary"]["global_hyperprior"]

    html_content = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Odysseus Telco Causal Pricing &amp; LTV Optimization Cockpit</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    :root {{
      --bg: #0b1120; --card: #111827; --border: #1e293b;
      --text: #f8fafc; --muted: #94a3b8; --teal: #14b8a6;
      --blue: #3b82f6; --purple: #8b5cf6; --amber: #f59e0b; --red: #ef4444; --green: #10b981;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 24px; line-height: 1.5; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; padding: 20px 24px; background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%); border: 1px solid #312e81; border-radius: 14px; margin-bottom: 24px; }}
    .header h1 {{ font-size: 1.45rem; font-weight: 700; color: #fff; }}
    .header p {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
    .badge {{ padding: 6px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; background: rgba(20, 184, 166, 0.15); border: 1px solid var(--teal); color: #5eead4; margin-left: 6px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .kpi-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }}
    .kpi-label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 1.7rem; font-weight: 700; margin-top: 6px; color: #fff; }}
    .kpi-sub {{ font-size: 0.78rem; color: var(--teal); margin-top: 4px; }}
    .tabs {{ display: flex; gap: 10px; margin-bottom: 20px; border-bottom: 1px solid var(--border); padding-bottom: 12px; flex-wrap: wrap; }}
    .tab-btn {{ background: var(--card); color: var(--muted); border: 1px solid var(--border); padding: 10px 18px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem; }}
    .tab-btn.active {{ background: var(--teal); color: #042f2e; border-color: var(--teal); }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 20px; margin-bottom: 20px; }}
    .panel-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }}
    .panel-card h3 {{ font-size: 1.05rem; margin-bottom: 14px; color: #e2e8f0; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
    .form-group {{ margin-bottom: 14px; }}
    .form-group label {{ display: block; font-size: 0.84rem; color: var(--muted); margin-bottom: 6px; }}
    .form-control {{ width: 100%; padding: 10px 12px; background: #0f172a; border: 1px solid #334155; color: #fff; border-radius: 8px; font-size: 0.9rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); background: #0f172a; }}
    code {{ background: #0f172a; padding: 3px 6px; border-radius: 4px; color: #38bdf8; font-size: 0.8rem; }}
    .pill {{ display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }}
    .pill-green {{ background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; }}
    .pill-amber {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #f59e0b; }}
    .pill-red {{ background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>📡 Odysseus Telco Causal Pricing &amp; LTV Optimization Cockpit</h1>
      <p>Lead Architect: <strong>Guillén Concepción</strong> (Senior Data Scientist &amp; MLOps Engineer) • Artifact: <code>bayesian_pricing_artifacts.joblib</code></p>
    </div>
    <div>
      <span class="badge">Uplift LTV 12m: +{uplift_pct:.2f}%</span>
      <span class="badge">DML-IV F-stat: {f_stat:,.1f}</span>
      <span class="badge">Odysseus Local ABSA</span>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">LTV Portafolio Baseline (12m)</div>
      <div class="kpi-value">${tot_base:,.0f}</div>
      <div class="kpi-sub">Cohorte: {int(opt_df['n_customers'].sum()):,} suscriptores</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">LTV Portafolio Optimizado</div>
      <div class="kpi-value">${tot_opt:,.0f}</div>
      <div class="kpi-sub">+{uplift_pct:.2f}% Ganancia Neta (+${tot_opt - tot_base:,.0f})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Instrumento Exógeno (DML-IV)</div>
      <div class="kpi-value">F = {f_stat:,.1f}</div>
      <div class="kpi-sub">ATE Causal: {bundle['dml_summary']['ate_dml_iv_causal']} (F &gt; 10)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Corpus Textual ABSA</div>
      <div class="kpi-value">{txt_rep['corpus_overview']['total_tickets']:,} Tickets</div>
      <div class="kpi-sub">{txt_rep['corpus_overview']['global_mentions_price_pct']}% mención precio • {txt_rep['corpus_overview']['global_competitor_threat_pct']}% portabilidad</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Artefacto Prescriptivo (HITL)</div>
      <div class="kpi-value">+{dec_uplift_pct:.2f}% Neto</div>
      <div class="kpi-sub">+{dec_net_gain:,.0f} € • {int(dec_df['escalation_required'].sum()) if 'escalation_required' in dec_df.columns else 0} alertas guardrail</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Benchmark NLP (Sklearn vs ABSA)</div>
      <div class="kpi-value">F1 = {nlp_bench['sklearn_topic_classifier']['oof_macro_f1']:.2f}</div>
      <div class="kpi-sub">Churn Texto AUC: {nlp_bench['sklearn_churn_from_text_only']['oof_roc_auc']:.3f} • Ridge ρ: {nlp_bench['psi_estimation_comparison']['sklearn_tfidf_ridge']['spearman_rho_vs_latent']:.3f}</div>
    </div>
  </div>

  <div style="display:flex; flex-wrap:wrap; gap:8px; margin-bottom:18px;">
    <span class="badge">Python 3.13</span>
    <span class="badge">PyMC / Hierarchical Bayes</span>
    <span class="badge">DoubleML-IV + GroupKFold</span>
    <span class="badge">SciPy SLSQP</span>
    <span class="badge">Odysseus NLP (Ollama + ChromaDB)</span>
    <span class="badge">Scikit-learn TF-IDF</span>
    <span class="badge">Feast + Redis</span>
    <span class="badge">FastAPI + Streamlit + Plotly.js</span>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('tab-sim', this)">🎯 1. Simulador Contrafactual &amp; PSI</button>
    <button class="tab-btn" onclick="switchTab('tab-causal', this)">🧬 2. Curva Causal CATE vs. PSI</button>
    <button class="tab-btn" onclick="switchTab('tab-opt', this)">💰 3. Optimización LTV &amp; Tornado</button>
    <button class="tab-btn" onclick="switchTab('tab-txt', this)">📝 4. Análisis Textual ABSA</button>
    <button class="tab-btn" onclick="switchTab('tab-nlp', this)">🧠 5. Benchmark NLP &amp; Decisiones</button>
  </div>

  <div id="tab-sim" class="tab-panel active">
    <div class="grid-2">
      <div class="panel-card">
        <h3>🎛️ Simulador de Decisión Tarifaria en Tiempo Real</h3>
        <div class="form-group">
          <label>Plan de Telecomunicaciones</label>
          <select id="sim-plan" class="form-control" onchange="runPricingSim()">
            {"".join(f"<option value='{s}'>{s} (Base: {v['base_reference_price_eur']} €)</option>" for s, v in bayes_post.items())}
          </select>
        </div>
        <div class="form-group">
          <label>Tarifa Propuesta (€): <strong id="p-lbl">54.00 €</strong></label>
          <input type="range" id="sim-price" class="form-control" min="20" max="125" step="0.5" value="54" oninput="document.getElementById('p-lbl').innerText=this.value+' €'; runPricingSim();" />
        </div>
        <div class="form-group">
          <label>Sensibilidad al Precio NLP (PSI_it): <strong id="psi-lbl">0.20</strong></label>
          <input type="range" id="sim-psi" class="form-control" min="0.00" max="1.00" step="0.05" value="0.20" oninput="document.getElementById('psi-lbl').innerText=parseFloat(this.value).toFixed(2); runPricingSim();" />
        </div>
      </div>
      <div class="panel-card">
        <h3>📈 Predicción Causal de Retención y LTV a 12 Meses</h3>
        <div id="sim-out"></div>
        <div id="sim-gauge" style="height: 230px;"></div>
      </div>
    </div>
  </div>

  <div id="tab-causal" class="tab-panel">
    <div class="grid-2">
      <div class="panel-card">
        <h3>📉 Curva Heterogénea DML-IV: CATE vs. Índice PSI (IC 95%)</h3>
        <div id="cate-chart" style="height: 340px;"></div>
      </div>
      <div class="panel-card">
        <h3>🔬 Posteriors Bayesianos Jerárquicos por Plan</h3>
        <table>
          <thead><tr><th>Parámetro</th><th>Media Posterior</th><th>SD</th><th>IC 95% Inferior</th><th>IC 95% Superior</th></tr></thead>
          <tbody>
            {"".join(f"<tr><td><code>{r['parameter']}</code></td><td>{r['posterior_mean_elasticity']}</td><td>{r['posterior_sd']}</td><td>{r['ci_95_lower']}</td><td>{r['ci_95_upper']}</td></tr>" for _, r in diag_df.iterrows())}
          </tbody>
        </table>
      </div>
    </div>
    <div class="grid-2">
      <div class="panel-card">
        <h3>🌲 Forest Plot Bayesiano: Elasticidades β_s (HDI 95%)</h3>
        <div id="forest-chart" style="height: 310px;"></div>
      </div>
      <div class="panel-card">
        <h3>⚖️ Corrección de Endogeneidad: Naive vs. DML-IV &amp; Test Placebo</h3>
        <div id="dml-bias-chart" style="height: 310px;"></div>
      </div>
    </div>
  </div>

  <div id="tab-opt" class="tab-panel">
    <div class="grid-2">
      <div class="panel-card">
        <h3>💰 LTV Baseline vs. LTV Optimizado (SLSQP)</h3>
        <div id="opt-chart" style="height: 330px;"></div>
      </div>
      <div class="panel-card">
        <h3>🌪️ Diagrama Tornado: Sensibilidad del LTV 12m (EUR)</h3>
        <div id="tornado-chart" style="height: 330px;"></div>
      </div>
    </div>
    <div class="panel-card">
      <h3>⏳ Calibración de Decaimiento Exponencial τ (Half-Life Days vs. Spearman ρ)</h3>
      <div id="tau-chart" style="height: 290px;"></div>
    </div>
  </div>

  <div id="tab-txt" class="tab-panel">
    <div class="grid-2">
      <div class="panel-card">
        <h3>📝 Desglose de Tópicos ABSA (3,120 Tickets)</h3>
        <table>
          <thead><tr><th>Tópico</th><th>Tickets</th><th>Mención Precio</th><th>Mediana PSI</th><th>Churn (%)</th></tr></thead>
          <tbody>
            {"".join(f"<tr><td><code>{t['primary_topic']}</code></td><td>{t['ticket_count']} ({t['share_pct']}%)</td><td>{t['mentions_price_pct']}%</td><td><strong>{t['psi_median']}</strong></td><td>{t['customer_churn_rate_pct']}%</td></tr>" for t in txt_rep['topic_breakdown'])}
          </tbody>
        </table>
      </div>
      <div class="panel-card">
        <h3>📊 Churn Histórico por Tópico Textual</h3>
        <div id="topic-chart" style="height: 300px;"></div>
      </div>
    </div>
  </div>

  <div id="tab-nlp" class="tab-panel">
    <div class="grid-2">
      <div class="panel-card">
        <h3>🧠 Benchmark NLP (Scikit-learn TF-IDF vs. Odysseus ABSA)</h3>
        <div id="nlp-bench-chart" style="height: 320px;"></div>
      </div>
      <div class="panel-card">
        <h3>🛡️ Artefacto de Decisiones Inteligentes (N = {len(dec_df):,} Clientes)</h3>
        <div id="dec-artifact-chart" style="height: 320px;"></div>
      </div>
    </div>
    <div class="panel-card">
      <h3>📐 Bandas de Incertidumbre Conformal / Bayesiana [P05, P95] en Ganancia Neta LTV (€)</h3>
      <div id="risk-band-chart" style="height: 300px;"></div>
    </div>
  </div>

  <script>
    const BAYES_POST = {json.dumps(bayes_post)};
    const HYPER = {json.dumps(hyper)};
    const CATE_DATA = {cate_df.to_json(orient='records')};
    const DIAG_DATA = {diag_df.to_json(orient='records')};
    const DML_SUMMARY = {json.dumps(bundle['dml_summary'])};
    const TAU_DATA = {json.dumps(sens_rep.get('tau_halflife_sensitivity', []))};
    const TIER_RISK = {tier_risk_agg.to_json(orient='records')};
    const OPT_DATA = {opt_df.to_json(orient='records')};
    const TORNADO_DATA = {json.dumps(sens_rep['tornado_impacts_eur'])};
    const TOPIC_DATA = {json.dumps(txt_rep['topic_breakdown'])};
    const NLP_BENCH = {json.dumps(nlp_bench)};
    const DEC_AGG = {dec_agg.to_json(orient='records')};

    function switchTab(id, btn) {{
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      btn.classList.add('active');
      window.dispatchEvent(new Event('resize'));
    }}

    function runPricingSim() {{
      const plan = document.getElementById('sim-plan').value;
      const p = parseFloat(document.getElementById('sim-price').value);
      const psi = parseFloat(document.getElementById('sim-psi').value);
      const post = BAYES_POST[plan];
      const baseP = post.base_reference_price_eur;
      const mc = baseP * 0.30;

      const effBeta = post.posterior_mean_elasticity * (1.0 + HYPER.psi_modulation_gamma * (psi - 0.42));
      const logP = Math.log(p / baseP);
      const logit = post.baseline_intercept_alpha + effBeta * logP + HYPER.tenure_retention_slope * 2.0 - 0.65 * psi;
      const retain = 1.0 / (1.0 + Math.exp(-Math.max(-15, Math.min(15, logit))));
      const churnPct = (1.0 - retain) * 100.0;
      let activeM = 0;
      for (let m = 1; m <= 12; m++) activeM += Math.pow(retain, m);
      const ltv12 = (p - mc) * activeM;

      let pillClass = 'pill-green', tier = 'Inelástico — Apto para ajuste completo (+4% a +6%)';
      if (psi >= 0.60) {{ pillClass = 'pill-red'; tier = 'Crítico — Activar oferta de retención (-10% fidelidad)'; }}
      else if (psi >= 0.35) {{ pillClass = 'pill-amber'; tier = 'Moderado — Ajuste parcial controlado'; }}

      document.getElementById('sim-out').innerHTML = `
        <span class="pill ${{pillClass}}">${{tier}}</span>
        <div style="margin-top:12px; font-size:0.88rem;">
          <strong>Elasticidad Estimada:</strong> <code>${{effBeta.toFixed(3)}}</code> •
          <strong>Churn Mensual:</strong> <code>${{churnPct.toFixed(2)}}%</code> •
          <strong>LTV 12m Esperado:</strong> <code>${{ltv12.toFixed(2)}} €</code>
        </div>`;

      Plotly.newPlot('sim-gauge', [{{
        type: 'indicator', mode: 'gauge+number', value: +churnPct.toFixed(2),
        number: {{ suffix: '%', font: {{ color: '#fff', size: 32 }} }},
        title: {{ text: 'Probabilidad Mensual de Churn (%)', font: {{ color: '#94a3b8', size: 13 }} }},
        gauge: {{
          axis: {{ range: [0, 12], tickcolor: '#94a3b8' }},
          bar: {{ color: churnPct >= 4.5 ? '#ef4444' : (churnPct >= 2.5 ? '#f59e0b' : '#10b981') }},
          bgcolor: '#0f172a'
        }}
      }}], {{ margin: {{ t: 35, b: 10, l: 25, r: 25 }}, paper_bgcolor: 'rgba(0,0,0,0)', font: {{ color: '#fff' }} }}, {{ displayModeBar: false }});
    }}

    function renderAllCharts() {{
      Plotly.newPlot('cate-chart', [
        {{ x: CATE_DATA.map(r => r.psi_score), y: CATE_DATA.map(r => r.cate_retention_per_log_price), mode: 'lines+markers', name: 'CATE DML-IV', line: {{ color: '#3b82f6', width: 3 }} }},
        {{ x: CATE_DATA.map(r => r.psi_score), y: CATE_DATA.map(r => r.ci_95_high), mode: 'lines', line: {{ width: 0 }}, showlegend: false }},
        {{ x: CATE_DATA.map(r => r.psi_score), y: CATE_DATA.map(r => r.ci_95_low), mode: 'lines', fill: 'tonexty', fillcolor: 'rgba(59,130,246,0.2)', line: {{ width: 0 }}, name: 'IC 95%' }}
      ], {{ margin: {{ t: 20, b: 45, l: 55, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', xaxis: {{ title: 'PSI Score', color: '#f8fafc', gridcolor: '#1e293b' }}, yaxis: {{ title: 'CATE Retención', color: '#f8fafc', gridcolor: '#1e293b' }} }}, {{ displayModeBar: false }});

      Plotly.newPlot('opt-chart', [
        {{ type: 'bar', name: 'LTV Baseline (€)', x: OPT_DATA.map(r => r.segment_label), y: OPT_DATA.map(r => r.baseline_ltv), marker: {{ color: '#64748b' }} }},
        {{ type: 'bar', name: 'LTV Optimizado (€)', x: OPT_DATA.map(r => r.segment_label), y: OPT_DATA.map(r => r.optimal_ltv), marker: {{ color: '#14b8a6' }} }}
      ], {{ barmode: 'group', margin: {{ t: 20, b: 110, l: 50, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', xaxis: {{ color: '#f8fafc', tickangle: -30 }}, yaxis: {{ color: '#f8fafc', gridcolor: '#1e293b' }} }}, {{ displayModeBar: false }});

      Plotly.newPlot('tornado-chart', [
        {{ type: 'bar', orientation: 'h', name: 'Impacto Negativo', y: TORNADO_DATA.map(t => t.factor), x: TORNADO_DATA.map(t => Math.min(t.downside_eur, t.upside_eur)), marker: {{ color: '#ef4444' }} }},
        {{ type: 'bar', orientation: 'h', name: 'Impacto Positivo', y: TORNADO_DATA.map(t => t.factor), x: TORNADO_DATA.map(t => Math.max(t.downside_eur, t.upside_eur)), marker: {{ color: '#10b981' }} }}
      ], {{ barmode: 'overlay', margin: {{ t: 20, b: 45, l: 210, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', xaxis: {{ title: 'Δ LTV 12m (€)', color: '#f8fafc', gridcolor: '#1e293b' }}, yaxis: {{ color: '#f8fafc' }} }}, {{ displayModeBar: false }});

      Plotly.newPlot('topic-chart', [{{
        type: 'bar', x: TOPIC_DATA.map(t => t.primary_topic), y: TOPIC_DATA.map(t => t.customer_churn_rate_pct),
        marker: {{ color: ['#14b8a6', '#8b5cf6', '#f59e0b', '#ef4444'] }}
      }}], {{ margin: {{ t: 20, b: 50, l: 50, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', xaxis: {{ color: '#f8fafc' }}, yaxis: {{ title: 'Churn Histórico (%)', color: '#f8fafc', gridcolor: '#1e293b' }} }}, {{ displayModeBar: false }});

      Plotly.newPlot('nlp-bench-chart', [{{
        type: 'bar',
        x: ['Sklearn Macro-F1', 'Sklearn Churn AUC (Texto)', 'Sklearn Ridge ρ (PSI)', 'Odysseus ABSA ρ (PSI)'],
        y: [
          NLP_BENCH.sklearn_topic_classifier.oof_macro_f1,
          NLP_BENCH.sklearn_churn_from_text_only.oof_roc_auc,
          NLP_BENCH.psi_estimation_comparison.sklearn_tfidf_ridge.spearman_rho_vs_latent,
          NLP_BENCH.psi_estimation_comparison.odysseus_absa_semantic.spearman_rho_vs_latent
        ],
        marker: {{ color: ['#3b82f6', '#ef4444', '#8b5cf6', '#14b8a6'] }}
      }}], {{ margin: {{ t: 20, b: 85, l: 50, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', xaxis: {{ color: '#f8fafc', tickangle: -15 }}, yaxis: {{ title: 'Score / ρ', range: [0, 1.15], color: '#f8fafc', gridcolor: '#1e293b' }} }}, {{ displayModeBar: false }});

      Plotly.newPlot('dec-artifact-chart', [{{
        type: 'bar',
        x: DEC_AGG.map(d => d.recommended_action_id),
        y: DEC_AGG.map(d => d.customers),
        text: DEC_AGG.map(d => d.net_gain >= 0 ? '+' + d.net_gain.toFixed(0) + ' €' : d.net_gain.toFixed(0) + ' €'),
        textposition: 'outside',
        marker: {{ color: DEC_AGG.map(d => d.net_gain >= 0 ? '#10b981' : '#f59e0b') }}
      }}], {{ margin: {{ t: 25, b: 95, l: 50, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', xaxis: {{ color: '#f8fafc', tickangle: -20 }}, yaxis: {{ title: 'Clientes Prescritos', color: '#f8fafc', gridcolor: '#1e293b' }} }}, {{ displayModeBar: false }});

      Plotly.newPlot('forest-chart', [{{
        type: 'scatter',
        mode: 'markers',
        x: DIAG_DATA.map(d => d.posterior_mean_elasticity),
        y: DIAG_DATA.map(d => d.parameter),
        error_x: {{
          type: 'data',
          symmetric: false,
          array: DIAG_DATA.map(d => d.ci_95_upper - d.posterior_mean_elasticity),
          arrayminus: DIAG_DATA.map(d => d.posterior_mean_elasticity - d.ci_95_lower),
          color: '#38bdf8'
        }},
        marker: {{ color: '#14b8a6', size: 10 }}
      }}], {{
        shapes: [{{ type: 'line', x0: HYPER.mu_beta_global, x1: HYPER.mu_beta_global, y0: -0.5, y1: DIAG_DATA.length - 0.5, line: {{ color: '#f59e0b', dash: 'dash', width: 1.5 }} }}],
        margin: {{ t: 20, b: 45, l: 150, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
        xaxis: {{ title: 'Elasticidad Posterior β_s (Línea = μ_β Global)', color: '#f8fafc', gridcolor: '#1e293b' }},
        yaxis: {{ color: '#f8fafc' }}
      }}, {{ displayModeBar: false }});

      const placeboF = (DML_SUMMARY.placebo_permutation_test || {{}}).placebo_first_stage_f_statistic || 0;
      Plotly.newPlot('dml-bias-chart', [
        {{
          type: 'bar', name: 'ATE Estimado',
          x: ['Naive DML (Sin IV)', 'Orthogonal DML-IV'],
          y: [DML_SUMMARY.ate_naive_without_iv, DML_SUMMARY.ate_dml_iv_causal],
          marker: {{ color: ['#ef4444', '#14b8a6'] }}
        }},
        {{
          type: 'bar', name: 'F-stat (x1e-3)',
          x: ['First-Stage F (IV Real)', 'Placebo IV F'],
          y: [DML_SUMMARY.first_stage_f_statistic / 1000.0, placeboF / 1000.0],
          marker: {{ color: ['#3b82f6', '#64748b'] }}
        }}
      ], {{ margin: {{ t: 20, b: 55, l: 55, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', xaxis: {{ color: '#f8fafc' }}, yaxis: {{ title: 'Magnitud / F (miles)', color: '#f8fafc', gridcolor: '#1e293b' }}, legend: {{ font: {{ color: '#f8fafc' }} }} }}, {{ displayModeBar: false }});

      if (TAU_DATA.length > 0) {{
        Plotly.newPlot('tau-chart', [{{
          type: 'scatter', mode: 'lines+markers',
          x: TAU_DATA.map(t => t.half_life_days_tau),
          y: TAU_DATA.map(t => t.spearman_vs_latent),
          line: {{ color: '#8b5cf6', width: 3 }}, marker: {{ size: 8, color: '#14b8a6' }}
        }}], {{ margin: {{ t: 20, b: 45, l: 60, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', xaxis: {{ title: 'Vida Media τ (Días)', color: '#f8fafc', gridcolor: '#1e293b' }}, yaxis: {{ title: 'Correlación Spearman ρ', color: '#f8fafc', gridcolor: '#1e293b' }} }}, {{ displayModeBar: false }});
      }}

      Plotly.newPlot('risk-band-chart', [{{
        type: 'bar',
        x: TIER_RISK.map(r => r.sensitivity_tier + ' (n=' + r.customers + ')'),
        y: TIER_RISK.map(r => r.mean_gain),
        error_y: {{
          type: 'data',
          symmetric: false,
          array: TIER_RISK.map(r => Math.max(0, r.mean_p95 - r.mean_gain)),
          arrayminus: TIER_RISK.map(r => Math.max(0, r.mean_gain - r.mean_p05)),
          color: '#f8fafc'
        }},
        marker: {{ color: ['#f59e0b', '#10b981', '#3b82f6'] }}
      }}], {{ margin: {{ t: 20, b: 50, l: 55, r: 20 }}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', xaxis: {{ color: '#f8fafc' }}, yaxis: {{ title: 'Ganancia Media LTV (€) [P05, P95]', color: '#f8fafc', gridcolor: '#1e293b' }} }}, {{ displayModeBar: false }});
    }}

    runPricingSim();
    renderAllCharts();
  </script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_content, encoding="utf-8")
    return output_path


def run_streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="Odysseus Telco Causal Pricing Cockpit", page_icon="📡", layout="wide")
    data = _ensure_artifacts_loaded()
    opt_df: pd.DataFrame = data["opt_df"]
    cate_df: pd.DataFrame = data["cate_df"]
    tot_base = float((opt_df["n_customers"] * opt_df["baseline_ltv"]).sum())
    tot_opt = float((opt_df["n_customers"] * opt_df["optimal_ltv"]).sum())

    dec_df: pd.DataFrame = data["dec_df"]
    dec_base_tot = float(dec_df["baseline_ltv_12m_eur"].sum())
    dec_opt_tot = float(dec_df["expected_net_ltv_12m_eur"].sum())
    dec_uplift_pct = ((dec_opt_tot / max(1e-6, dec_base_tot)) - 1.0) * 100.0
    dec_net_gain = dec_opt_tot - dec_base_tot

    st.title("📡 Odysseus Telco Causal Pricing & LTV Optimization Cockpit")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LTV Baseline (12m)", f"${tot_base:,.2f}")
    c2.metric("LTV Optimizado (SLSQP)", f"${tot_opt:,.2f}", f"+{(tot_opt/tot_base - 1)*100:.2f}%")
    c3.metric("Artefacto Prescriptivo (HITL)", f"+{dec_net_gain:,.0f} €", f"+{dec_uplift_pct:.2f}% Neto")
    c4.metric("DML-IV First-Stage F", f"{data['bundle']['dml_summary']['first_stage_f_statistic']:,.1f}", "Strong IV > 10")

    t1, t2, t3, t4 = st.tabs([
        "💰 Optimización LTV (12 Segmentos)",
        "📉 Curva Causal CATE vs PSI",
        "🧠 Benchmark NLP (Scikit-learn vs Odysseus ABSA)",
        "🛡️ Decisiones por Cliente (HITL & P05/P95)",
    ])
    with t1:
        st.dataframe(opt_df, use_container_width=True)
    with t2:
        st.subheader("📉 Curva Heterogénea DML-IV: CATE vs. PSI")
        st.line_chart(cate_df.set_index("psi_score")[["cate_retention_per_log_price", "ci_95_low", "ci_95_high"]])
        st.subheader("🌲 Posteriors Bayesianos Jerárquicos (HDI 95%) & Validación IV")
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.dataframe(data["diag_df"], use_container_width=True)
        with col_b2:
            dml_s = data["bundle"]["dml_summary"]
            st.json({
                "cv_scheme": dml_s.get("cv_scheme"),
                "ate_naive_without_iv": dml_s.get("ate_naive_without_iv"),
                "ate_dml_iv_causal": dml_s.get("ate_dml_iv_causal"),
                "first_stage_f_statistic": dml_s.get("first_stage_f_statistic"),
                "placebo_permutation_test": dml_s.get("placebo_permutation_test"),
            })
    with t3:
        from odysseus_nlp.absa_extractor import scrub_pii
        from odysseus_nlp.extract_psi import OdysseusPSIClient
        from odysseus_nlp.sklearn_nlp_baseline import run_sklearn_nlp_benchmark, train_live_sklearn_scorer

        @st.cache_data
        def _cached_nlp_benchmark() -> Dict[str, Any]:
            return run_sklearn_nlp_benchmark(export_json=False)

        @st.cache_resource
        def _cached_live_models():
            return train_live_sklearn_scorer()

        nlp_rep = _cached_nlp_benchmark()
        clf_topic, reg_psi = _cached_live_models()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sklearn Topic Macro-F1", f"{nlp_rep['sklearn_topic_classifier']['oof_macro_f1']:.3f}")
        m2.metric("Sklearn Churn AUC (Solo Texto)", f"{nlp_rep['sklearn_churn_from_text_only']['oof_roc_auc']:.3f}")
        m3.metric("Spearman ρ (TF-IDF Ridge)", f"{nlp_rep['psi_estimation_comparison']['sklearn_tfidf_ridge']['spearman_rho_vs_latent']:.3f}")
        m4.metric("Spearman ρ (Odysseus ABSA)", f"{nlp_rep['psi_estimation_comparison']['odysseus_absa_semantic']['spearman_rho_vs_latent']:.3f}")

        st.subheader("🔬 Simulador Comparativo en Vivo (Mismo Ticket: Scikit-learn vs. Odysseus ABSA)")
        sample_txt = st.text_area(
            "Texto de ticket o reseña de cliente:",
            value="Mi factura subió demasiado este mes y la competencia ofrece fibra más barata.",
        )
        if sample_txt.strip():
            clean_txt = scrub_pii(sample_txt)
            sk_topic = str(clf_topic.predict([clean_txt])[0])
            sk_psi = float(np.clip(reg_psi.predict([clean_txt])[0], 0.0, 1.0))
            od_out = OdysseusPSIClient().extract_single(0, sample_txt)

            col_sk, col_od = st.columns(2)
            with col_sk:
                st.markdown("**Scikit-learn Clásico (`TF-IDF + Logistic/Ridge`)**")
                st.json({"predicted_topic": sk_topic, "predicted_psi_ridge": round(sk_psi, 4)})
            with col_od:
                st.markdown("**Odysseus Causal NLP (`ABSA + PII Scrub`)**")
                st.json(od_out)

        st.subheader("📊 Top N-Gramas TF-IDF por Tópico (3,120 Tickets)")
        st.json(nlp_rep["sklearn_topic_classifier"]["top_ngrams_by_topic"])

    with t4:
        st.subheader("🛡️ Veredictos Prescriptivos con Bandas [P05, P95] y Escalamiento HITL")
        if "ltv_gain_p05_eur" in dec_df.columns:
            tier_df = (
                dec_df.groupby("sensitivity_tier")[["ltv_gain_p05_eur", "net_ltv_gain_eur", "ltv_gain_p95_eur"]]
                .mean()
                .round(2)
            )
            st.bar_chart(tier_df)
        only_escalations = st.checkbox("Mostrar solo alertas de guardrail (escalation_required = True)", value=False)
        view_df = dec_df[dec_df["escalation_required"]] if (only_escalations and "escalation_required" in dec_df.columns) else dec_df
        st.dataframe(view_df.head(200), use_container_width=True)


if __name__ == "__main__":
    if "--export-html" in sys.argv:
        out = generate_standalone_html_dashboard()
        print(f"[Telco Dashboard] Exported HTML5 Cockpit to: {out}")
    else:
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            if get_script_run_ctx() is not None:
                run_streamlit_app()
            else:
                out = generate_standalone_html_dashboard()
                print(f"[Telco Dashboard] Exported HTML5 Cockpit to: {out}")
        except ImportError:
            out = generate_standalone_html_dashboard()
            print(f"[Telco Dashboard] Exported HTML5 Cockpit to: {out}")
