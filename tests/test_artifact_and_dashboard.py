"""
Prueba de Artefacto Serializado y Dashboard (`tests/test_artifact_and_dashboard.py`).

Verifica:
1. Existencia, esquema completo e integridad del artefacto `models/bayesian_pricing_artifacts.joblib`.
2. Inferencia determinista sub-milisegundo usando el artefacto cargado en memoria.
3. Generación del Dashboard HTML5 (`reports/telco_causal_pricing_dashboard.html`) y
   respuesta HTTP 200 en `GET /dashboard` de FastAPI.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from fastapi.testclient import TestClient

from src.optimization.decision_artifact import TelcoIntelligentDecisionArtifact
from src.optimization.ltv_optimizer import CausalLTVOptimizer
from src.serving.app import app
from src.serving.dashboard import (
    ARTIFACT_PATH,
    DASHBOARD_HTML_PATH,
    generate_standalone_html_dashboard,
)
from src.train_pipeline import run_pipeline


def test_bayesian_pricing_artifact_integrity_and_latency() -> None:
    """Verify joblib artifact schema, posterior elasticities, and < 10ms scoring."""
    if not ARTIFACT_PATH.exists():
        run_pipeline(draws=1000, tune=800, max_portfolio_churn=0.045)

    assert ARTIFACT_PATH.exists()
    bundle = joblib.load(ARTIFACT_PATH)

    required_keys = {
        "bayesian_model",
        "bayes_summary",
        "dml_summary",
        "log_price_mean",
        "segment_optimization_table",
    }
    assert required_keys.issubset(set(bundle.keys()))

    bayes = bundle["bayesian_model"]
    hp = bundle["bayes_summary"]["global_hyperprior"]
    assert len(bayes.segment_posteriors) == 4
    assert bundle["dml_summary"]["first_stage_f_statistic"] > 10.0

    # Measure artifact-based single-customer retention & LTV evaluation latency
    post = bayes.segment_posteriors["Fiber_300"]
    t0 = time.perf_counter()
    r = CausalLTVOptimizer._predict_retention_prob(
        price=55.0,
        base_price=post["base_reference_price_eur"],
        comp_price=48.0,
        alpha_s=post["baseline_intercept_alpha"],
        beta_s=post["posterior_mean_elasticity"],
        psi_score=0.35,
        psi_gamma=hp["psi_modulation_gamma"],
        comp_cross=hp["competitor_cross_elasticity"],
        tenure_slope=hp["tenure_retention_slope"],
        avg_tenure_years=2.0,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert 0.0 < r < 1.0
    assert elapsed_ms < 10.0


def test_dashboard_html_export_and_fastapi_route() -> None:
    """Verify standalone HTML5 dashboard generation and GET /dashboard endpoint."""
    out_path = generate_standalone_html_dashboard(DASHBOARD_HTML_PATH)
    assert out_path.exists()
    html_text = out_path.read_text(encoding="utf-8")
    assert "Odysseus Telco Causal Pricing" in html_text
    assert "Simulador de Decisión Tarifaria" in html_text

    client = TestClient(app)
    resp = client.get("/dashboard")
    assert resp.status_code == 200
    assert "Plotly.newPlot" in resp.text


def test_intelligent_decision_artifact_prescribes_optimal_actions() -> None:
    """Verify Intelligent Decision Artifact differentiates Inelastic vs Critical customers."""
    engine = TelcoIntelligentDecisionArtifact()

    # 1. Inelastic customer -> expects inflation indexation (+6%) without discount
    v_inel = engine.decide_customer(
        customer_id=1001,
        plan_segment="Fiber_300",
        current_price_eur=49.99,
        marginal_cost_eur=15.0,
        comp_price_eur=48.0,
        psi_score=0.10,
    )
    assert v_inel.sensitivity_tier == "Inelástico"
    assert v_inel.recommended_action_id == "ACT_INFLATION_INDEX_PLUS_6"
    assert v_inel.net_ltv_gain_eur > 0.0
    assert v_inel.ltv_gain_p05_eur <= v_inel.net_ltv_gain_eur <= v_inel.ltv_gain_p95_eur

    # 2. Critical customer -> never receives +6% hike; receives retention/value action
    v_crit = engine.decide_customer(
        customer_id=1002,
        plan_segment="Fiber_300",
        current_price_eur=49.99,
        marginal_cost_eur=15.0,
        comp_price_eur=48.0,
        feedback_text="Mi factura subió demasiado y la competencia ofrece lo mismo más barato.",
    )
    assert v_crit.sensitivity_tier == "Crítico"
    assert v_crit.recommended_action_id != "ACT_INFLATION_INDEX_PLUS_6"

    # 3. Verify FastAPI /decision/prescribe endpoint
    client = TestClient(app)
    r = client.post(
        "/decision/prescribe",
        json={
            "customer_id": 1003,
            "plan_segment": "Convergent_Pro",
            "current_price_eur": 89.99,
            "marginal_cost_eur": 26.0,
            "comp_price_eur": 86.0,
            "psi_score": 0.12,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["recommended_action_id"] == "ACT_INFLATION_INDEX_PLUS_6"
    assert "guardrail_violated" in body
    assert "escalation_required" in body


def test_monitoring_drift_and_guardrail_escalation() -> None:
    """Verify GET /monitoring/drift PSI endpoint and strict churn guardrail escalation."""
    client = TestClient(app)
    drift_resp = client.get("/monitoring/drift")
    assert drift_resp.status_code == 200
    drift_data = drift_resp.json()
    assert drift_data["overall_status"] in {"STABLE", "MODERATE_DRIFT", "CRITICAL_DRIFT"}
    assert "features" in drift_data and len(drift_data["features"]) >= 1

    engine = TelcoIntelligentDecisionArtifact()
    v_strict = engine.decide_customer(
        customer_id=1099,
        plan_segment="Fiber_300",
        current_price_eur=49.99,
        marginal_cost_eur=15.0,
        comp_price_eur=48.0,
        psi_score=0.95,
        max_allowed_churn_pct=0.10,
    )
    assert v_strict.guardrail_violated is True
    assert v_strict.escalation_required is True
    assert any("CHURN_GUARDRAIL_VIOLATED_HITL_ESCALATION" in s for s in v_strict.decision_rationale)


def test_dml_groupkfold_and_placebo_permutation() -> None:
    """Verify DML-IV uses GroupKFold on customer_id, observed retained, and passes Placebo IV test."""
    from src.causal.dml_validation import DoubleMLCausalValidator
    from src.causal.prepare_panel import load_causal_panel

    panel = load_causal_panel(
        PROJECT_ROOT / "data" / "billing_panel.parquet",
        psi_features_path=PROJECT_ROOT / "data" / "customer_psi_features.parquet",
    )
    res = DoubleMLCausalValidator(n_splits=5).estimate_cate_and_validate(panel)
    assert "GroupKFold" in res["cv_scheme"]
    assert res["outcome_type"] == "observed_binary_retained"
    assert res["ate_dml_iv_causal"] < 0.0
    assert res["placebo_permutation_test"]["placebo_test_passed"] is True


def test_sklearn_nlp_baseline_benchmark() -> None:
    """Verify Scikit-learn TF-IDF baseline vs Odysseus ABSA on the 3,120-ticket corpus."""
    from odysseus_nlp.sklearn_nlp_baseline import run_sklearn_nlp_benchmark

    rep = run_sklearn_nlp_benchmark(export_json=False)
    assert rep["total_tickets"] == 3120
    assert "GroupKFold" in rep["cv_scheme"]
    assert rep["sklearn_topic_classifier"]["oof_macro_f1"] > 0.85
    assert rep["psi_estimation_comparison"]["sklearn_tfidf_ridge"]["spearman_rho_vs_latent"] > 0.45
    assert rep["psi_estimation_comparison"]["odysseus_absa_semantic"]["spearman_rho_vs_latent"] > 0.30
    assert rep["sklearn_churn_from_text_only"]["oof_roc_auc"] < 0.65
