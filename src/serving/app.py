"""
API FastAPI + Simulador Contrafactual de Escenarios de Pricing (`src/serving/app.py`).

Expone:
- `GET /health`: Estado del motor causal, Feast Feature Store y optimizador LTV.
- `GET /causal/summary`: Elasticidades posteriores Bayesianas + Validación DML-IV.
- `GET /optimization/portfolio`: Recomendación de tarifas óptimas y ganancia de EBITDA/LTV.
- `POST /simulate`: Simulador interactivo de escenarios contrafactuales de precio,
  extracción NLP ABSA en vivo (`OdysseusPSIClient`) y cálculo de retención/LTV esperado.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from data.generate_telco_market_data import generate_telco_causal_datasets
from odysseus_nlp.extract_psi import OdysseusPSIClient
from src.causal.bayesian_elasticity import BayesianHierarchicalElasticityModel
from src.causal.dml_validation import DoubleMLCausalValidator
from src.causal.retention_kernel import compute_expected_ltv, predict_monthly_retention_prob
from src.optimization.decision_artifact import TelcoIntelligentDecisionArtifact
from src.optimization.ltv_optimizer import CausalLTVOptimizer
from src.serving.dashboard import DASHBOARD_HTML_PATH, generate_standalone_html_dashboard

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
PANEL_PARQUET = DATA_DIR / "telco_panel.parquet"
ARTIFACT_JOBLIB = MODELS_DIR / "bayesian_pricing_artifacts.joblib"

app = FastAPI(
    title="Odysseus Telco Causal Pricing & LTV Optimization API",
    description=(
        "Motor de Elasticidad Bayesiana Jerárquica, Validación DML-IV, "
        "NLP ABSA (Odysseus/ChromaDB) y Simulador Contrafactual de EBITDA/LTV."
    ),
    version="1.0.0",
)


class PricingContext:
    def __init__(self) -> None:
        self.panel_df: Optional[pd.DataFrame] = None
        self.bayes_model: Optional[BayesianHierarchicalElasticityModel] = None
        self.dml_report: Optional[Dict[str, Any]] = None
        self.portfolio_report: Optional[Dict[str, Any]] = None
        self.artifact_loaded: bool = False
        self.nlp_client = OdysseusPSIClient()

    def ensure_ready(self) -> None:
        if not PANEL_PARQUET.exists():
            generate_telco_causal_datasets()
        if self.panel_df is None:
            self.panel_df = pd.read_parquet(PANEL_PARQUET)

        panel_segments = set(self.panel_df["segment"].unique().tolist())

        if self.bayes_model is None and ARTIFACT_JOBLIB.exists():
            try:
                loaded = joblib.load(ARTIFACT_JOBLIB)
                candidate_model = loaded.get("bayesian_model")
                if (
                    candidate_model is not None
                    and hasattr(candidate_model, "segment_posteriors")
                    and panel_segments.issubset(set(candidate_model.segment_posteriors.keys()))
                ):
                    self.bayes_model = candidate_model
                    self.dml_report = loaded.get("dml_summary")
                    self.artifact_loaded = True
            except Exception:
                self.artifact_loaded = False

        if self.bayes_model is None:
            self.bayes_model = BayesianHierarchicalElasticityModel()
            self.bayes_model.fit(self.panel_df)
        if self.dml_report is None:
            self.dml_report = DoubleMLCausalValidator().estimate_cate_and_validate(self.panel_df)
        if self.portfolio_report is None:
            self.portfolio_report = CausalLTVOptimizer().optimize_portfolio(self.panel_df)


CTX = PricingContext()


class CounterfactualRequest(BaseModel):
    segment: str = Field(default="Familia_Convergente", description="Segmento Telco.")
    proposed_price_eur: float = Field(..., gt=5.0, description="Tarifa mensual contrafactual (EUR).")
    marginal_cost_eur: float = Field(default=18.0, gt=0.0, description="Costo marginal de servicio (EUR).")
    competitor_price_eur: float = Field(default=49.0, gt=5.0, description="Precio promedio de la competencia (EUR).")
    customer_feedback_text: Optional[str] = Field(
        default=None,
        description="Texto opcional del cliente para inferir PSI_NLP en tiempo real vía Odysseus NLP.",
    )
    nlp_psi_override: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    tenure_months: int = Field(default=24, ge=1)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    CTX.ensure_ready()
    assert CTX.panel_df is not None
    return {
        "status": "HEALTHY",
        "panel_rows": len(CTX.panel_df),
        "segments": sorted(CTX.panel_df["segment"].unique().tolist()),
        "artifact_loaded": CTX.artifact_loaded,
        "artifact_path": str(ARTIFACT_JOBLIB),
    }


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) con suavizado epsilon para monitoreo de Data Drift."""
    eps = 1e-4
    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = exp_counts / max(1, len(expected))
    act_pct = act_counts / max(1, len(actual))
    psi_val = np.sum((act_pct - exp_pct) * np.log((act_pct + eps) / (exp_pct + eps)))
    return float(round(max(0.0, psi_val), 4))


@app.get("/monitoring/drift")
def monitor_data_drift() -> Dict[str, Any]:
    """
    Monitorea Data Drift mediante Population Stability Index (PSI) comparando
    el periodo más reciente contra la ventana baseline del panel.
    Umbrales Odysseus: <0.10 Estable, 0.10-0.25 Moderado, >=0.25 Crítico.
    """
    CTX.ensure_ready()
    assert CTX.panel_df is not None
    df = CTX.panel_df
    time_col = "month" if "month" in df.columns else "event_timestamp"
    t_min, t_max = df[time_col].min(), df[time_col].max()
    baseline_df = df[df[time_col] == t_min]
    current_df = df[df[time_col] == t_max]

    features_to_check = [c for c in ["price_eur", "nlp_psi_score", "tenure_months"] if c in df.columns]
    drift_metrics: Dict[str, Dict[str, Any]] = {}
    overall_status = "STABLE"

    for col in features_to_check:
        psi_val = _compute_psi(
            baseline_df[col].to_numpy(dtype=float),
            current_df[col].to_numpy(dtype=float),
        )
        if psi_val >= 0.25:
            status = "CRITICAL_DRIFT"
            overall_status = "CRITICAL_DRIFT"
        elif psi_val >= 0.10:
            status = "MODERATE_DRIFT"
            if overall_status == "STABLE":
                overall_status = "MODERATE_DRIFT"
        else:
            status = "STABLE"
        drift_metrics[col] = {"psi": psi_val, "status": status}

    return {
        "baseline_period": str(t_min),
        "current_period": str(t_max),
        "overall_status": overall_status,
        "retraining_recommended": overall_status == "CRITICAL_DRIFT",
        "features": drift_metrics,
    }


@app.get("/dashboard", response_class=HTMLResponse)
def serve_telco_dashboard() -> HTMLResponse:
    """Sirve el Dashboard Ejecutivo HTML5 de Pricing Causal y LTV."""
    html_path = generate_standalone_html_dashboard(DASHBOARD_HTML_PATH)
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"), status_code=200)


@app.get("/causal/summary")
def get_causal_summary() -> Dict[str, Any]:
    CTX.ensure_ready()
    assert CTX.bayes_model is not None
    return {
        "bayesian_elasticity": {
            "engine": CTX.bayes_model.engine_used,
            "global_hyperprior": CTX.bayes_model.global_hyperprior,
            "segment_posteriors": CTX.bayes_model.segment_posteriors,
        },
        "dml_iv_validation": CTX.dml_report,
    }


@app.get("/optimization/portfolio")
def get_portfolio_optimization() -> Dict[str, Any]:
    CTX.ensure_ready()
    assert CTX.portfolio_report is not None
    return CTX.portfolio_report


class RecommendPriceRequest(BaseModel):
    customer_id: int = Field(default=10001, ge=1, description="ID del suscriptor Telco.")
    segment: str = Field(default="Familia_Convergente", description="Segmento comercial.")
    current_price_eur: float = Field(default=49.0, gt=5.0, description="Tarifa actual (EUR).")
    customer_feedback_text: Optional[str] = Field(
        default=None,
        description="Ticket o reseña reciente para extraer PSI_NLP en tiempo real.",
    )


class PrescribeDecisionRequest(BaseModel):
    customer_id: int = Field(default=1042, ge=1)
    plan_segment: str = Field(default="Fiber_300")
    current_price_eur: float = Field(default=49.99, gt=5.0)
    marginal_cost_eur: float = Field(default=15.0, gt=0.0)
    comp_price_eur: float = Field(default=48.0, gt=5.0)
    psi_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    feedback_text: Optional[str] = Field(default=None)
    tenure_months: int = Field(default=24, ge=1)


@app.post("/decision/prescribe")
def prescribe_intelligent_decision(req: PrescribeDecisionRequest) -> Dict[str, Any]:
    """
    Artefacto de Decisiones Inteligentes: evalúa políticas comerciales y selecciona
    la acción que maximiza el Valor Esperado Neto de LTV bajo restricción de churn.
    """
    from dataclasses import asdict

    decision_engine = TelcoIntelligentDecisionArtifact()
    verdict = decision_engine.decide_customer(
        customer_id=req.customer_id,
        plan_segment=req.plan_segment,
        current_price_eur=req.current_price_eur,
        marginal_cost_eur=req.marginal_cost_eur,
        comp_price_eur=req.comp_price_eur,
        psi_score=req.psi_score,
        feedback_text=req.feedback_text,
        tenure_months=req.tenure_months,
    )
    return asdict(verdict)


@app.post("/recommend-price")
def recommend_price_action(req: RecommendPriceRequest) -> Dict[str, Any]:
    """
    Endpoint de decisión en tiempo real: consulta el PSI del cliente en el
    Feature Store Online / NLP, retorna la elasticidad estimada con intervalo
    de credibilidad al 95%, el segmento de sensibilidad y la acción óptima.
    """
    CTX.ensure_ready()
    assert CTX.bayes_model is not None and CTX.panel_df is not None and CTX.portfolio_report is not None

    if req.customer_feedback_text:
        nlp_out = CTX.nlp_client.extract_single(req.customer_id, req.customer_feedback_text)
        psi_val = float(nlp_out["price_sensitivity_index"])
        mentions_price = nlp_out.get("mentions_price", True)
        competitor_threat = nlp_out.get("competitor_threat", False)
    else:
        sub = CTX.panel_df[CTX.panel_df["customer_id"] == req.customer_id]
        psi_val = float(sub["nlp_psi_score"].iloc[-1]) if not sub.empty else 0.42
        mentions_price = psi_val >= 0.35
        competitor_threat = psi_val >= 0.65

    post = CTX.bayes_model.segment_posteriors[req.segment]
    hp = CTX.bayes_model.global_hyperprior
    eff_beta = post["posterior_mean_elasticity"] * (1.0 + hp["psi_modulation_gamma"] * (psi_val - 0.42))
    sd_beta = post["posterior_sd"]

    if psi_val >= 0.60 or abs(eff_beta) >= 1.45:
        sensitivity_tier = "Crítico"
        recommended_action = "Oferta de retención específica (-10% fidelidad o bono de datos 5G sin subida)"
    elif psi_val >= 0.35 or abs(eff_beta) >= 0.90:
        sensitivity_tier = "Moderado"
        recommended_action = "Mantener tarifa base o ajuste parcial controlado por debajo de la competencia"
    else:
        sensitivity_tier = "Inelástico"
        recommended_action = "Ajuste por inflación completo (+4% a +6% ARPU) preservando margen EBITDA"

    seg_opt = CTX.portfolio_report["segment_optimization"].get(req.segment, {})

    return {
        "customer_id": req.customer_id,
        "segment": req.segment,
        "psi_score": round(psi_val, 4),
        "mentions_price": mentions_price,
        "competitor_threat": competitor_threat,
        "sensitivity_tier": sensitivity_tier,
        "estimated_elasticity": round(eff_beta, 4),
        "credible_interval_95": [
            round(eff_beta - 1.96 * sd_beta, 4),
            round(eff_beta + 1.96 * sd_beta, 4),
        ],
        "segment_optimal_price_eur": seg_opt.get("optimal_price_eur", req.current_price_eur),
        "recommended_action": recommended_action,
    }


@app.post("/simulate")
def simulate_counterfactual_pricing(req: CounterfactualRequest) -> Dict[str, Any]:
    """
    Simula un escenario contrafactual de tarifa mensual combinando:
    1. Extracción en vivo de sensibilidad al precio (PSI_NLP) si se envía texto.
    2. Predicción de retención y LTV a 12 meses bajo la elasticidad Bayesiana del segmento.
    """
    CTX.ensure_ready()
    assert CTX.bayes_model is not None

    if req.customer_feedback_text:
        nlp_out = CTX.nlp_client.extract_single(0, req.customer_feedback_text)
        psi_val = float(nlp_out["price_sensitivity_index"])
        psi_source = nlp_out["extraction_engine"]
    elif req.nlp_psi_override is not None:
        psi_val = float(req.nlp_psi_override)
        psi_source = "manual_override"
    else:
        psi_val = 0.42
        psi_source = "segment_baseline"

    post = CTX.bayes_model.segment_posteriors[req.segment]
    hp = CTX.bayes_model.global_hyperprior

    retain_prob = predict_monthly_retention_prob(
        price=req.proposed_price_eur,
        base_price=post["base_reference_price_eur"],
        comp_price=req.competitor_price_eur,
        alpha_s=post["baseline_intercept_alpha"],
        beta_s=post["posterior_mean_elasticity"],
        psi_score=psi_val,
        psi_gamma=hp["psi_modulation_gamma"],
        comp_cross=hp["competitor_cross_elasticity"],
        tenure_slope=hp["tenure_retention_slope"],
        avg_tenure_years=req.tenure_months / 12.0,
    )
    expected_ltv_12m = compute_expected_ltv(
        price=req.proposed_price_eur,
        marginal_cost_eur=req.marginal_cost_eur,
        retention_prob=retain_prob,
        horizon_months=12,
    )

    return {
        "segment": req.segment,
        "proposed_price_eur": round(req.proposed_price_eur, 2),
        "nlp_psi_score": round(psi_val, 4),
        "nlp_psi_source": psi_source,
        "predicted_monthly_retention_pct": round(retain_prob * 100.0, 2),
        "predicted_monthly_churn_pct": round((1.0 - retain_prob) * 100.0, 2),
        "expected_12m_ltv_ebitda_eur": round(expected_ltv_12m, 2),
    }
