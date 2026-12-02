"""
End-to-End Test Suite for Odysseus Telco Causal Pricing & LTV Optimization.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from data.generate_telco_market_data import generate_telco_causal_datasets
from odysseus_nlp.build_psi_features import build_pipeline
from odysseus_nlp.competitor_agent import CompetitorPricingAgent
from odysseus_nlp.extract_psi import OdysseusPSIClient
from src.causal.bayesian_elasticity import BayesianHierarchicalElasticityModel
from src.causal.dml_validation import DoubleMLCausalValidator
from src.optimization.ltv_optimizer import CausalLTVOptimizer
from src.serving.app import app


@pytest.fixture(scope="session")
def telco_panel() -> pd.DataFrame:
    generate_telco_causal_datasets(n_customers=150, n_months=16, seed=42)
    return pd.read_parquet(PROJECT_ROOT / "data" / "telco_panel.parquet")


def test_nlp_absa_and_competitor_agent(telco_panel: pd.DataFrame) -> None:
    """Verify ABSA PSI extraction (Ollama/fallback + ChromaDB), exponential decay, and Competitor ReAct Agent."""
    nlp = OdysseusPSIClient()
    res_df = nlp.batch_extract_and_save()
    rho = float(res_df["price_sensitivity_index"].corr(res_df["true_psi_latent"], method="spearman"))
    assert rho > 0.65

    psi_feast_df = build_pipeline()
    assert "psi_score" in psi_feast_df.columns
    assert "price_tickets_90d" in psi_feast_df.columns
    assert (psi_feast_df["psi_score"] >= 0.0).all() and (psi_feast_df["psi_score"] <= 1.0).all()

    comp = CompetitorPricingAgent().analyze_market_benchmarks()
    assert len(comp["segment_guardrails"]) == 3
    assert len(comp["react_trace"]) == 4


def test_bayesian_elasticity_and_dml_iv_validation(telco_panel: pd.DataFrame) -> None:
    """Verify negative price elasticity posteriors and strong IV first-stage F > 10."""
    bayes = BayesianHierarchicalElasticityModel()
    b_res = bayes.fit(telco_panel)
    assert b_res["converged"] is True
    for seg, post in b_res["segment_posteriors"].items():
        assert post["posterior_mean_elasticity"] < 0.0, f"Expected negative elasticity for {seg}"

    dml = DoubleMLCausalValidator(n_splits=3).estimate_cate_and_validate(telco_panel)
    assert dml["weak_instrument_test_passed"] is True
    assert dml["first_stage_f_statistic"] > 10.0
    assert dml["ate_dml_iv_causal"] < 0.0


def test_ltv_optimizer_and_fastapi_serving(telco_panel: pd.DataFrame) -> None:
    """Verify SciPy SLSQP LTV optimizer and FastAPI counterfactual simulator endpoints."""
    opt = CausalLTVOptimizer()
    port_res = opt.optimize_portfolio(telco_panel)
    assert port_res["portfolio_summary"]["portfolio_ebitda_uplift_pct"] >= 0.0
    for seg_res in port_res["segment_optimization"].values():
        assert seg_res["slsqp_converged"] is True

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/causal/summary").status_code == 200
    assert client.get("/optimization/portfolio").status_code == 200

    sim = client.post(
        "/simulate",
        json={
            "segment": "Familia_Convergente",
            "proposed_price_eur": 52.0,
            "marginal_cost_eur": 18.0,
            "competitor_price_eur": 49.0,
            "customer_feedback_text": "La factura subio mucho y estoy evaluando portabilidad a la competencia.",
        },
    )
    assert sim.status_code == 200
    body = sim.json()
    assert body["nlp_psi_score"] >= 0.60
    assert body["expected_12m_ltv_ebitda_eur"] > 0.0

    rec = client.post(
        "/recommend-price",
        json={
            "customer_id": 10001,
            "segment": "Familia_Convergente",
            "current_price_eur": 49.0,
            "customer_feedback_text": "La factura subio otro 8% y la competencia ofrece fibra mas barata.",
        },
    )
    assert rec.status_code == 200
    rec_body = rec.json()
    assert rec_body["sensitivity_tier"] == "Crítico"
    assert len(rec_body["credible_interval_95"]) == 2
    assert rec_body["estimated_elasticity"] < 0.0
