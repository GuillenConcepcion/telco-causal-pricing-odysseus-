"""
Suite de Pruebas Unitarias e Invariantes Matemáticos (`tests/test_pricing_pipeline.py`).

Verifica:
1. Anonimización PII (`scrub_pii`) y causalidad estricta de `compute_decayed_psi` (sin fuga futura).
2. Invariantes económicos del optimizador `TelcoLTVOptimizer`: bandas +/- 15%, techo de churn
   y monotonicidad por PSI (el segmento crítico recibe menor precio óptimo que el inelástico).
3. Contrato de la API FastAPI (`POST /recommend-price`).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from odysseus_nlp.absa_extractor import scrub_pii
from odysseus_nlp.build_psi_features import compute_decayed_psi, compute_ticket_signal
from src.optimization.ltv_optimizer import TelcoLTVOptimizer
from src.serving.app import app


def test_scrub_pii_masks_sensitive_tokens() -> None:
    raw = "Hola, mi correo es juan.perez@mail.com, tel 809-555-1234 y cuenta 1092837465."
    cleaned = scrub_pii(raw)
    assert "juan.perez@mail.com" not in cleaned
    assert "809-555-1234" not in cleaned
    assert "1092837465" not in cleaned
    assert "[EMAIL]" in cleaned and "[PHONE]" in cleaned and "[ACCOUNT_ID]" in cleaned


def test_decayed_psi_is_bounded_and_strictly_causal() -> None:
    base_ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    df = pd.DataFrame(
        [
            {
                "customer_id": 101,
                "event_timestamp": base_ts,
                "mentions_price": True,
                "price_sentiment": -1.0,
                "semantic_sim": 0.9,
                "competitor_threat": True,
            },
            {
                "customer_id": 101,
                "event_timestamp": base_ts + timedelta(days=60),
                "mentions_price": False,
                "price_sentiment": 0.0,
                "semantic_sim": 0.1,
                "competitor_threat": False,
            },
        ]
    )
    df["ticket_signal"] = compute_ticket_signal(df)
    res = compute_decayed_psi(df, half_life_days=30.0, alpha=1.2)

    assert ((res["psi_score"] >= 0.0) & (res["psi_score"] <= 1.0)).all()
    assert res.iloc[1]["psi_score"] < res.iloc[0]["psi_score"]

    df_with_future = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "customer_id": 101,
                        "event_timestamp": base_ts + timedelta(days=90),
                        "mentions_price": True,
                        "price_sentiment": -1.0,
                        "semantic_sim": 1.0,
                        "competitor_threat": True,
                        "ticket_signal": 1.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    res_future = compute_decayed_psi(df_with_future, half_life_days=30.0, alpha=1.2)
    assert res_future.iloc[0]["psi_score"] == res.iloc[0]["psi_score"]


def _mock_posterior(n_draws: int = 200) -> dict:
    rng = np.random.default_rng(7)
    return {
        "alpha": np.vstack([rng.normal(-3.0, 0.05, n_draws)]),
        "beta0": np.vstack([rng.normal(1.2, 0.05, n_draws)]),
        "beta1_psi": rng.normal(2.5, 0.05, n_draws),
        "delta_comp": rng.normal(1.0, 0.05, n_draws),
        "gamma_tenure": rng.normal(-0.3, 0.02, n_draws),
        "gamma_usage": rng.normal(-0.2, 0.02, n_draws),
    }


def test_ltv_optimizer_respects_bounds_churn_and_psi_monotonicity() -> None:
    optimizer = TelcoLTVOptimizer(
        posterior_params=_mock_posterior(),
        log_price_mean=np.log(50.0),
        monthly_discount_rate=0.01,
    )

    segments_df = pd.DataFrame(
        [
            {
                "segment_label": "Fiber_300 | Inelastico",
                "seg_idx": 0,
                "n_customers": 500,
                "current_price": 50.0,
                "marginal_cost": 15.0,
                "comp_price": 49.0,
                "psi_score": 0.05,
                "tenure_z": 0.0,
                "log_usage": 3.5,
            },
            {
                "segment_label": "Fiber_300 | Critico",
                "seg_idx": 0,
                "n_customers": 500,
                "current_price": 50.0,
                "marginal_cost": 15.0,
                "comp_price": 49.0,
                "psi_score": 0.90,
                "tenure_z": 0.0,
                "log_usage": 3.5,
            },
        ]
    )

    max_churn = 0.04
    report = optimizer.optimize_portfolio(
        segments_df, max_price_change_pct=0.15, max_portfolio_churn=max_churn
    )

    assert (report["optimal_price"] >= 50.0 * 0.85 - 1e-4).all()
    assert (report["optimal_price"] <= 50.0 * 1.15 + 1e-4).all()

    avg_churn = np.average(report["optimal_churn"], weights=report["n_customers"])
    assert avg_churn <= max_churn + 1e-4

    price_inelastic = report.loc[0, "optimal_price"]
    price_critical = report.loc[1, "optimal_price"]
    assert price_critical < price_inelastic


def test_fastapi_recommend_price_endpoint_contract() -> None:
    client = TestClient(app)
    response = client.post(
        "/recommend-price",
        json={
            "customer_id": 1042,
            "segment": "Familia_Convergente",
            "current_price_eur": 59.99,
            "customer_feedback_text": "My bill jumped again and I am switching to another carrier.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["sensitivity_tier"] == "Crítico"
    low, high = body["credible_interval_95"]
    assert low <= body["estimated_elasticity"] <= high
