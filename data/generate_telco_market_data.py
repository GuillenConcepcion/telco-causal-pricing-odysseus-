"""
Generador de Panel Longitudinal de Precios Telco y Datos de Mercado (`data/generate_telco_market_data.py`).

Construye datasets en formato Apache Parquet con causalidad estricta:
1. `data/telco_panel.parquet`: Panel cliente-mes (36 meses x 250 clientes = 9,000 filas)
   con precio mensual (`price_eur`), costo marginal (`marginal_cost_eur`),
   tasa de uso (`data_usage_gb`), antigüedad (`tenure_months`), segmento
   (`segment`: Residencial_Basico, Familia_Convergente, PyME_Pro),
   shock de costo instrumental exógeno (`wholesale_spectrum_cost_idx` - IV),
   índice de sensibilidad al precio NLP (`nlp_psi_score`), tarifa del competidor
   (`competitor_price_eur`) y respuesta observada (`churned`, `retained_prob`, `usage_volume`).
2. `data/customer_feedback_nlp.parquet`: Reseñas, tickets y transcripciones de call-center
   para extracción ABSA (*Aspect-Based Sentiment Analysis*) de sensibilidad al precio.
3. `data/competitor_tariffs.parquet`: Snapshot de tarifas de competidores para
   el Agente de Tarifas y Feast Feature Store.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def generate_telco_causal_datasets(
    n_customers: int = 250,
    n_months: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate synthetic longitudinal Telco panel, NLP feedback, and competitor market Parquet files."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    segments = ["Residencial_Basico", "Familia_Convergente", "PyME_Pro"]
    seg_probs = [0.42, 0.38, 0.20]
    # True structural price elasticities by segment (negative: higher price -> lower demand/retention)
    true_elasticity = {
        "Residencial_Basico": -1.65,
        "Familia_Convergente": -1.05,
        "PyME_Pro": -0.58,
    }
    seg_base_price = {
        "Residencial_Basico": 28.0,
        "Familia_Convergente": 49.0,
        "PyME_Pro": 79.0,
    }
    seg_marginal_cost = {
        "Residencial_Basico": 11.5,
        "Familia_Convergente": 18.0,
        "PyME_Pro": 26.0,
    }

    base_month = pd.Timestamp("2025-01-01T00:00:00Z")
    months = [base_month + pd.DateOffset(months=m) for m in range(n_months)]

    # Market competitor benchmark over time
    comp_rows = []
    for m_idx, m_ts in enumerate(months):
        for seg in segments:
            comp_price = seg_base_price[seg] * (1.0 + 0.03 * np.sin(m_idx / 4.0) + rng.normal(0.0, 0.02))
            comp_rows.append(
                {
                    "segment": seg,
                    "event_timestamp": m_ts,
                    "created_timestamp": m_ts,
                    "competitor_avg_price_eur": round(float(comp_price), 2),
                    "competitor_promo_active": int(rng.random() < 0.25),
                    "market_wholesale_cost_idx": round(float(1.0 + 0.015 * m_idx + rng.normal(0, 0.03)), 4),
                }
            )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.columns = [c.strip() for c in comp_df.columns]
    comp_path = DATA_DIR / "competitor_tariffs.parquet"
    comp_df.to_parquet(comp_path, index=False)

    # Customer-level traits + NLP feedback corpus
    cust_ids = np.arange(10001, 10001 + n_customers)
    cust_segments = rng.choice(segments, size=n_customers, p=seg_probs)
    cust_tenure_base = rng.integers(3, 60, size=n_customers)
    cust_nlp_psi = np.clip(rng.beta(2.2, 3.0, size=n_customers), 0.05, 0.95)

    feedback_templates_high = [
        "La factura subio otro 8% este mes y la competencia ofrece fibra mas barata.",
        "Demasiado caro para los megas contratados, estoy evaluando portabilidad.",
        "El precio de la tarifa convergente no justifica los recargos adicionales.",
    ]
    feedback_templates_mid = [
        "El servicio de red es estable, aunque el costo mensual esta algo ajustado.",
        "Buena cobertura 5G, pero agradeceria un descuento por fidelidad.",
    ]
    feedback_templates_low = [
        "Excelente soporte tecnico PyME y SLA garantizado, el precio es justo.",
        "La calidad de fibra simetrica y roaming incluido compensan totalmente la cuota.",
    ]

    nlp_rows = []
    for cid, seg, psi_val in zip(cust_ids, cust_segments, cust_nlp_psi):
        if psi_val >= 0.60:
            txt = str(rng.choice(feedback_templates_high))
            aspect_label = "PRICE_HIGH_SENSITIVITY"
        elif psi_val >= 0.35:
            txt = str(rng.choice(feedback_templates_mid))
            aspect_label = "PRICE_MODERATE_SENSITIVITY"
        else:
            txt = str(rng.choice(feedback_templates_low))
            aspect_label = "VALUE_DRIVEN_LOW_SENSITIVITY"
        nlp_rows.append(
            {
                "customer_id": int(cid),
                "segment": str(seg),
                "event_timestamp": months[-1],
                "feedback_text": txt,
                "true_psi_latent": round(float(psi_val), 4),
                "expected_absa_label": aspect_label,
            }
        )
    nlp_df = pd.DataFrame(nlp_rows)
    nlp_df.columns = [c.strip() for c in nlp_df.columns]
    nlp_path = DATA_DIR / "customer_feedback_nlp.parquet"
    nlp_df.to_parquet(nlp_path, index=False)

    # Longitudinal Panel with Exogenous Instrumental Variable (wholesale_spectrum_cost_idx)
    panel_rows = []
    comp_lookup = comp_df.set_index(["segment", "event_timestamp"])

    for m_idx, m_ts in enumerate(months):
        for c_i, cid in enumerate(cust_ids):
            seg = str(cust_segments[c_i])
            base_p = seg_base_price[seg]
            mc = seg_marginal_cost[seg]
            psi_i = float(cust_nlp_psi[c_i])
            tenure = int(cust_tenure_base[c_i] + m_idx)

            comp_row = comp_lookup.loc[(seg, m_ts)]
            comp_p = float(comp_row["competitor_avg_price_eur"])
            # Exogenous IV: wholesale spectrum & energy cost shock (affects price, not direct utility)
            iv_cost_shock = float(comp_row["market_wholesale_cost_idx"]) + float(rng.normal(0.0, 0.04))

            # Unobserved demand confounder u_it (e.g. seasonal business need)
            u_confounder = float(rng.normal(0.0, 0.15))

            # Observed price depends on base price, IV cost shock, competitor & confounder
            price_eur = base_p * (
                0.85
                + 0.18 * iv_cost_shock
                + 0.08 * (comp_p / base_p - 1.0)
                + 0.05 * u_confounder
                + rng.normal(0.0, 0.03)
            )
            price_eur = round(float(max(mc + 2.0, price_eur)), 2)

            # Structural heterogeneous elasticity modulated by NLP Price Sensitivity Index (PSI)
            beta_i = true_elasticity[seg] * (0.75 + 0.55 * psi_i)
            log_price_ratio = np.log(price_eur / base_p)

            # Demand / Retention probability (Log-log / Logit structural equation)
            logit_retain = (
                2.35
                + beta_i * log_price_ratio
                - 0.45 * np.log(price_eur / comp_p)
                + 0.018 * min(tenure, 48)
                - 0.65 * psi_i
                + 0.40 * u_confounder
                + rng.normal(0.0, 0.18)
            )
            retain_prob = float(1.0 / (1.0 + np.exp(-logit_retain)))
            churned = int(rng.random() > retain_prob)
            retained = 1 - churned

            # Data usage volume (GB) responding to price elasticity
            usage_gb = float(
                np.round(
                    max(
                        5.0,
                        45.0 * np.exp(0.35 * beta_i * log_price_ratio + 0.25 * u_confounder + rng.normal(0, 0.12)),
                    ),
                    2,
                )
            )

            panel_rows.append(
                {
                    "customer_id": int(cid),
                    "segment": seg,
                    "event_timestamp": m_ts,
                    "created_timestamp": m_ts,
                    "month_index": m_idx + 1,
                    "tenure_months": tenure,
                    "price_eur": price_eur,
                    "marginal_cost_eur": round(mc * (0.95 + 0.05 * iv_cost_shock), 2),
                    "competitor_avg_price_eur": comp_p,
                    "wholesale_spectrum_cost_idx": round(iv_cost_shock, 4),
                    "nlp_psi_score": round(psi_i, 4),
                    "data_usage_gb": usage_gb,
                    "retain_prob_latent": round(retain_prob, 5),
                    "retained": retained,
                    "churned": churned,
                    "true_elasticity": round(float(beta_i), 4),
                }
            )

    panel_df = pd.DataFrame(panel_rows)
    panel_df.columns = [c.strip() for c in panel_df.columns]
    panel_path = DATA_DIR / "telco_panel.parquet"
    panel_df.to_parquet(panel_path, index=False)

    return {
        "telco_panel_parquet": str(panel_path),
        "customer_feedback_parquet": str(nlp_path),
        "competitor_tariffs_parquet": str(comp_path),
        "n_panel_rows": len(panel_df),
        "n_customers": n_customers,
        "churn_rate_percent": round(float(panel_df["churned"].mean() * 100.0), 2),
    }


if __name__ == "__main__":
    stats_out = generate_telco_causal_datasets()
    print("[Data ETL] Telco Causal Pricing Parquet datasets generated:", stats_out)
