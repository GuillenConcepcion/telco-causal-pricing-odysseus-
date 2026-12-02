"""
Kernel compartido de Retención Mensual y LTV a 12 Meses (`src/causal/retention_kernel.py`).

Centraliza la función logística causal modulada por el Price Sensitivity Index (PSI_NLP)
y el cálculo de Valor Esperado Neto (LTV EBITDA) para evitar divergencia numérica entre
el optimizador SLSQP, el artefacto prescriptivo y la API de simulación contrafactual.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import numpy as np


def predict_monthly_retention_prob(
    price: float,
    base_price: float,
    comp_price: float,
    alpha_s: float,
    beta_s: float,
    psi_score: float,
    psi_gamma: float,
    comp_cross: float,
    tenure_slope: float,
    avg_tenure_years: float,
) -> float:
    """Predict monthly retention probability under causal price elasticity modulated by PSI."""
    log_p = np.log(max(1.0, price) / max(1.0, base_price))
    log_c = np.log(max(1.0, price) / max(1.0, comp_price))
    eff_beta = beta_s * (1.0 + psi_gamma * (psi_score - 0.42))
    logit = (
        alpha_s
        + eff_beta * log_p
        + comp_cross * log_c
        + tenure_slope * avg_tenure_years
        - 0.65 * psi_score
    )
    logit = float(np.clip(logit, -15.0, 15.0))
    return float(1.0 / (1.0 + np.exp(-logit)))


def compute_expected_ltv(
    price: float,
    marginal_cost_eur: float,
    retention_prob: float,
    horizon_months: int = 12,
    monthly_incentive_cost_eur: float = 0.0,
) -> float:
    """Compute expected net EBITDA LTV over `horizon_months` given monthly retention probability."""
    active_months = sum(retention_prob ** m for m in range(1, horizon_months + 1))
    return float((price - marginal_cost_eur - monthly_incentive_cost_eur) * active_months)
