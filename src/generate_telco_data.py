"""
Generador de Datos Sintéticos Calibrados (`src/generate_telco_data.py`).

Construye un Proceso Generador de Datos (DGP) econométricamente realista con:
- Endogeneidad simulada (confusor no observado U_i correlacionado negativamente con el precio).
- Variable instrumental exógena (`cost_shock_iv`).
- Heterogeneidad real por sensibilidad al precio (`latent_psi`, beta1 = 2.2).
- Doble salida: `data/billing_panel.parquet` y `data/raw_support_tickets.csv`.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

TICKET_TEMPLATES = {
    "high_psi": [
        "My monthly bill jumped again this month. Way too expensive, I am switching to another carrier.",
        "Why did my fiber plan rate increase without notice? Competitor X offers the same speed for less.",
        "I want to cancel my subscription because the price keeps going up every quarter.",
        "Mi factura subió demasiado este mes, la competencia ofrece el mismo plan mucho más barato.",
    ],
    "med_psi": [
        "Can you explain the extra charges on my latest invoice? The bill looks higher than expected.",
        "Is there any loyalty discount available? My current plan feels a bit pricey.",
        "Quisiera revisar mi tarifa mensual, estoy evaluando bajar a un plan más económico.",
    ],
    "low_psi": [
        "My router keeps disconnecting in the evenings, please check the line signal.",
        "Need help configuring port forwarding on my home fiber modem.",
        "El servicio de internet estuvo lento hoy en la mañana, ¿hay mantenimiento en mi zona?",
        "How can I activate international roaming for my upcoming trip?",
    ],
}

PLANS: Dict[str, Dict[str, float]] = {
    "Mobile_Basic": {"base_price": 29.99, "cost": 9.0, "alpha": -2.4, "beta0": 1.8},
    "Fiber_300": {"base_price": 49.99, "cost": 15.0, "alpha": -2.8, "beta0": 1.4},
    "Fiber_500": {"base_price": 64.99, "cost": 18.0, "alpha": -3.1, "beta0": 1.1},
    "Convergent_Pro": {"base_price": 89.99, "cost": 26.0, "alpha": -3.4, "beta0": 0.9},
}


def generate_telco_datasets(
    n_customers: int = 1200, n_months: int = 6, seed: int = 42
) -> Dict[str, str | int | float]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    now = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    plan_names = list(PLANS.keys())

    customer_ids = np.arange(1001, 1001 + n_customers)
    assigned_plans = rng.choice(plan_names, size=n_customers, p=[0.30, 0.35, 0.20, 0.15])
    tenure_base = rng.integers(1, 48, size=n_customers)
    latent_psi = rng.beta(a=1.2, b=3.5, size=n_customers)
    unobserved_u = rng.normal(0.0, 0.6, size=n_customers)

    billing_rows = []
    ticket_rows = []
    ticket_counter = 1

    true_beta1_psi = 2.2
    true_delta_comp = 1.3
    true_gamma_tenure = -0.35
    true_gamma_usage = -0.25

    for m in range(n_months, 0, -1):
        bill_ts = now - timedelta(days=30 * m)
        month_cost_shock = rng.normal(0.0, 0.08, size=n_customers)
        comp_multiplier = float(np.exp(rng.normal(0.0, 0.03)))

        for i, cid in enumerate(customer_ids):
            plan = str(assigned_plans[i])
            cfg = PLANS[plan]
            tenure = int(tenure_base[i] + (n_months - m))
            usage_gb = float(np.round(rng.lognormal(mean=3.5, sigma=0.7), 1))

            log_p_noise = (
                0.75 * month_cost_shock[i]
                - 0.06 * unobserved_u[i]
                + rng.normal(0.0, 0.03)
            )
            price = float(np.round(cfg["base_price"] * np.exp(log_p_noise), 2))
            comp_price = float(np.round(cfg["base_price"] * 0.96 * comp_multiplier, 2))

            n_tickets = int(rng.choice([0, 1, 2], p=[0.65, 0.28, 0.07]))
            for _ in range(n_tickets):
                days_before = int(rng.integers(1, 28))
                t_ts = bill_ts - timedelta(days=days_before)

                if latent_psi[i] > 0.55 and rng.random() < 0.75:
                    text = str(rng.choice(TICKET_TEMPLATES["high_psi"]))
                elif latent_psi[i] > 0.25 and rng.random() < 0.55:
                    text = str(rng.choice(TICKET_TEMPLATES["med_psi"]))
                else:
                    text = str(rng.choice(TICKET_TEMPLATES["low_psi"]))

                ticket_rows.append(
                    {
                        "ticket_id": f"TKT-{ticket_counter:06d}",
                        "customer_id": int(cid),
                        "created_at": t_ts.isoformat(),
                        "text": text,
                        "true_psi_latent": round(float(latent_psi[i]), 4),
                    }
                )
                ticket_counter += 1

            log_p_centered = np.log(price) - np.log(50.0)
            log_rel_p = np.log(price / comp_price)
            tenure_z = (tenure - 24.0) / 14.0
            log_usage = np.log1p(usage_gb)

            eta = (
                cfg["alpha"]
                + (cfg["beta0"] + true_beta1_psi * latent_psi[i]) * log_p_centered
                + true_delta_comp * log_rel_p
                + true_gamma_tenure * tenure_z
                + true_gamma_usage * log_usage
                + unobserved_u[i]
            )
            p_churn = float(1.0 / (1.0 + np.exp(-eta)))
            churned = int(rng.random() < p_churn)

            billing_rows.append(
                {
                    "customer_id": int(cid),
                    "event_timestamp": bill_ts,
                    "plan_segment": plan,
                    "price": price,
                    "comp_price": comp_price,
                    "marginal_cost": cfg["cost"],
                    "cost_shock_iv": float(np.round(month_cost_shock[i], 5)),
                    "tenure_months": tenure,
                    "usage_gb": usage_gb,
                    "churned": churned,
                    "retained": 1 - churned,
                    "retain_prob_latent": round(1.0 - p_churn, 5),
                }
            )

    billing_df = pd.DataFrame(billing_rows)
    tickets_df = pd.DataFrame(ticket_rows)

    billing_path = DATA_DIR / "billing_panel.parquet"
    tickets_path = DATA_DIR / "raw_support_tickets.csv"

    billing_df.to_parquet(billing_path, index=False)
    tickets_df.to_csv(tickets_path, index=False)

    print(f"Panel de facturación generado: {len(billing_df)} filas -> {billing_path}")
    print(f"Tickets de soporte generados:  {len(tickets_df)} filas -> {tickets_path}")
    print(f"Tasa promedio de churn:        {billing_df['churned'].mean():.2%}")

    return {
        "billing_panel_parquet": str(billing_path),
        "raw_support_tickets_csv": str(tickets_path),
        "n_billing_rows": len(billing_df),
        "n_tickets": len(tickets_df),
        "churn_rate_percent": round(float(billing_df["churned"].mean() * 100.0), 2),
    }


if __name__ == "__main__":
    generate_telco_datasets()
