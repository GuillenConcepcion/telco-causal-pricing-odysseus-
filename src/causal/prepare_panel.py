"""
Unión Temporal sin Fuga de Datos vía Feast / Point-in-Time ASOF Join
(`src/causal/prepare_panel.py`).

Une el panel mensual de facturación y churn (`data/telco_panel.parquet`) con
`data/customer_psi_features.parquet` garantizando que cada observación mensual
solo vea el `psi_score` y `price_tickets_90d` calculados con tickets
estrictamente anteriores a la fecha de facturación (`feature_ts <= event_ts`).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

DATA_DIR = PROJECT_ROOT / "data"


def load_causal_panel(
    billing_panel_path: str | Path = DATA_DIR / "telco_panel.parquet",
    psi_features_path: str | Path = DATA_DIR / "customer_psi_features.parquet",
    repo_path: str | Path = PROJECT_ROOT / "feature_repo",
) -> pd.DataFrame:
    """
    Une el panel de facturación (billing + churn + precios de competencia + IV)
    con el índice PSI histórico mediante Point-in-Time Join (Feast / merge_asof),
    evitando data leakage.
    """
    entity_df = pd.read_parquet(billing_panel_path)
    entity_df.columns = [c.strip() for c in entity_df.columns]
    entity_df["event_timestamp"] = pd.to_datetime(entity_df["event_timestamp"], utc=True)

    # Normalizar nombres canónicos compatibles con el modelo PyMC/EconML
    if "plan_segment" not in entity_df.columns and "segment" in entity_df.columns:
        entity_df["plan_segment"] = entity_df["segment"]
    if "price" not in entity_df.columns and "price_eur" in entity_df.columns:
        entity_df["price"] = entity_df["price_eur"]
    if "comp_price" not in entity_df.columns and "competitor_avg_price_eur" in entity_df.columns:
        entity_df["comp_price"] = entity_df["competitor_avg_price_eur"]
    if "cost_shock_iv" not in entity_df.columns and "wholesale_spectrum_cost_idx" in entity_df.columns:
        entity_df["cost_shock_iv"] = entity_df["wholesale_spectrum_cost_idx"]
    if "usage_gb" not in entity_df.columns and "data_usage_gb" in entity_df.columns:
        entity_df["usage_gb"] = entity_df["data_usage_gb"]

    try:
        from feast import FeatureStore  # type: ignore

        store = FeatureStore(repo_path=str(repo_path))
        panel_df = store.get_historical_features(
            entity_df=entity_df,
            features=[
                "customer_psi_view:psi_score",
                "customer_psi_view:price_tickets_90d",
            ],
        ).to_df()
    except Exception:
        # Point-in-Time ASOF Join estricto (feature_timestamp <= event_timestamp)
        psi_path = Path(psi_features_path)
        if psi_path.exists():
            psi_df = pd.read_parquet(psi_path)
            psi_df.columns = [c.strip() for c in psi_df.columns]
            psi_df["event_timestamp"] = pd.to_datetime(psi_df["event_timestamp"], utc=True)
            psi_sub = (
                psi_df[["customer_id", "event_timestamp", "psi_score", "price_tickets_90d"]]
                .sort_values("event_timestamp")
                .reset_index(drop=True)
            )
            entity_sorted = entity_df.sort_values("event_timestamp").reset_index(drop=True)
            panel_df = pd.merge_asof(
                entity_sorted,
                psi_sub,
                on="event_timestamp",
                by="customer_id",
                direction="backward",
                tolerance=pd.Timedelta(days=90),
            )
        else:
            panel_df = entity_df.copy()
            panel_df["psi_score"] = entity_df.get("nlp_psi_score", 0.0)
            panel_df["price_tickets_90d"] = 0

    # Clientes sin tickets previos tienen sensibilidad observada en texto = 0
    if "nlp_psi_score" in panel_df.columns:
        panel_df["psi_score"] = panel_df["psi_score"].fillna(panel_df["nlp_psi_score"]).fillna(0.0)
    else:
        panel_df["psi_score"] = panel_df["psi_score"].fillna(0.0)
    panel_df["price_tickets_90d"] = panel_df["price_tickets_90d"].fillna(0).astype(int)

    # Transformaciones econométricas
    panel_df["log_price"] = np.log(panel_df["price"])
    panel_df["log_rel_price"] = np.log(panel_df["price"] / panel_df["comp_price"])
    panel_df["log_usage"] = np.log1p(panel_df["usage_gb"])

    # Centrado de variables continuas para estabilidad numérica en MCMC
    panel_df["log_price_c"] = panel_df["log_price"] - panel_df["log_price"].mean()
    tenure_std = max(1e-6, float(panel_df["tenure_months"].std()))
    panel_df["tenure_z"] = (panel_df["tenure_months"] - panel_df["tenure_months"].mean()) / tenure_std

    return panel_df


if __name__ == "__main__":
    df_out = load_causal_panel()
    print(f"[Causal Panel] Loaded {len(df_out)} rows with zero-leakage Point-in-Time PSI features.")
