"""
Definición declarativa de Entidades y FeatureViews de Feast para
Pricing Causal Telco (`feature_repo/telco_features.py`).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

TELCO_PANEL_PARQUET = DATA_DIR / "telco_panel.parquet"
COMPETITOR_PARQUET = DATA_DIR / "competitor_tariffs.parquet"

ENTITIES_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "customer",
        "join_key": "customer_id",
        "value_type": "INT64",
        "description": "Identificador único del suscriptor Telco.",
    },
    {
        "name": "segment",
        "join_key": "segment",
        "value_type": "STRING",
        "description": "Segmento comercial (Residencial_Basico, Familia_Convergente, PyME_Pro).",
    },
]

FEATURE_VIEWS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "customer_pricing_profile_fv",
        "entities": ["customer_id"],
        "ttl_seconds": int(timedelta(days=60).total_seconds()),
        "offline_source_path": str(TELCO_PANEL_PARQUET),
        "timestamp_field": "event_timestamp",
        "created_timestamp_field": "created_timestamp",
        "online": True,
        "features": [
            {"name": "tenure_months", "dtype": "Int64", "description": "Antigüedad del cliente en meses."},
            {"name": "price_eur", "dtype": "Float32", "description": "Tarifa mensual actual (EUR)."},
            {"name": "marginal_cost_eur", "dtype": "Float32", "description": "Costo marginal de red y servicio (EUR)."},
            {"name": "nlp_psi_score", "dtype": "Float32", "description": "Índice de Sensibilidad al Precio extraído por Odysseus NLP (0-1)."},
            {"name": "data_usage_gb", "dtype": "Float32", "description": "Consumo mensual de datos en GB."},
        ],
    },
    {
        "name": "market_competitor_fv",
        "entities": ["segment"],
        "ttl_seconds": int(timedelta(days=45).total_seconds()),
        "offline_source_path": str(COMPETITOR_PARQUET),
        "timestamp_field": "event_timestamp",
        "created_timestamp_field": "created_timestamp",
        "online": True,
        "features": [
            {"name": "competitor_avg_price_eur", "dtype": "Float32", "description": "Precio medio de la competencia por segmento."},
            {"name": "competitor_promo_active", "dtype": "Int64", "description": "Indicador de promoción agresiva activa."},
            {"name": "market_wholesale_cost_idx", "dtype": "Float32", "description": "Índice exógeno de costo mayorista (Instrumento IV)."},
        ],
    },
]

try:
    from feast import Entity, FeatureService, FeatureView, Field, FileSource
    from feast.types import Float32, Int64

    customer = Entity(name="customer", join_keys=["customer_id"], description="Suscriptor Telco")
    segment = Entity(name="segment", join_keys=["segment"], description="Segmento comercial")

    panel_source = FileSource(
        name="telco_panel_source",
        path="../data/telco_panel.parquet",
        timestamp_field="event_timestamp",
        created_timestamp_column="created_timestamp",
    )
    competitor_source = FileSource(
        name="competitor_tariffs_source",
        path="../data/competitor_tariffs.parquet",
        timestamp_field="event_timestamp",
        created_timestamp_column="created_timestamp",
    )

    customer_pricing_profile_fv = FeatureView(
        name="customer_pricing_profile_fv",
        entities=[customer],
        ttl=timedelta(days=60),
        schema=[
            Field(name="tenure_months", dtype=Int64),
            Field(name="price_eur", dtype=Float32),
            Field(name="marginal_cost_eur", dtype=Float32),
            Field(name="nlp_psi_score", dtype=Float32),
            Field(name="data_usage_gb", dtype=Float32),
        ],
        online=True,
        source=panel_source,
    )

    market_competitor_fv = FeatureView(
        name="market_competitor_fv",
        entities=[segment],
        ttl=timedelta(days=45),
        schema=[
            Field(name="competitor_avg_price_eur", dtype=Float32),
            Field(name="competitor_promo_active", dtype=Int64),
            Field(name="market_wholesale_cost_idx", dtype=Float32),
        ],
        online=True,
        source=competitor_source,
    )

    telco_pricing_service = FeatureService(
        name="telco_causal_pricing_v1",
        features=[customer_pricing_profile_fv, market_competitor_fv],
    )
except ImportError:
    pass
