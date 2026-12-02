r"""
Paso 3: Cálculo del $PSI_{it}$ con Decaimiento Exponencial y Exportación a Feast
(`odysseus_nlp/build_psi_features.py`).

Combina señales ABSA (`absa_extractor.py`) + similitud semántica (`semantic_scorer.py`):
    s_ij = 0.50 * I(price) * ((1 - sent)/2) + 0.30 * sim_Chroma + 0.20 * I(comp)
    PSI_it = 1 - exp(-alpha * sum_{t_j <= t} s_ij * exp(-lambda * (t - t_j)))
con vida media tau = 30 días (lambda = ln(2)/30) y exporta `data/customer_psi_features.parquet`
listo para Point-in-Time Joins en Feast.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from odysseus_nlp.absa_extractor import run_absa_batch
from odysseus_nlp.semantic_scorer import PriceSemanticScorer

DATA_DIR = PROJECT_ROOT / "data"


def compute_ticket_signal(df: pd.DataFrame) -> pd.Series:
    """Señal instantánea s_ij por ticket en [0, 1]."""
    price_flag = df["mentions_price"].astype(float)
    neg_sentiment = (1.0 - df["price_sentiment"].astype(float)) / 2.0
    comp_flag = df["competitor_threat"].astype(float)

    return (
        0.50 * (price_flag * neg_sentiment)
        + 0.30 * df["semantic_sim"].astype(float)
        + 0.20 * comp_flag
    )


def compute_decayed_psi(
    df: pd.DataFrame, half_life_days: float = 30.0, alpha: float = 1.2
) -> pd.DataFrame:
    """
    Calcula el PSI acumulado con decaimiento exponencial de forma estrictamente causal
    (solo utiliza tickets con timestamp <= t).
    """
    df = df.sort_values(["customer_id", "event_timestamp"]).copy()
    lam = np.log(2.0) / half_life_days

    psi_values = []
    ticket_count_90d = []

    for _, group in df.groupby("customer_id", sort=False):
        times = group["event_timestamp"].astype("int64").to_numpy() / 1e9 / 86400.0
        signals = group["ticket_signal"].to_numpy()
        price_flags = group["mentions_price"].astype(int).to_numpy()

        decayed_sum = 0.0
        prev_t = times[0]

        for idx, (t, s) in enumerate(zip(times, signals)):
            dt = max(t - prev_t, 0.0)
            decayed_sum = decayed_sum * np.exp(-lam * dt) + s
            psi = 1.0 - np.exp(-alpha * decayed_sum)
            psi_values.append(float(np.round(psi, 4)))

            mask_90d = (times[: idx + 1] >= (t - 90.0)) & (times[: idx + 1] <= t)
            ticket_count_90d.append(int(price_flags[: idx + 1][mask_90d].sum()))
            prev_t = t

    df["psi_score"] = psi_values
    df["price_tickets_90d"] = ticket_count_90d
    return df


def build_pipeline(
    input_path: Path = DATA_DIR / "raw_support_tickets.csv",
    output_parquet: Path = DATA_DIR / "customer_psi_features.parquet",
) -> pd.DataFrame:
    """Execute ABSA + Semantic Scoring + Exponentially Decayed PSI and write Feast Parquet."""
    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    if str(input_path).endswith(".csv") and Path(input_path).exists():
        raw_df = pd.read_csv(input_path)
    else:
        raw_df = pd.read_parquet(DATA_DIR / "customer_feedback_nlp.parquet")

    raw_df.columns = [c.strip() for c in raw_df.columns]
    ts_col = "created_at" if "created_at" in raw_df.columns else "event_timestamp"
    raw_df["event_timestamp"] = pd.to_datetime(raw_df[ts_col], utc=True)
    if "ticket_id" not in raw_df.columns:
        raw_df["ticket_id"] = [f"TKT-{i:06d}" for i in range(1, len(raw_df) + 1)]
    if "text" not in raw_df.columns and "feedback_text" in raw_df.columns:
        raw_df["text"] = raw_df["feedback_text"]

    records = raw_df[["ticket_id", "text"]].to_dict(orient="records")
    try:
        asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            absa_results = pool.submit(
                asyncio.run, run_absa_batch(records, max_concurrency=4)
            ).result()
    except RuntimeError:
        absa_results = asyncio.run(run_absa_batch(records, max_concurrency=4))
    absa_df = pd.DataFrame(absa_results)

    scorer = PriceSemanticScorer(persist_dir=DATA_DIR / "chroma_odysseus")
    raw_df["semantic_sim"] = scorer.score_texts(raw_df["text"].astype(str).tolist())

    merged = raw_df.merge(absa_df, on="ticket_id", how="left")
    merged["ticket_signal"] = compute_ticket_signal(merged)
    final_df = compute_decayed_psi(merged, half_life_days=30.0, alpha=1.2)

    feature_cols = [
        "customer_id",
        "event_timestamp",
        "psi_score",
        "price_tickets_90d",
        "price_sentiment",
        "semantic_sim",
        "competitor_threat",
        "mentions_price",
        "primary_topic",
        "true_psi_latent",
    ]
    available_cols = [c for c in feature_cols if c in final_df.columns]
    feast_df = final_df[available_cols].copy()
    feast_df["created"] = datetime.now(timezone.utc)
    feast_df["competitor_threat"] = feast_df["competitor_threat"].astype(int)
    feast_df["mentions_price"] = feast_df["mentions_price"].astype(int)

    feast_df.to_parquet(output_parquet, index=False)
    print(f"[PSI Builder] Exportadas {len(feast_df)} filas de PSI a {output_parquet}")
    return feast_df


if __name__ == "__main__":
    build_pipeline()
