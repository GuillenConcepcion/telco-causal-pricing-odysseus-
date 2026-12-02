"""
Agente Deep Research de Tarifas Competidoras (`odysseus_nlp/competitor_agent.py`).

Analiza el mercado de tarifas de telecomunicaciones (`competitor_tariffs.parquet`)
usando un ciclo ReAct (*Thought -> Action -> Observation -> Synthesis*) para
generar cotas de precio competitivo (*Price Ceiling / Floor*) que alimentan al
Optimizador de LTV y al Feature Store.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class CompetitorPricingAgent:
    """ReAct-inspired market intelligence agent monitoring competitor Telco tariffs."""

    def __init__(self, tariffs_parquet: Path = DATA_DIR / "competitor_tariffs.parquet") -> None:
        self.tariffs_parquet = tariffs_parquet

    def analyze_market_benchmarks(self) -> Dict[str, Any]:
        """
        Execute ReAct market synthesis across Telco segments and return
        recommended competitive price guardrails.
        """
        df = pd.read_parquet(self.tariffs_parquet)
        df.columns = [c.strip() for c in df.columns]
        latest_ts = df["event_timestamp"].max()
        latest_df = df[df["event_timestamp"] == latest_ts].copy()

        trace: List[Dict[str, str]] = [
            {
                "step": "Thought_1",
                "content": "Inspeccionar el último corte temporal de tarifas competidoras por segmento Telco.",
            },
            {
                "step": "Action_1",
                "content": f"Query({self.tariffs_parquet.name}, event_timestamp={latest_ts})",
            },
        ]

        segment_guardrails: Dict[str, Dict[str, Any]] = {}
        for _, row in latest_df.iterrows():
            seg = str(row["segment"])
            comp_p = float(row["competitor_avg_price_eur"])
            promo = bool(row["competitor_promo_active"])
            # If competitor runs an active promo, tighten upper price multiplier
            max_premium_ratio = 1.12 if promo else 1.22
            segment_guardrails[seg] = {
                "competitor_avg_price_eur": round(comp_p, 2),
                "competitor_promo_active": promo,
                "recommended_max_price_eur": round(comp_p * max_premium_ratio, 2),
                "recommended_min_price_eur": round(comp_p * 0.80, 2),
            }

        trace.append(
            {
                "step": "Observation_1",
                "content": f"Benchmark extraído para {len(segment_guardrails)} segmentos.",
            }
        )
        trace.append(
            {
                "step": "Synthesis",
                "content": "Guardarraíles competitivos calibrados para evitar fuga por sobreprecio.",
            }
        )

        return {
            "reference_timestamp": str(latest_ts),
            "segment_guardrails": segment_guardrails,
            "react_trace": trace,
        }


if __name__ == "__main__":
    agent = CompetitorPricingAgent()
    print(agent.analyze_market_benchmarks())
