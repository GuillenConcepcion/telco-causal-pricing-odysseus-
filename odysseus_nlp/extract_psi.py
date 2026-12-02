"""
Extractor de Índice de Sensibilidad al Precio (PSI_NLP) vía Ollama/Odysseus + ChromaDB
(`odysseus_nlp/extract_psi.py`).

Implementa extracción ABSA estructurada con:
1. Cliente HTTP hacia **Ollama** (`http://localhost:11434/api/generate`) usando el prompt
   canónico `odysseus_nlp/prompts/absa_pricing_prompt.md`.
2. Indexación y búsqueda semántica en **ChromaDB** (con fallback determinista en memoria
   cuando `chromadb` o `Ollama` no están activos, cumpliendo la regla Odysseus de
   degeneración elegante offline).
3. Persistencia de los scores extraídos en `data/nlp_psi_scores.parquet` para su
   ingestión por Feast y los modelos causales.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "absa_pricing_prompt.md"
DATA_DIR = PROJECT_ROOT / "data"


class OdysseusPSIClient:
    """
    Hybrid ABSA Price Sensitivity Index (PSI_NLP) extractor using Ollama LLM +
    ChromaDB vector memory, with deterministic lexical-semantic offline fallback.
    """

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434/api/generate",
        model_name: str = "llama3.1:8b",
        chroma_persist_dir: Optional[Path] = None,
    ) -> None:
        self.ollama_url = ollama_url
        self.model_name = model_name
        self.prompt_template = (
            PROMPT_PATH.read_text(encoding="utf-8")
            if PROMPT_PATH.exists()
            else "Extract price_sensitivity_index in [0, 1] as JSON."
        )
        self.chroma_dir = chroma_persist_dir or (DATA_DIR / "chroma_absa_store")
        self._chroma_collection = self._init_chroma()
        self._in_memory_vectors: List[Dict[str, Any]] = []

    def _init_chroma(self) -> Any:
        if os.environ.get("ODYSSEUS_ENABLE_CHROMA", "0") != "1":
            return None
        try:
            import chromadb  # type: ignore

            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.chroma_dir))
            return client.get_or_create_collection(name="telco_absa_pricing")
        except Exception:
            return None

    def _call_ollama(self, feedback_text: str) -> Optional[Dict[str, Any]]:
        """Query local Ollama server if reachable; return None on offline/timeout."""
        if os.environ.get("ODYSSEUS_OFFLINE_MODE", "1") == "1":
            return None
        payload = json.dumps(
            {
                "model": self.model_name,
                "prompt": f"{self.prompt_template}\n\nTexto cliente:\n{feedback_text}",
                "stream": False,
                "format": "json",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.ollama_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return json.loads(body.get("response", "{}"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
            return None

    @staticmethod
    def _deterministic_absa_fallback(feedback_text: str) -> Dict[str, Any]:
        """
        Deterministic offline ABSA scorer calibrated for Spanish Telco pricing feedback.
        """
        t = feedback_text.lower()
        high_patterns = [
            r"subi[oó]", r"caro", r"competencia", r"portabilidad",
            r"recargos", r"barata", r"aument", r"cancelar",
            r"jumped", r"expensive", r"switching", r"carrier", r"bill",
        ]
        low_patterns = [
            r"justo", r"excelente", r"compensan", r"sla", r"estable", r"soporte",
        ]
        mod_patterns = [r"ajustado", r"descuento", r"fidelidad", r"aunque"]

        high_hits = sum(1 for p in high_patterns if re.search(p, t))
        low_hits = sum(1 for p in low_patterns if re.search(p, t))
        mod_hits = sum(1 for p in mod_patterns if re.search(p, t))

        raw_score = 0.42 + 0.18 * high_hits + 0.05 * mod_hits - 0.14 * low_hits
        psi_score = round(float(np.clip(raw_score, 0.08, 0.95)), 4)

        aspects: List[str] = []
        if re.search(r"subi[oó]|caro|recargos|ajustado", t):
            aspects.append("price_hike")
        if re.search(r"competencia|portabilidad|barata", t):
            aspects.append("competitor_offer")
        if re.search(r"cobertura|fibra|5g|estable", t):
            aspects.append("network_quality")
        if re.search(r"soporte|sla", t):
            aspects.append("support_sla")
        if re.search(r"fidelidad|descuento", t):
            aspects.append("loyalty_discount")

        if psi_score >= 0.60:
            label = "PRICE_HIGH_SENSITIVITY"
        elif psi_score >= 0.35:
            label = "PRICE_MODERATE_SENSITIVITY"
        else:
            label = "VALUE_DRIVEN_LOW_SENSITIVITY"

        mentions_price = bool(re.search(r"subi[oó]|caro|recargos|precio|factura|cuota|ajustado|descuento", t))
        competitor_threat = bool(re.search(r"competencia|portabilidad|barata|otra operadora", t))
        # Polarity S_it in [-1, 1]: negative when complaining about price, positive when praising value
        sentiment_polarity = round(float(np.clip(1.0 - 2.0 * psi_score, -1.0, 1.0)), 4)

        return {
            "mentions_price": mentions_price,
            "price_sentiment_polarity": sentiment_polarity,
            "competitor_threat": competitor_threat,
            "price_sensitivity_index": psi_score,
            "absa_label": label,
            "aspects_detected": aspects or ["general_tariff"],
            "extraction_engine": "odysseus_deterministic_absa_fallback",
        }

    def extract_single(
        self, customer_id: int, feedback_text: str
    ) -> Dict[str, Any]:
        """Extract ABSA price sensitivity and index it into ChromaDB / vector store."""
        llm_res = self._call_ollama(feedback_text)
        if llm_res and "price_sensitivity_index" in llm_res:
            result = {
                "price_sensitivity_index": float(
                    np.clip(float(llm_res["price_sensitivity_index"]), 0.0, 1.0)
                ),
                "absa_label": str(llm_res.get("absa_label", "PRICE_MODERATE_SENSITIVITY")),
                "aspects_detected": list(llm_res.get("aspects_detected", [])),
                "extraction_engine": f"ollama:{self.model_name}",
            }
        else:
            result = self._deterministic_absa_fallback(feedback_text)

        record = {
            "customer_id": int(customer_id),
            "feedback_text": feedback_text,
            **result,
        }
        self._in_memory_vectors.append(record)

        if self._chroma_collection is not None:
            try:
                self._chroma_collection.upsert(
                    ids=[f"cust-{customer_id}"],
                    documents=[feedback_text],
                    metadatas=[
                        {
                            "customer_id": int(customer_id),
                            "psi_score": result["price_sensitivity_index"],
                            "absa_label": result["absa_label"],
                        }
                    ],
                )
            except Exception:
                pass

        return record

    def batch_extract_and_save(
        self,
        feedback_parquet: Path = DATA_DIR / "customer_feedback_nlp.parquet",
        output_parquet: Path = DATA_DIR / "nlp_psi_scores.parquet",
    ) -> pd.DataFrame:
        """Run ABSA extraction over all customer feedback records and persist Parquet."""
        df = pd.read_parquet(feedback_parquet)
        df.columns = [c.strip() for c in df.columns]
        extracted = [
            self.extract_single(int(row["customer_id"]), str(row["feedback_text"]))
            for _, row in df.iterrows()
        ]
        out_df = pd.DataFrame(extracted)
        out_df["event_timestamp"] = df["event_timestamp"].values
        out_df["true_psi_latent"] = df["true_psi_latent"].values
        out_df.to_parquet(output_parquet, index=False)
        return out_df


if __name__ == "__main__":
    client = OdysseusPSIClient()
    res_df = client.batch_extract_and_save()
    corr = float(res_df["price_sensitivity_index"].corr(res_df["true_psi_latent"], method="spearman"))
    print(f"[Odysseus NLP] Extracted {len(res_df)} ABSA PSI profiles | Spearman rho={corr:.4f}")
