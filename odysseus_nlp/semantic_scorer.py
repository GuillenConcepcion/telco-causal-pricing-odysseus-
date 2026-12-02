"""
Paso 2: Puntuación Semántica con ChromaDB y Embeddings Locales (`odysseus_nlp/semantic_scorer.py`).

Replica la capa de memoria vectorial de **Odysseus**: genera embeddings locales con
`nomic-embed-text` vía Ollama y mide la similitud coseno en ChromaDB contra un
conjunto ancla de quejas de cancelación por precio, con fallback determinista TF-IDF
cuando Ollama/ChromaDB están en modo offline.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EMBED_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"

PRICE_CHURN_ANCHORS = [
    "My monthly bill increased without notice and I want to cancel my plan.",
    "This service is way too expensive compared to other telecom providers.",
    "I am switching to a cheaper carrier because the rates keep going up.",
    "Mi factura subió demasiado este mes, quiero dar de baja el servicio.",
    "La competencia me ofrece el mismo plan de internet y móvil por menos dinero.",
    "La factura subio otro 8% este mes y la competencia ofrece fibra mas barata.",
    "Demasiado caro para los megas contratados, estoy evaluando portabilidad.",
]


class PriceSemanticScorer:
    """Computes cosine similarity in [0, 1] against Telco price-churn anchors."""

    def __init__(self, persist_dir: str | Path = "./data/chroma_odysseus") -> None:
        self.persist_dir = str(persist_dir)
        self.collection: Any = None
        self._tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._anchor_matrix = self._tfidf_vectorizer.fit_transform(PRICE_CHURN_ANCHORS)

        if os.environ.get("ODYSSEUS_OFFLINE_MODE", "1") != "1":
            try:
                import chromadb  # type: ignore

                client = chromadb.PersistentClient(path=self.persist_dir)
                self.collection = client.get_or_create_collection(
                    name="price_churn_anchors",
                    metadata={"hnsw:space": "cosine"},
                )
                self._init_anchors()
            except Exception:
                self.collection = None

    def _get_embedding(self, text: str) -> List[float]:
        resp = httpx.post(
            EMBED_URL,
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=10.0,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]

    def _init_anchors(self) -> None:
        if self.collection is not None and self.collection.count() == 0:
            embeddings = [self._get_embedding(a) for a in PRICE_CHURN_ANCHORS]
            self.collection.add(
                ids=[f"anchor_{i}" for i in range(len(PRICE_CHURN_ANCHORS))],
                documents=PRICE_CHURN_ANCHORS,
                embeddings=embeddings,
            )

    def score_texts(self, texts: List[str]) -> List[float]:
        """Devuelve similitud coseno en [0, 1] contra el ancla más cercana."""
        if self.collection is not None:
            try:
                scores: List[float] = []
                for text in texts:
                    emb = self._get_embedding(text)
                    res = self.collection.query(query_embeddings=[emb], n_results=1)
                    cosine_dist = res["distances"][0][0]
                    scores.append(float(np.clip(1.0 - cosine_dist, 0.0, 1.0)))
                return scores
            except Exception:
                pass

        # Deterministic offline cosine similarity fallback via character/word n-grams
        text_vecs = self._tfidf_vectorizer.transform(texts)
        sim_matrix = cosine_similarity(text_vecs, self._anchor_matrix)
        max_sims = np.max(sim_matrix, axis=1)
        return [round(float(np.clip(s, 0.0, 1.0)), 4) for s in max_sims]
