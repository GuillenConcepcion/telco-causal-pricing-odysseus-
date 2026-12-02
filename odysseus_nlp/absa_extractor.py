"""
Paso 1: Extractor ABSA Asíncrono con Salida Estructurada (`odysseus_nlp/absa_extractor.py`).

Incluye anonimización básica de PII (`scrub_pii`) antes de enviar el texto al LLM
local en Ollama (`qwen2.5:7b`), control de concurrencia con `asyncio.Semaphore`,
validación estricta de esquema mediante Pydantic (`PriceABSA`) y fallback
léxico-semántico determinista cuando el servidor Ollama no está activo.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Dict, List

import httpx
import numpy as np
from pydantic import BaseModel, Field

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:7b"


class PriceABSA(BaseModel):
    mentions_price: bool = Field(
        description="True si el texto menciona precio, factura, cobro, aumento o tarifa."
    )
    price_sentiment: float = Field(
        ge=-1.0,
        le=1.0,
        description="Sentimiento hacia el precio: -1.0 (muy negativo) a 1.0 (muy positivo). 0.0 si no aplica.",
    )
    competitor_threat: bool = Field(
        description="True si menciona irse a otro operador o compara con tarifas de la competencia."
    )
    primary_topic: str = Field(
        description="Categoría principal: billing_shock, network_quality, plan_downgrade, general_support."
    )


SYSTEM_PROMPT = (
    "Eres un analista econométrico de telecomunicaciones. "
    "Analiza el ticket del cliente y extrae estrictamente las señales de sensibilidad al precio. "
    "No penalices quejas puramente técnicas (ej. caída de señal) como sentimiento negativo de precio "
    "a menos que el cliente cuestione lo que paga por el servicio."
)


def scrub_pii(text: str) -> str:
    """Elimina teléfonos, correos y números de cuenta antes del procesamiento NLP."""
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "[EMAIL]", text)
    text = re.sub(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", "[PHONE]", text)
    text = re.sub(r"\b\d{8,16}\b", "[ACCOUNT_ID]", text)
    return text.strip()


def _deterministic_absa_fallback(clean_text: str) -> PriceABSA:
    """Fallback determinista offline cuando Ollama no está levantado localmente."""
    t = clean_text.lower()
    mentions_price = bool(
        re.search(
            r"subi[oó]|caro|recargos|precio|factura|cuota|ajustado|descuento|tarifa|cobro|"
            r"expensive|bill|invoice|charges|pricey|rate|price|loyalty|econ[oó]mico",
            t,
        )
    )
    competitor_threat = bool(
        re.search(
            r"competencia|portabilidad|barat[ao]|otra operadora|cheaper|switching|carrier|competitor|cancel",
            t,
        )
    )

    neg_hits = sum(
        1
        for p in [
            r"subi[oó]", r"caro", r"recargos", r"portabilidad", r"barat[ao]",
            r"expensive", r"increased", r"cancel", r"jumped", r"pricey", r"extra charges",
        ]
        if re.search(p, t)
    )
    pos_hits = sum(
        1
        for p in [r"justo", r"excelente", r"compensan", r"estable", r"soporte", r"sla"]
        if re.search(p, t)
    )
    mod_hits = sum(1 for p in [r"ajustado", r"descuento", r"fidelidad", r"loyalty", r"econ[oó]mico"] if re.search(p, t))

    if not mentions_price and not competitor_threat:
        sent = 0.0
    else:
        sent = float(np.clip(0.25 + 0.35 * pos_hits - 0.38 * neg_hits - 0.15 * mod_hits, -1.0, 1.0))

    if competitor_threat or re.search(r"bajar a un plan|downgrade", t):
        topic = "plan_downgrade"
    elif mentions_price:
        topic = "billing_shock"
    elif re.search(r"cobertura|fibra|5g|señal|signal|router|modem|disconnecting|internet|lento|mantenimiento", t):
        topic = "network_quality"
    else:
        topic = "general_support"

    return PriceABSA(
        mentions_price=mentions_price,
        price_sentiment=round(sent, 4),
        competitor_threat=competitor_threat,
        primary_topic=topic,
    )


async def extract_single_ticket(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    ticket_id: str,
    text: str,
) -> Dict[str, Any]:
    clean_text = scrub_pii(text)
    if os.environ.get("ODYSSEUS_OFFLINE_MODE", "1") == "1":
        parsed = _deterministic_absa_fallback(clean_text)
        return {"ticket_id": ticket_id, **parsed.model_dump(), "extraction_engine": "odysseus_offline_absa"}

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Ticket:\n{clean_text}"},
        ],
        "format": PriceABSA.model_json_schema(),
        "stream": False,
        "options": {"temperature": 0.0},
    }

    async with semaphore:
        try:
            resp = await client.post(OLLAMA_URL, json=payload, timeout=15.0)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            parsed = PriceABSA.model_validate(json.loads(content))
            return {"ticket_id": ticket_id, **parsed.model_dump(), "extraction_engine": f"ollama:{MODEL_NAME}"}
        except Exception:
            parsed = _deterministic_absa_fallback(clean_text)
            return {"ticket_id": ticket_id, **parsed.model_dump(), "extraction_engine": "odysseus_offline_absa"}


async def run_absa_batch(records: List[Dict[str, Any]], max_concurrency: int = 4) -> List[Dict[str, Any]]:
    semaphore = asyncio.Semaphore(max_concurrency)
    async with httpx.AsyncClient() as client:
        tasks = [
            extract_single_ticket(client, semaphore, str(r["ticket_id"]), str(r["text"]))
            for r in records
        ]
        return await asyncio.gather(*tasks)
