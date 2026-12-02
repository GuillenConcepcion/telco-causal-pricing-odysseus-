"""
Análisis Textual Cuantitativo y Lingüístico del Corpus de Tickets Telco
(`odysseus_nlp/textual_corpus_analysis.py`).

Evalúa el corpus `data/raw_support_tickets.csv` + `data/customer_psi_features.parquet`:
1. Distribución de tópicos ABSA (`billing_shock`, `plan_downgrade`, `network_quality`, `general_support`).
2. Estadísticos robustos de polaridad (`price_sentiment`: Mediana, IQR) y tasas de
   `mentions_price` / `competitor_threat` por tópico.
3. Extracción de n-gramas (unigramas y bigramas TF-IDF) más discriminantes entre
   tickets de clientes fugados (`churned=1`) vs. retenidos (`churned=0`).
4. Impacto de cada tópico textual en la tasa de churn real del panel.
5. Exportación de `reports/textual_analysis_report.json` y figura
   `reports/figures/05_textual_corpus_absa_analysis.png`.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from odysseus_nlp.absa_extractor import scrub_pii
from odysseus_nlp.build_psi_features import build_pipeline

plt.style.use("seaborn-v0_8-whitegrid")

DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def run_textual_corpus_analysis() -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    tickets_csv = DATA_DIR / "raw_support_tickets.csv"
    psi_parquet = DATA_DIR / "customer_psi_features.parquet"
    billing_parquet = DATA_DIR / "billing_panel.parquet"

    raw_df = pd.read_csv(tickets_csv)
    raw_df.columns = [c.strip() for c in raw_df.columns]
    if not psi_parquet.exists():
        psi_df = build_pipeline(input_path=tickets_csv, output_parquet=psi_parquet)
    else:
        psi_df = pd.read_parquet(psi_parquet)

    panel_df = pd.read_parquet(billing_parquet)
    cust_churn_map = panel_df.groupby("customer_id")["churned"].max().to_dict()

    merged = raw_df.copy()
    for col in ["primary_topic", "mentions_price", "price_sentiment", "competitor_threat", "semantic_sim", "psi_score"]:
        if col in psi_df.columns:
            merged[col] = psi_df[col].values

    merged["clean_text"] = merged["text"].astype(str).apply(scrub_pii)
    merged["word_count"] = merged["clean_text"].str.split().str.len()
    merged["char_count"] = merged["clean_text"].str.len()
    merged["customer_ever_churned"] = merged["customer_id"].map(cust_churn_map).fillna(0).astype(int)

    # 1. Estadísticas por tópico ABSA
    topic_summary: List[Dict[str, Any]] = []
    for topic, g in merged.groupby("primary_topic"):
        topic_summary.append(
            {
                "primary_topic": str(topic),
                "ticket_count": int(len(g)),
                "share_pct": round(float(len(g) / len(merged) * 100.0), 2),
                "mentions_price_pct": round(float(g["mentions_price"].mean() * 100.0), 2),
                "competitor_threat_pct": round(float(g["competitor_threat"].mean() * 100.0), 2),
                "sentiment_median": round(float(g["price_sentiment"].median()), 3),
                "psi_median": round(float(g["psi_score"].median()), 3),
                "customer_churn_rate_pct": round(float(g["customer_ever_churned"].mean() * 100.0), 2),
            }
        )
    topic_df = pd.DataFrame(topic_summary).sort_values("ticket_count", ascending=False)

    # 2. Top N-gramas TF-IDF discriminantes (Churn=1 vs Churn=0) filtrando stopwords EN/ES
    bilingual_stops = [
        "the", "and", "for", "to", "my", "is", "in", "on", "of", "this", "it", "can", "you",
        "how", "why", "did", "there", "any", "are", "el", "la", "en", "mi", "de", "que", "un",
        "una", "por", "para", "los", "las", "estoy", "hay", "hoy", "más", "mas", "este", "mes",
    ]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50, stop_words=bilingual_stops)
    tfidf_mat = vec.fit_transform(merged["clean_text"])
    terms = np.array(vec.get_feature_names_out())

    churn_mask = merged["customer_ever_churned"].to_numpy() == 1
    mean_tfidf_churn = np.asarray(tfidf_mat[churn_mask].mean(axis=0)).ravel()
    mean_tfidf_retain = np.asarray(tfidf_mat[~churn_mask].mean(axis=0)).ravel()
    lift_score = mean_tfidf_churn - mean_tfidf_retain

    top_idx = np.argsort(lift_score)[::-1][:10]
    top_churn_ngrams = [
        {
            "ngram": str(terms[i]),
            "tfidf_churn": round(float(mean_tfidf_churn[i]), 4),
            "tfidf_retained": round(float(mean_tfidf_retain[i]), 4),
            "discriminant_lift": round(float(lift_score[i]), 4),
        }
        for i in top_idx
    ]

    # 3. Gráfico de Análisis Textual (2 Paneles)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))

    t_colors = ["#ef4444" if c > 15 else ("#f59e0b" if c > 10 else "#10b981") for c in topic_df["customer_churn_rate_pct"]]
    bars = axes[0].barh(topic_df["primary_topic"], topic_df["customer_churn_rate_pct"], color=t_colors, alpha=0.88)
    for bar, cnt in zip(bars, topic_df["ticket_count"]):
        axes[0].text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                     f"{bar.get_width():.1f}% (n={cnt})", va="center", fontsize=9)
    axes[0].set_xlim(0, max(topic_df["customer_churn_rate_pct"]) * 1.25)
    axes[0].set_title("Tasa de Churn Real por Tópico Textual ABSA", fontweight="bold")
    axes[0].set_xlabel("Clientes que Hicieron Churn (%)")

    ng_labels = [x["ngram"] for x in reversed(top_churn_ngrams)]
    ng_lifts = [x["discriminant_lift"] for x in reversed(top_churn_ngrams)]
    axes[1].barh(ng_labels, ng_lifts, color="#6d28d9", alpha=0.85)
    axes[1].set_title("Top 10 N-Gramas Discriminantes de Fuga (Δ TF-IDF Churn vs. Retenido)", fontweight="bold")
    axes[1].set_xlabel("Lift TF-IDF (Churn - Retenido)")

    plt.tight_layout()
    fig_path = FIGURES_DIR / "05_textual_corpus_absa_analysis.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    report = {
        "corpus_overview": {
            "total_tickets": int(len(merged)),
            "unique_customers_with_tickets": int(merged["customer_id"].nunique()),
            "word_count_median": round(float(merged["word_count"].median()), 1),
            "word_count_iqr": round(float(merged["word_count"].quantile(0.75) - merged["word_count"].quantile(0.25)), 1),
            "global_mentions_price_pct": round(float(merged["mentions_price"].mean() * 100.0), 2),
            "global_competitor_threat_pct": round(float(merged["competitor_threat"].mean() * 100.0), 2),
        },
        "topic_breakdown": topic_summary,
        "top_churn_discriminant_ngrams": top_churn_ngrams,
        "figure_path": str(fig_path),
    }
    with open(REPORTS_DIR / "textual_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = run_textual_corpus_analysis()
    print("=" * 76)
    print("ODYSSEUS TEXTUAL CORPUS & ABSA ANALYSIS REPORT")
    print("=" * 76)
    print("  - Corpus Overview:", rep["corpus_overview"])
    print("  - Topic Breakdown:")
    for t in rep["topic_breakdown"]:
        print(f"      * {t['primary_topic']:18s} | n={t['ticket_count']:4d} ({t['share_pct']:5.1f}%) | PSI_med={t['psi_median']:.3f} | Churn={t['customer_churn_rate_pct']:5.2f}%")
    print("  - Top 5 Churn N-grams:", [x["ngram"] for x in rep["top_churn_discriminant_ngrams"][:5]])
    print("  - Figure:", rep["figure_path"])
    print("=" * 76)
