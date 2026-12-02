"""
Genera la figura ejecutiva de captura de artefactos (`reports/figures/06_nlp_benchmark_and_decision_artifact.png`):
1. Comparativa NLP (Scikit-learn TF-IDF vs. Odysseus ABSA) sobre los 3,120 tickets.
2. Distribución prescriptiva de acciones e impacto Neto LTV (`TelcoIntelligentDecisionArtifact`).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use("seaborn-v0_8-whitegrid")

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def generate_artifact_figure() -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    nlp_path = REPORTS_DIR / "sklearn_nlp_benchmark.json"
    dec_path = REPORTS_DIR / "intelligent_decisions_portfolio.csv"

    if not nlp_path.exists():
        from odysseus_nlp.sklearn_nlp_baseline import run_sklearn_nlp_benchmark
        run_sklearn_nlp_benchmark(export_json=True)
    if not dec_path.exists():
        from src.optimization.decision_artifact import TelcoIntelligentDecisionArtifact
        TelcoIntelligentDecisionArtifact().decide_portfolio(export_csv=True)

    nlp_rep = json.loads(nlp_path.read_text(encoding="utf-8"))
    dec_df = pd.read_csv(dec_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=160)

    # Panel 1: NLP Benchmark (Scikit-learn vs Odysseus ABSA)
    labels = [
        "Sklearn Topic\nMacro-F1",
        "Sklearn Churn\nAUC (Texto Solo)",
        "Sklearn Ridge\nSpearman ρ (PSI)",
        "Odysseus ABSA\nSpearman ρ (PSI)",
    ]
    vals = [
        nlp_rep["sklearn_topic_classifier"]["oof_macro_f1"],
        nlp_rep["sklearn_churn_from_text_only"]["oof_roc_auc"],
        nlp_rep["psi_estimation_comparison"]["sklearn_tfidf_ridge"]["spearman_rho_vs_latent"],
        nlp_rep["psi_estimation_comparison"]["odysseus_absa_semantic"]["spearman_rho_vs_latent"],
    ]
    colors = ["#3b82f6", "#ef4444", "#8b5cf6", "#14b8a6"]
    bars1 = ax1.bar(labels, vals, color=colors, width=0.58, edgecolor="#0f172a", linewidth=0.8)
    ax1.set_ylim(0, 1.15)
    ax1.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=1.0, label="Azar (AUC=0.50)")
    ax1.set_title("Benchmark NLP (3,120 Tickets · GroupKFold)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Score / Correlación", fontsize=10)
    ax1.legend(loc="upper right", fontsize=8.5)
    for b, v in zip(bars1, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    # Panel 2: Intelligent Decision Artifact Portfolio Actions
    agg = (
        dec_df.groupby("recommended_action_id")
        .agg(customers=("customer_id", "count"), net_gain=("net_ltv_gain_eur", "sum"))
        .sort_values("customers", ascending=True)
    )
    y_pos = np.arange(len(agg))
    bar_colors = ["#10b981" if g >= 0 else "#f59e0b" for g in agg["net_gain"]]
    bars2 = ax2.barh(y_pos, agg["customers"], color=bar_colors, edgecolor="#0f172a", linewidth=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(agg.index, fontsize=9)
    ax2.set_xlabel("Clientes Prescritos (N = 1,200)", fontsize=10)
    ax2.set_title("Artefacto de Decisiones Inteligentes (Guardrails Churn)", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(0, max(agg["customers"]) * 1.32)
    for b, (cnt, gain) in zip(bars2, zip(agg["customers"], agg["net_gain"])):
        ax2.text(
            cnt + 15,
            b.get_y() + b.get_height() / 2,
            f"n={cnt} ({gain:+,.0f} €)",
            va="center",
            fontsize=8.8,
            fontweight="bold",
        )

    fig.suptitle(
        "Odysseus Telco Causal Pricing — NLP Benchmark & Prescriptive Decision Artifact",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path = FIGURES_DIR / "06_nlp_benchmark_and_decision_artifact.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = generate_artifact_figure()
    print(f"[Artifact Figure] Saved: {p}")
