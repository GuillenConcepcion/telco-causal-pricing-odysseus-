"""
Análisis de Sensibilidad y Pruebas de Estrés sobre Variables Críticas
(`src/analysis/sensitivity_analysis.py`).

Evalúa la robustez del Motor de Pricing Causal y Optimización de LTV ante
variaciones en las 4 dimensiones críticas del negocio:
1. Elasticidad de Precio (-20% a +20%) por Banda de Sensibilidad PSI (Inelástico, Moderado, Crítico).
2. Guerra de Precios Competitiva (variación de comp_price de -20% a +15%).
3. Frontera Eficiente de Pareto (LTV vs. Techo de Churn) y Diagrama Tornado de impacto.
4. Sensibilidad de la Vida Media de Memoria NLP (tau = 7, 15, 30, 60, 90 días) sobre PSI.

Genera reportes JSON/CSV en `reports/` y 4 gráficos de alta resolución en `reports/figures/`.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from odysseus_nlp.absa_extractor import run_absa_batch
from odysseus_nlp.build_psi_features import compute_decayed_psi, compute_ticket_signal
from odysseus_nlp.semantic_scorer import PriceSemanticScorer
from src.causal.bayesian_elasticity import BayesianHierarchicalElasticityModel
from src.causal.prepare_panel import load_causal_panel
from src.optimization.ltv_optimizer import CausalLTVOptimizer

plt.style.use("seaborn-v0_8-whitegrid")

DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def run_sensitivity_suite() -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    panel_df = load_causal_panel(
        DATA_DIR / "billing_panel.parquet",
        psi_features_path=DATA_DIR / "customer_psi_features.parquet",
    )
    panel_df["segment"] = panel_df["plan_segment"]
    panel_df["price_eur"] = panel_df["price"]
    panel_df["marginal_cost_eur"] = panel_df["marginal_cost"]
    panel_df["competitor_avg_price_eur"] = panel_df["comp_price"]
    panel_df["wholesale_spectrum_cost_idx"] = panel_df["cost_shock_iv"]
    panel_df["nlp_psi_score"] = panel_df["psi_score"]

    bayes = BayesianHierarchicalElasticityModel()
    bayes.fit(panel_df)
    hp = bayes.global_hyperprior

    # ------------------------------------------------------------------
    # 1. Sensibilidad Precio (-20% a +20%) x Banda PSI (Plan Fiber_300)
    # ------------------------------------------------------------------
    target_seg = "Fiber_300"
    post = bayes.segment_posteriors[target_seg]
    base_p = post["base_reference_price_eur"]
    mc = 15.0
    comp_p = base_p * 0.96
    psi_bands = {"Inelastico (PSI=0.10)": 0.10, "Moderado (PSI=0.45)": 0.45, "Critico (PSI=0.85)": 0.85}
    deltas = np.linspace(-0.20, 0.20, 17)

    grid_rows: List[Dict[str, Any]] = []
    for label, psi_val in psi_bands.items():
        for d in deltas:
            p_test = base_p * (1.0 + d)
            r = CausalLTVOptimizer._predict_retention_prob(
                price=p_test,
                base_price=base_p,
                comp_price=comp_p,
                alpha_s=post["baseline_intercept_alpha"],
                beta_s=post["posterior_mean_elasticity"],
                psi_score=psi_val,
                psi_gamma=hp["psi_modulation_gamma"],
                comp_cross=hp["competitor_cross_elasticity"],
                tenure_slope=hp["tenure_retention_slope"],
                avg_tenure_years=2.0,
            )
            ltv_12 = (p_test - mc) * sum(r ** m for m in range(1, 13))
            grid_rows.append(
                {
                    "psi_band": label,
                    "price_delta_pct": round(float(d * 100), 1),
                    "price_eur": round(float(p_test), 2),
                    "monthly_churn_pct": round((1.0 - r) * 100.0, 2),
                    "ltv_12m_eur": round(float(ltv_12), 2),
                }
            )
    grid_df = pd.DataFrame(grid_rows)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    colors = {"Inelastico (PSI=0.10)": "#10b981", "Moderado (PSI=0.45)": "#f59e0b", "Critico (PSI=0.85)": "#ef4444"}
    for label, g in grid_df.groupby("psi_band"):
        axes[0].plot(g["price_delta_pct"], g["ltv_12m_eur"], marker="o", linewidth=2.2, color=colors[label], label=label)
        axes[1].plot(g["price_delta_pct"], g["monthly_churn_pct"], marker="s", linewidth=2.2, color=colors[label], label=label)

    axes[0].axvline(0, color="#64748b", linestyle="--", linewidth=1)
    axes[0].set_title(f"Sensibilidad de LTV 12m ante Variación de Precio ({target_seg})", fontweight="bold")
    axes[0].set_xlabel("Variación de Tarifa (%)")
    axes[0].set_ylabel("LTV Esperado a 12 Meses (€)")
    axes[0].legend()

    axes[1].axvline(0, color="#64748b", linestyle="--", linewidth=1)
    axes[1].axhline(4.5, color="#dc2626", linestyle=":", linewidth=1.6, label="Techo Churn Comercial (4.5%)")
    axes[1].set_title(f"Sensibilidad de Churn Mensual ante Variación de Precio ({target_seg})", fontweight="bold")
    axes[1].set_xlabel("Variación de Tarifa (%)")
    axes[1].set_ylabel("Tasa de Churn Mensual (%)")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_sensitivity_price_ltv_psi_bands.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Guerra de Precios Competitiva (comp_price -20% a +15%)
    # ------------------------------------------------------------------
    opt = CausalLTVOptimizer(horizon_months=12, max_monthly_churn_cap=0.08)
    comp_shocks = np.linspace(-0.20, 0.15, 8)
    comp_rows: List[Dict[str, Any]] = []
    for cs in comp_shocks:
        c_p = comp_p * (1.0 + cs)
        res = opt.optimize_segment_price(
            segment=target_seg,
            bayesian_model=bayes,
            marginal_cost_eur=mc,
            current_avg_price_eur=base_p,
            competitor_avg_price_eur=c_p,
            price_floor_eur=base_p * 0.80,
            price_ceiling_eur=base_p * 1.20,
            avg_psi_score=0.45,
            avg_tenure_years=2.0,
        )
        comp_rows.append(
            {
                "comp_shock_pct": round(float(cs * 100), 1),
                "competitor_price_eur": round(float(c_p), 2),
                "optimal_price_eur": res["optimal_price_eur"],
                "optimal_ltv_12m_eur": res["optimal_12m_ltv_eur"],
                "optimal_churn_pct": res["optimal_monthly_churn_pct"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
    ax1.plot(comp_df["comp_shock_pct"], comp_df["optimal_ltv_12m_eur"], color="#1d4ed8", marker="o", linewidth=2.5, label="LTV Óptimo 12m (€)")
    ax1.set_xlabel("Shock en Tarifa de Competencia (%)")
    ax1.set_ylabel("LTV Óptimo a 12 Meses (€)", color="#1d4ed8")
    ax2 = ax1.twinx()
    ax2.plot(comp_df["comp_shock_pct"], comp_df["optimal_churn_pct"], color="#dc2626", marker="^", linestyle="--", linewidth=2.0, label="Churn Óptimo (%)")
    ax2.set_ylabel("Churn Mensual (%)", color="#dc2626")
    plt.title("Prueba de Estrés: Guerra de Precios Competitiva sobre LTV y Churn", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_sensitivity_competitor_price_war.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Frontera Eficiente de Pareto (Techo de Churn) + Tornado de Parámetros
    # ------------------------------------------------------------------
    caps = [0.020, 0.025, 0.030, 0.040, 0.050, 0.070]
    pareto_rows: List[Dict[str, Any]] = []
    for cap in caps:
        # Simulate ceiling constraint impact on Fiber_300 high-sensitivity segment
        opt_cap = CausalLTVOptimizer(horizon_months=12, max_monthly_churn_cap=cap)
        r_cap = opt_cap.optimize_segment_price(
            segment=target_seg,
            bayesian_model=bayes,
            marginal_cost_eur=mc,
            current_avg_price_eur=base_p,
            competitor_avg_price_eur=comp_p,
            price_floor_eur=base_p * 0.80,
            price_ceiling_eur=base_p * 1.20,
            avg_psi_score=0.65,
            avg_tenure_years=1.5,
        )
        pareto_rows.append(
            {
                "churn_cap_pct": round(cap * 100, 1),
                "achieved_churn_pct": r_cap["optimal_monthly_churn_pct"],
                "optimal_price_eur": r_cap["optimal_price_eur"],
                "optimal_ltv_eur": r_cap["optimal_12m_ltv_eur"],
            }
        )
    pareto_df = pd.DataFrame(pareto_rows)

    # Tornado Sensitivity: +/- 20% shock on key parameters around baseline Fiber_300 LTV
    base_res = opt.optimize_segment_price(
        segment=target_seg, bayesian_model=bayes, marginal_cost_eur=mc,
        current_avg_price_eur=base_p, competitor_avg_price_eur=comp_p,
        price_floor_eur=base_p * 0.85, price_ceiling_eur=base_p * 1.15,
        avg_psi_score=0.45, avg_tenure_years=2.0,
    )["optimal_12m_ltv_eur"]

    tornado_items = [
        ("Costo Marginal (MC +/-20%)",
         opt.optimize_segment_price(target_seg, bayes, mc * 1.2, base_p, comp_p, base_p * 0.85, base_p * 1.15, 0.45, 2.0)["optimal_12m_ltv_eur"] - base_res,
         opt.optimize_segment_price(target_seg, bayes, mc * 0.8, base_p, comp_p, base_p * 0.85, base_p * 1.15, 0.45, 2.0)["optimal_12m_ltv_eur"] - base_res),
        ("Antigüedad Cliente (Tenure +/-50%)",
         opt.optimize_segment_price(target_seg, bayes, mc, base_p, comp_p, base_p * 0.85, base_p * 1.15, 0.45, 1.0)["optimal_12m_ltv_eur"] - base_res,
         opt.optimize_segment_price(target_seg, bayes, mc, base_p, comp_p, base_p * 0.85, base_p * 1.15, 0.45, 3.0)["optimal_12m_ltv_eur"] - base_res),
        ("Sensibilidad NLP (PSI 0.15 vs 0.85)",
         opt.optimize_segment_price(target_seg, bayes, mc, base_p, comp_p, base_p * 0.85, base_p * 1.15, 0.85, 2.0)["optimal_12m_ltv_eur"] - base_res,
         opt.optimize_segment_price(target_seg, bayes, mc, base_p, comp_p, base_p * 0.85, base_p * 1.15, 0.15, 2.0)["optimal_12m_ltv_eur"] - base_res),
        ("Precio Competencia (+/-15%)",
         opt.optimize_segment_price(target_seg, bayes, mc, base_p, comp_p * 0.85, base_p * 0.85, base_p * 1.15, 0.45, 2.0)["optimal_12m_ltv_eur"] - base_res,
         opt.optimize_segment_price(target_seg, bayes, mc, base_p, comp_p * 1.15, base_p * 0.85, base_p * 1.15, 0.45, 2.0)["optimal_12m_ltv_eur"] - base_res),
    ]
    tornado_items.sort(key=lambda x: abs(x[2] - x[1]))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9))
    axes[0].plot(pareto_df["achieved_churn_pct"], pareto_df["optimal_ltv_eur"], marker="o", color="#6d28d9", linewidth=2.4)
    for _, r in pareto_df.iterrows():
        axes[0].annotate(f"{r['optimal_price_eur']}€", (r["achieved_churn_pct"], r["optimal_ltv_eur"]),
                         textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    axes[0].set_title("Frontera Eficiente de Pareto: LTV vs. Churn Máximo", fontweight="bold")
    axes[0].set_xlabel("Churn Mensual Alcanzado (%)")
    axes[0].set_ylabel("LTV Óptimo 12m (€)")

    labels_t = [t[0] for t in tornado_items]
    lows_t = [min(t[1], t[2]) for t in tornado_items]
    highs_t = [max(t[1], t[2]) for t in tornado_items]
    y_pos = np.arange(len(labels_t))
    axes[1].barh(y_pos, lows_t, color="#ef4444", alpha=0.85, label="Impacto Negativo (Δ€)")
    axes[1].barh(y_pos, highs_t, color="#10b981", alpha=0.85, label="Impacto Positivo (Δ€)")
    axes[1].axvline(0, color="#0f172a", linewidth=1.2)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels_t)
    axes[1].set_title("Diagrama Tornado: Sensibilidad del LTV a Parámetros Críticos", fontweight="bold")
    axes[1].set_xlabel("Variación en LTV 12m respecto al Caso Base (€)")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_sensitivity_pareto_churn_cap_tornado.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Sensibilidad de Vida Media (tau) en el Decaimiento Exponencial PSI
    # ------------------------------------------------------------------
    import asyncio
    import concurrent.futures

    raw_df = pd.read_csv(DATA_DIR / "raw_support_tickets.csv")
    raw_df["event_timestamp"] = pd.to_datetime(raw_df["created_at"], utc=True)
    records = raw_df[["ticket_id", "text"]].to_dict("records")
    try:
        asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            absa_rows = pool.submit(asyncio.run, run_absa_batch(records)).result()
    except RuntimeError:
        absa_rows = asyncio.run(run_absa_batch(records))
    absa_df = pd.DataFrame(absa_rows)
    scorer = PriceSemanticScorer()
    raw_df["semantic_sim"] = scorer.score_texts(raw_df["text"].astype(str).tolist())
    merged = raw_df.merge(absa_df, on="ticket_id", how="left")
    merged["ticket_signal"] = compute_ticket_signal(merged)

    taus = [7.0, 15.0, 30.0, 60.0, 90.0]
    tau_rows: List[Dict[str, Any]] = []
    for tau in taus:
        dec_df = compute_decayed_psi(merged, half_life_days=tau, alpha=1.2)
        rho = float(dec_df["psi_score"].corr(dec_df["true_psi_latent"], method="spearman"))
        tau_rows.append(
            {
                "half_life_days_tau": tau,
                "psi_median": round(float(dec_df["psi_score"].median()), 4),
                "psi_iqr": round(float(dec_df["psi_score"].quantile(0.75) - dec_df["psi_score"].quantile(0.25)), 4),
                "spearman_vs_latent": round(rho, 4),
            }
        )
    tau_df = pd.DataFrame(tau_rows)

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.plot(tau_df["half_life_days_tau"], tau_df["spearman_vs_latent"], marker="D", color="#0f766e", linewidth=2.5, label="Correlación Spearman (PSI vs Latente)")
    ax.set_title("Sensibilidad de la Vida Media Exponencial (τ) en la Calidad del Índice PSI", fontweight="bold")
    ax.set_xlabel("Vida Media del Decaimiento τ (Días)")
    ax.set_ylabel("Correlación de Spearman (ρ)")
    ax.axvline(30.0, color="#f59e0b", linestyle="--", linewidth=1.8, label="τ Canónico Seleccionado (30 días)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_sensitivity_psi_halflife_decay.png", dpi=150)
    plt.close(fig)

    summary_out = {
        "price_psi_sensitivity_sample": grid_df.head(6).to_dict("records"),
        "competitor_war_sensitivity": comp_df.to_dict("records"),
        "pareto_frontier": pareto_df.to_dict("records"),
        "tornado_impacts_eur": [
            {"factor": t[0], "downside_eur": round(t[1], 2), "upside_eur": round(t[2], 2)}
            for t in tornado_items
        ],
        "tau_halflife_sensitivity": tau_df.to_dict("records"),
        "figures_generated": [
            str(FIGURES_DIR / "01_sensitivity_price_ltv_psi_bands.png"),
            str(FIGURES_DIR / "02_sensitivity_competitor_price_war.png"),
            str(FIGURES_DIR / "03_sensitivity_pareto_churn_cap_tornado.png"),
            str(FIGURES_DIR / "04_sensitivity_psi_halflife_decay.png"),
        ],
    }
    with open(REPORTS_DIR / "sensitivity_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)

    return summary_out


if __name__ == "__main__":
    res = run_sensitivity_suite()
    print("[Sensitivity Suite] Generated 4 charts & report:")
    for fig_p in res["figures_generated"]:
        print("  -", fig_p)
    print("  - Tornado:", res["tornado_impacts_eur"])
    print("  - Tau Decay:", res["tau_halflife_sensitivity"])
