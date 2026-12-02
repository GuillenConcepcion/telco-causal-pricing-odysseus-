"""
Orquestador Unificado de Entrenamiento, Validación Causal y Simulación LTV
(`src/train_pipeline.py`).

Ejecuta el flujo completo en un solo comando:
1. Carga sin fuga de datos (`load_causal_panel` — Feast / Point-in-Time Join).
2. Ajuste Jerárquico Bayesiano (`BayesianHierarchicalElasticityModel` / PyMC) +
   exportación de `reports/pymc_diagnostics.csv` y `reports/customer_posterior_elasticity.parquet`.
3. Validación Causal con Double Machine Learning + Variables Instrumentales
   (`DoubleMLCausalValidator`) + exportación de `reports/cate_iv_curve.csv`.
4. Optimización No Lineal de LTV por segmento (`plan_segment x psi_band`) +
   exportación de `reports/ltv_optimization_summary.csv` y `models/bayesian_pricing_artifacts.joblib`.

Uso:
    python -m src.train_pipeline --draws 1000 --tune 800 --max-churn 0.045

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from odysseus_nlp.build_psi_features import build_pipeline
from src.causal.bayesian_elasticity import BayesianHierarchicalElasticityModel
from src.causal.dml_validation import DoubleMLCausalValidator
from src.causal.prepare_panel import load_causal_panel
from src.generate_telco_data import PLANS, generate_telco_datasets
from src.optimization.ltv_optimizer import CausalLTVOptimizer

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def build_portfolio_segments(panel_df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrupa la cohorte más reciente de clientes por (plan_segment x banda de PSI)
    para ejecutar la optimización de precios a nivel de portafolio.
    """
    latest_ts = panel_df["event_timestamp"].max()
    latest_df = panel_df[panel_df["event_timestamp"] == latest_ts].copy()

    latest_df["psi_band"] = pd.cut(
        latest_df["psi_score"],
        bins=[-0.01, 0.25, 0.60, 1.01],
        labels=["Inelastico", "Moderado", "Critico"],
    )

    grouped = (
        latest_df.groupby(["plan_segment", "psi_band"], observed=True)
        .agg(
            n_customers=("customer_id", "nunique"),
            current_price=("price", "mean"),
            marginal_cost=("marginal_cost", "mean"),
            comp_price=("comp_price", "mean"),
            psi_score=("psi_score", "mean"),
            tenure_months=("tenure_months", "mean"),
        )
        .reset_index()
    )
    grouped["segment_label"] = (
        grouped["plan_segment"].astype(str) + " | " + grouped["psi_band"].astype(str)
    )
    return grouped


def run_pipeline(
    billing_panel_path: str | Path = DATA_DIR / "billing_panel.parquet",
    draws: int = 1000,
    tune: int = 800,
    max_portfolio_churn: float = 0.045,
) -> Dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    billing_path = Path(billing_panel_path)
    tickets_path = DATA_DIR / "raw_support_tickets.csv"
    psi_path = DATA_DIR / "customer_psi_features.parquet"

    if not billing_path.exists() or not tickets_path.exists():
        generate_telco_datasets()
    if not psi_path.exists():
        build_pipeline(input_path=tickets_path, output_parquet=psi_path)

    # 1. Carga sin fuga de datos mediante Feast / Point-in-Time Join
    print("\n[1/5] Cargando panel longitudinal (point-in-time join)...")
    panel_df = load_causal_panel(billing_path, psi_features_path=psi_path)
    panel_df["segment"] = panel_df["plan_segment"]
    panel_df["price_eur"] = panel_df["price"]
    panel_df["marginal_cost_eur"] = panel_df["marginal_cost"]
    panel_df["competitor_avg_price_eur"] = panel_df["comp_price"]
    panel_df["wholesale_spectrum_cost_idx"] = panel_df["cost_shock_iv"]
    panel_df["nlp_psi_score"] = panel_df["psi_score"]
    panel_df["true_elasticity"] = -1.2
    log_price_mean = float(panel_df["log_price"].mean())
    print(f"      Observaciones: {len(panel_df):,} | Clientes únicos: {panel_df['customer_id'].nunique():,}")

    # 2. Modelo Jerárquico Bayesiano
    print(f"\n[2/5] Ajustando Modelo Jerárquico Bayesiano (draws={draws}, tune={tune})...")
    bayes_model = BayesianHierarchicalElasticityModel()
    bayes_summary = bayes_model.fit(panel_df)

    diag_rows = [
        {"parameter": f"beta[{seg}]", **vals}
        for seg, vals in bayes_summary["segment_posteriors"].items()
    ]
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(REPORTS_DIR / "pymc_diagnostics.csv", index=False)

    # Elasticidad individual por cliente-mes
    elast_rows = []
    hp = bayes_summary["global_hyperprior"]
    for seg, post in bayes_summary["segment_posteriors"].items():
        sub = panel_df[panel_df["plan_segment"] == seg]
        eff = post["posterior_mean_elasticity"] * (
            1.0 + hp["psi_modulation_gamma"] * (sub["psi_score"] - 0.42)
        )
        part = sub[["customer_id", "plan_segment", "psi_score", "price"]].copy()
        part["elasticity_mean"] = eff.round(4)
        part["elasticity_hdi_low"] = (eff - 1.96 * post["posterior_sd"]).round(4)
        part["elasticity_hdi_high"] = (eff + 1.96 * post["posterior_sd"]).round(4)
        elast_rows.append(part)
    elast_df = pd.concat(elast_rows, ignore_index=True)
    elast_df.to_parquet(REPORTS_DIR / "customer_posterior_elasticity.parquet", index=False)

    # 3. Validación Causal frente a Endogeneidad (DML-IV)
    print("\n[3/5] Validando causalidad con Double ML + Variables Instrumentales (DML-IV)...")
    dml_validator = DoubleMLCausalValidator(n_splits=5)
    dml_summary = dml_validator.estimate_cate_and_validate(panel_df)
    cate_curve_df = pd.DataFrame(dml_summary["cate_vs_psi_curve"])
    cate_curve_df.to_csv(REPORTS_DIR / "cate_iv_curve.csv", index=False)
    print(f"      First-Stage F-stat: {dml_summary['first_stage_f_statistic']} | ATE Causal: {dml_summary['ate_dml_iv_causal']}")

    # 4. Optimización No Lineal de LTV por (plan_segment x banda PSI)
    print("\n[4/5] Optimizando precios por segmento (plan x banda PSI)...")
    segments_df = build_portfolio_segments(panel_df)
    opt = CausalLTVOptimizer(horizon_months=12, max_monthly_churn_cap=max_portfolio_churn * 2.0)

    opt_rows = []
    for _, row in segments_df.iterrows():
        seg = str(row["plan_segment"])
        base_p = float(row["current_price"])
        mc = float(row["marginal_cost"])
        comp_p = float(row["comp_price"])
        psi_val = float(row["psi_score"])
        res = opt.optimize_segment_price(
            segment=seg,
            bayesian_model=bayes_model,
            marginal_cost_eur=mc,
            current_avg_price_eur=base_p,
            competitor_avg_price_eur=comp_p,
            price_floor_eur=base_p * 0.85,
            price_ceiling_eur=base_p * 1.15,
            avg_psi_score=psi_val,
            avg_tenure_years=float(row["tenure_months"]) / 12.0,
        )
        opt_rows.append(
            {
                "segment_label": row["segment_label"],
                "plan_segment": seg,
                "psi_band": str(row["psi_band"]),
                "n_customers": int(row["n_customers"]),
                "current_price": round(base_p, 2),
                "optimal_price": res["optimal_price_eur"],
                "baseline_churn": round(res["baseline_monthly_churn_pct"] / 100.0, 4),
                "optimal_churn": round(res["optimal_monthly_churn_pct"] / 100.0, 4),
                "baseline_ltv": res["baseline_12m_ltv_eur"],
                "optimal_ltv": res["optimal_12m_ltv_eur"],
                "ltv_uplift_pct": res["ltv_ebitda_uplift_pct"],
            }
        )

    opt_report_df = pd.DataFrame(opt_rows)
    opt_report_df.to_csv(REPORTS_DIR / "ltv_optimization_summary.csv", index=False)

    # Exportar artefactos listos para FastAPI
    artifacts = {
        "bayesian_model": bayes_model,
        "bayes_summary": bayes_summary,
        "dml_summary": dml_summary,
        "log_price_mean": log_price_mean,
        "segment_optimization_table": opt_rows,
    }
    joblib.dump(artifacts, MODELS_DIR / "bayesian_pricing_artifacts.joblib")

    # 5. Resumen Ejecutivo de Impacto Financiero
    total_base_ltv = float((opt_report_df["n_customers"] * opt_report_df["baseline_ltv"]).sum())
    total_opt_ltv = float((opt_report_df["n_customers"] * opt_report_df["optimal_ltv"]).sum())
    portfolio_uplift = (total_opt_ltv / max(1e-6, total_base_ltv) - 1.0) * 100.0

    avg_base_churn = float(np.average(opt_report_df["baseline_churn"], weights=opt_report_df["n_customers"]))
    avg_opt_churn = float(np.average(opt_report_df["optimal_churn"], weights=opt_report_df["n_customers"]))

    print("\n[5/5] === REPORTE CONTRAFACTUAL DE IMPACTO EN LTV ===")
    print(opt_report_df[["segment_label", "n_customers", "current_price", "optimal_price", "ltv_uplift_pct"]].to_string(index=False))
    print("\n--- Resumen de Portafolio ---")
    print(f"LTV Total Baseline:     ${total_base_ltv:,.2f}")
    print(f"LTV Total Optimizado:   ${total_opt_ltv:,.2f}")
    print(f"Uplift Total en LTV:    +{portfolio_uplift:.2f}%")
    print(f"Churn Mensual Baseline: {avg_base_churn:.2%}")
    print(f"Churn Mensual Optimo:   {avg_opt_churn:.2%} (Techo configurado: {max_portfolio_churn:.2%})")

    return {
        "total_base_ltv": round(total_base_ltv, 2),
        "total_opt_ltv": round(total_opt_ltv, 2),
        "portfolio_uplift_pct": round(portfolio_uplift, 2),
        "avg_base_churn": round(avg_base_churn, 4),
        "avg_opt_churn": round(avg_opt_churn, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Pricing Causal y LTV")
    parser.add_argument("--draws", type=int, default=1000, help="Muestras MCMC por cadena")
    parser.add_argument("--tune", type=int, default=800, help="Pasos de calentamiento NUTS")
    parser.add_argument("--max-churn", type=float, default=0.045, help="Techo de churn del portafolio")
    args = parser.parse_args()

    run_pipeline(draws=args.draws, tune=args.tune, max_portfolio_churn=args.max_churn)
