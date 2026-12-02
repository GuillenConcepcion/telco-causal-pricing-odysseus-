r"""
Optimizador de LTV y EBITDA con Restricciones de Mercado (`src/optimization/ltv_optimizer.py`).

Utiliza `scipy.optimize.minimize(method="SLSQP")` sobre las elasticidades
posteriores bayesianas para hallar el precio óptimo $P_s^*$ por segmento Telco
que maximiza el Margen / LTV Esperado a 12 meses:

    max_{P}  (P - MC) * sum_{t=1}^{12} [R(P, PSI, P_comp)]^t

Sujeto a:
1. Margen positivo mínimo: $P \ge \text{MC} \times 1.20$
2. Guardarraíl competitivo (Agente de Tarifas): $P_{\min}^{\text{comp}} \le P \le P_{\max}^{\text{comp}}$
3. Restricción de Churn máximo tolerable: $1 - R(P) \le \text{max\_churn\_cap}$

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from odysseus_nlp.competitor_agent import CompetitorPricingAgent
from src.causal.bayesian_elasticity import BayesianHierarchicalElasticityModel
from src.causal.retention_kernel import predict_monthly_retention_prob

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


class CausalLTVOptimizer:
    """Constrained SciPy SLSQP optimizer maximizing 12-month expected Telco LTV & EBITDA."""

    def __init__(
        self,
        horizon_months: int = 12,
        max_monthly_churn_cap: float = 0.16,
    ) -> None:
        self.horizon_months = horizon_months
        self.max_monthly_churn_cap = max_monthly_churn_cap

    @staticmethod
    def _predict_retention_prob(
        price: float,
        base_price: float,
        comp_price: float,
        alpha_s: float,
        beta_s: float,
        psi_score: float,
        psi_gamma: float,
        comp_cross: float,
        tenure_slope: float,
        avg_tenure_years: float,
    ) -> float:
        return predict_monthly_retention_prob(
            price=price,
            base_price=base_price,
            comp_price=comp_price,
            alpha_s=alpha_s,
            beta_s=beta_s,
            psi_score=psi_score,
            psi_gamma=psi_gamma,
            comp_cross=comp_cross,
            tenure_slope=tenure_slope,
            avg_tenure_years=avg_tenure_years,
        )

    def optimize_segment_price(
        self,
        segment: str,
        bayesian_model: BayesianHierarchicalElasticityModel,
        marginal_cost_eur: float,
        current_avg_price_eur: float,
        competitor_avg_price_eur: float,
        price_floor_eur: float,
        price_ceiling_eur: float,
        avg_psi_score: float,
        avg_tenure_years: float = 2.0,
    ) -> Dict[str, Any]:
        """Solve constrained SLSQP optimization for a given Telco segment."""
        post = bayesian_model.segment_posteriors[segment]
        hp = bayesian_model.global_hyperprior
        alpha_s = post["baseline_intercept_alpha"]
        beta_s = post["posterior_mean_elasticity"]
        base_p = post["base_reference_price_eur"]
        psi_gamma = hp["psi_modulation_gamma"]
        comp_cross = hp["competitor_cross_elasticity"]
        tenure_slope = hp["tenure_retention_slope"]

        def expected_ltv(p_val: float) -> float:
            r = self._predict_retention_prob(
                price=p_val,
                base_price=base_p,
                comp_price=competitor_avg_price_eur,
                alpha_s=alpha_s,
                beta_s=beta_s,
                psi_score=avg_psi_score,
                psi_gamma=psi_gamma,
                comp_cross=comp_cross,
                tenure_slope=tenure_slope,
                avg_tenure_years=avg_tenure_years,
            )
            # Discounted / geometric survival sum over 12 months
            expected_active_months = sum(r ** m for m in range(1, self.horizon_months + 1))
            margin = p_val - marginal_cost_eur
            return float(margin * expected_active_months)

        def objective(x: np.ndarray) -> float:
            return -expected_ltv(float(x[0]))

        def churn_constraint(x: np.ndarray) -> float:
            r = self._predict_retention_prob(
                price=float(x[0]),
                base_price=base_p,
                comp_price=competitor_avg_price_eur,
                alpha_s=alpha_s,
                beta_s=beta_s,
                psi_score=avg_psi_score,
                psi_gamma=psi_gamma,
                comp_cross=comp_cross,
                tenure_slope=tenure_slope,
                avg_tenure_years=avg_tenure_years,
            )
            churn = 1.0 - r
            return float(self.max_monthly_churn_cap - churn)

        lower_bound = max(marginal_cost_eur * 1.20, price_floor_eur)
        upper_bound = max(lower_bound + 1.0, price_ceiling_eur)
        x0 = np.array([np.clip(current_avg_price_eur, lower_bound, upper_bound)])

        res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=[(lower_bound, upper_bound)],
            constraints=[{"type": "ineq", "fun": churn_constraint}],
        )

        opt_price = round(float(res.x[0]), 2)
        baseline_ltv = expected_ltv(current_avg_price_eur)
        optimal_ltv = expected_ltv(opt_price)
        ltv_uplift_pct = ((optimal_ltv - baseline_ltv) / max(1e-6, baseline_ltv)) * 100.0

        r_base = self._predict_retention_prob(
            current_avg_price_eur, base_p, competitor_avg_price_eur,
            alpha_s, beta_s, avg_psi_score, psi_gamma, comp_cross, tenure_slope, avg_tenure_years,
        )
        r_opt = self._predict_retention_prob(
            opt_price, base_p, competitor_avg_price_eur,
            alpha_s, beta_s, avg_psi_score, psi_gamma, comp_cross, tenure_slope, avg_tenure_years,
        )

        return {
            "segment": segment,
            "current_avg_price_eur": round(current_avg_price_eur, 2),
            "optimal_price_eur": opt_price,
            "price_delta_pct": round(((opt_price - current_avg_price_eur) / current_avg_price_eur) * 100.0, 2),
            "marginal_cost_eur": round(marginal_cost_eur, 2),
            "baseline_monthly_churn_pct": round((1.0 - r_base) * 100.0, 2),
            "optimal_monthly_churn_pct": round((1.0 - r_opt) * 100.0, 2),
            "baseline_12m_ltv_eur": round(baseline_ltv, 2),
            "optimal_12m_ltv_eur": round(optimal_ltv, 2),
            "ltv_ebitda_uplift_pct": round(ltv_uplift_pct, 2),
            "slsqp_converged": bool(res.success),
        }

    def optimize_portfolio(self, panel_df: pd.DataFrame) -> Dict[str, Any]:
        """Run full causal Bayesian fit + competitor guardrails + SLSQP portfolio optimization."""
        bayes = BayesianHierarchicalElasticityModel()
        bayes_summary = bayes.fit(panel_df)

        comp_agent = CompetitorPricingAgent()
        comp_report = comp_agent.analyze_market_benchmarks()
        guardrails = comp_report["segment_guardrails"]

        latest_month = panel_df["event_timestamp"].max()
        latest_panel = panel_df[panel_df["event_timestamp"] == latest_month]

        segment_results: Dict[str, Dict[str, Any]] = {}
        total_base_ltv = 0.0
        total_opt_ltv = 0.0

        for seg in sorted(panel_df["segment"].unique()):
            seg_df = latest_panel[latest_panel["segment"] == seg]
            n_cust = len(seg_df)
            g = guardrails[seg]

            res = self.optimize_segment_price(
                segment=seg,
                bayesian_model=bayes,
                marginal_cost_eur=float(seg_df["marginal_cost_eur"].median()),
                current_avg_price_eur=float(seg_df["price_eur"].median()),
                competitor_avg_price_eur=float(g["competitor_avg_price_eur"]),
                price_floor_eur=float(g["recommended_min_price_eur"]),
                price_ceiling_eur=float(g["recommended_max_price_eur"]),
                avg_psi_score=float(seg_df["nlp_psi_score"].median()),
                avg_tenure_years=float(seg_df["tenure_months"].median() / 12.0),
            )
            res["active_customers_in_sample"] = n_cust
            segment_results[seg] = res
            total_base_ltv += res["baseline_12m_ltv_eur"] * n_cust
            total_opt_ltv += res["optimal_12m_ltv_eur"] * n_cust

        portfolio_uplift_pct = ((total_opt_ltv - total_base_ltv) / max(1e-6, total_base_ltv)) * 100.0
        return {
            "bayesian_elasticity": bayes_summary,
            "competitor_guardrails": guardrails,
            "segment_optimization": segment_results,
            "portfolio_summary": {
                "baseline_portfolio_12m_ebitda_eur": round(total_base_ltv, 2),
                "optimal_portfolio_12m_ebitda_eur": round(total_opt_ltv, 2),
                "net_ebitda_gain_eur": round(total_opt_ltv - total_base_ltv, 2),
                "portfolio_ebitda_uplift_pct": round(portfolio_uplift_pct, 2),
            },
        }


if __name__ == "__main__":
    panel = pd.read_parquet(DATA_DIR / "telco_panel.parquet")
    opt = CausalLTVOptimizer()
    out = opt.optimize_portfolio(panel)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "ltv_optimization_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("[LTV Optimizer]", json.dumps(out["portfolio_summary"], indent=2))


class TelcoLTVOptimizer:
    """
    Posterior-integrated LTV Optimizer (integrates across MCMC posterior draws
    to avoid Jensen's inequality bias) with SLSQP bounds and portfolio churn cap.
    """

    def __init__(
        self,
        posterior_params: Dict[str, Any],
        log_price_mean: float,
        monthly_discount_rate: float = 0.01,
    ) -> None:
        self.post = posterior_params
        self.log_price_mean = log_price_mean
        self.r = monthly_discount_rate

    def _expected_churn_and_ltv(
        self,
        price: float,
        seg_idx: int,
        marginal_cost: float,
        comp_price: float,
        psi_score: float,
        tenure_z: float,
        log_usage: float,
    ) -> tuple[float, float]:
        log_p_c = np.log(max(1.0, price)) - self.log_price_mean
        log_rel_p = np.log(max(1.0, price) / max(1.0, comp_price))

        eta = (
            self.post["alpha"][seg_idx, :]
            + (self.post["beta0"][seg_idx, :] + self.post["beta1_psi"] * psi_score) * log_p_c
            + self.post["delta_comp"] * log_rel_p
            + self.post["gamma_tenure"] * tenure_z
            + self.post["gamma_usage"] * log_usage
        )
        eta = np.clip(eta, -15.0, 15.0)
        h_draws = 1.0 / (1.0 + np.exp(-eta))
        ltv_draws = ((price - marginal_cost) * (1.0 - h_draws)) / (self.r + h_draws)
        return float(np.mean(h_draws)), float(np.mean(ltv_draws))

    def optimize_portfolio(
        self,
        segments_df: pd.DataFrame,
        max_price_change_pct: float = 0.15,
        max_portfolio_churn: float = 0.045,
    ) -> pd.DataFrame:
        n_seg = len(segments_df)
        x0 = segments_df["current_price"].to_numpy(dtype=float)
        bounds = [
            (
                max(float(row["marginal_cost"]) * 1.10, float(row["current_price"]) * (1.0 - max_price_change_pct)),
                float(row["current_price"]) * (1.0 + max_price_change_pct),
            )
            for _, row in segments_df.iterrows()
        ]
        weights = segments_df["n_customers"].to_numpy(dtype=float)
        total_w = float(np.sum(weights))

        def objective(p_vec: np.ndarray) -> float:
            total_ltv = 0.0
            for idx, (_, row) in enumerate(segments_df.iterrows()):
                _, ltv = self._expected_churn_and_ltv(
                    float(p_vec[idx]),
                    int(row["seg_idx"]),
                    float(row["marginal_cost"]),
                    float(row["comp_price"]),
                    float(row["psi_score"]),
                    float(row["tenure_z"]),
                    float(row["log_usage"]),
                )
                total_ltv += ltv * float(row["n_customers"])
            return -total_ltv

        def churn_constraint(p_vec: np.ndarray) -> float:
            weighted_churn = 0.0
            for idx, (_, row) in enumerate(segments_df.iterrows()):
                ch, _ = self._expected_churn_and_ltv(
                    float(p_vec[idx]),
                    int(row["seg_idx"]),
                    float(row["marginal_cost"]),
                    float(row["comp_price"]),
                    float(row["psi_score"]),
                    float(row["tenure_z"]),
                    float(row["log_usage"]),
                )
                weighted_churn += ch * float(row["n_customers"])
            return max_portfolio_churn - (weighted_churn / total_w)

        res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": churn_constraint}],
        )

        rows = []
        for idx, (_, row) in enumerate(segments_df.iterrows()):
            p_base = float(row["current_price"])
            p_opt = float(res.x[idx])
            ch_base, ltv_base = self._expected_churn_and_ltv(
                p_base, int(row["seg_idx"]), float(row["marginal_cost"]),
                float(row["comp_price"]), float(row["psi_score"]),
                float(row["tenure_z"]), float(row["log_usage"]),
            )
            ch_opt, ltv_opt = self._expected_churn_and_ltv(
                p_opt, int(row["seg_idx"]), float(row["marginal_cost"]),
                float(row["comp_price"]), float(row["psi_score"]),
                float(row["tenure_z"]), float(row["log_usage"]),
            )
            rows.append(
                {
                    "segment_label": row["segment_label"],
                    "n_customers": int(row["n_customers"]),
                    "current_price": round(p_base, 2),
                    "optimal_price": round(p_opt, 2),
                    "baseline_churn": round(ch_base, 4),
                    "optimal_churn": round(ch_opt, 4),
                    "baseline_ltv": round(ltv_base, 2),
                    "optimal_ltv": round(ltv_opt, 2),
                }
            )
        return pd.DataFrame(rows)
