"""
Artefacto de Decisiones Inteligentes (`src/optimization/decision_artifact.py`).

Motor prescriptivo unificado de Odysseus que combina:
1. Señal Textual Privada (`PSI_NLP`) y tópicos ABSA.
2. Elasticidad Posterior Bayesiana e Intervalo de Credibilidad (HDI 95%).
3. Optimización por Valor Esperado Neto (`NEV = LTV_12m(acción) - Costo_Incentivo`)
   evaluando un catálogo discreto de acciones comerciales por cliente y generando
   un plan de acción auditable (`reports/intelligent_decisions_portfolio.csv`).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from odysseus_nlp.extract_psi import OdysseusPSIClient
from src.causal.prepare_panel import load_causal_panel
from src.causal.retention_kernel import compute_expected_ltv, predict_monthly_retention_prob

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACT_PATH = MODELS_DIR / "bayesian_pricing_artifacts.joblib"


@dataclass(frozen=True)
class ActionPolicy:
    action_id: str
    label: str
    price_multiplier: float
    monthly_incentive_cost_eur: float
    psi_reduction_bonus: float  # Mitigación de frustración tarifaria por fidelización


ACTION_CATALOG: List[ActionPolicy] = [
    ActionPolicy(
        action_id="ACT_INFLATION_INDEX_PLUS_6",
        label="Ajuste por Inflación (+6% ARPU)",
        price_multiplier=1.06,
        monthly_incentive_cost_eur=0.0,
        psi_reduction_bonus=0.0,
    ),
    ActionPolicy(
        action_id="ACT_STATUS_QUO",
        label="Mantener Tarifa Actual (Status Quo)",
        price_multiplier=1.00,
        monthly_incentive_cost_eur=0.0,
        psi_reduction_bonus=0.02,
    ),
    ActionPolicy(
        action_id="ACT_VALUE_BONUS_5G",
        label="Bono de Datos 5G / Fidelidad (Sin Subida)",
        price_multiplier=1.00,
        monthly_incentive_cost_eur=1.50,
        psi_reduction_bonus=0.18,
    ),
    ActionPolicy(
        action_id="ACT_RETENTION_DISCOUNT_10",
        label="Oferta Retención Proactiva (-10% Tarifa)",
        price_multiplier=0.90,
        monthly_incentive_cost_eur=0.50,
        psi_reduction_bonus=0.28,
    ),
    ActionPolicy(
        action_id="ACT_VIP_SAVE_15",
        label="Contención VIP / Escalamiento (-15% Tarifa)",
        price_multiplier=0.85,
        monthly_incentive_cost_eur=0.50,
        psi_reduction_bonus=0.35,
    ),
]


@dataclass
class DecisionVerdict:
    customer_id: int
    plan_segment: str
    psi_score: float
    sensitivity_tier: str
    recommended_action_id: str
    recommended_action_label: str
    recommended_price_eur: float
    baseline_ltv_12m_eur: float
    expected_net_ltv_12m_eur: float
    net_ltv_gain_eur: float
    expected_monthly_churn_pct: float
    estimated_elasticity: float
    decision_rationale: List[str]
    ltv_gain_p05_eur: float = 0.0
    ltv_gain_p95_eur: float = 0.0
    guardrail_violated: bool = False
    escalation_required: bool = False


class TelcoIntelligentDecisionArtifact:
    """
    Prescriptive Decision Engine maximizing Expected Net LTV under churn guardrails.
    """

    def __init__(self, artifact_path: Path = ARTIFACT_PATH) -> None:
        if not artifact_path.exists():
            from src.train_pipeline import run_pipeline
            run_pipeline(draws=1000, tune=800, max_portfolio_churn=0.045)
        self.bundle: Dict[str, Any] = joblib.load(artifact_path)
        self.bayes = self.bundle["bayesian_model"]
        self.hp = self.bundle["bayes_summary"]["global_hyperprior"]
        self.nlp_client = OdysseusPSIClient()

    def decide_customer(
        self,
        customer_id: int,
        plan_segment: str,
        current_price_eur: float,
        marginal_cost_eur: float,
        comp_price_eur: float,
        psi_score: Optional[float] = None,
        feedback_text: Optional[str] = None,
        tenure_months: int = 24,
        max_allowed_churn_pct: float = 4.5,
    ) -> DecisionVerdict:
        """
        Evaluate all candidate commercial policies and select the one maximizing
        Expected Net LTV (LTV_12m - Incentive Cost) subject to churn guardrail.
        """
        if feedback_text:
            nlp_out = self.nlp_client.extract_single(customer_id, feedback_text)
            psi_val = float(nlp_out["price_sensitivity_index"])
        elif psi_score is not None:
            psi_val = float(np.clip(psi_score, 0.0, 1.0))
        else:
            psi_val = 0.25

        post = self.bayes.segment_posteriors[plan_segment]
        base_p = post["base_reference_price_eur"]
        alpha_s = post["baseline_intercept_alpha"]
        beta_s = post["posterior_mean_elasticity"]

        eff_beta = beta_s * (1.0 + self.hp["psi_modulation_gamma"] * (psi_val - 0.42))

        if psi_val >= 0.60:
            tier = "Crítico"
        elif psi_val >= 0.35:
            tier = "Moderado"
        else:
            tier = "Inelástico"

        def eval_policy(pol: ActionPolicy, beta_override: Optional[float] = None) -> tuple[float, float, float]:
            p_new = max(marginal_cost_eur * 1.10, current_price_eur * pol.price_multiplier)
            adj_psi = max(0.0, psi_val - pol.psi_reduction_bonus)
            b_val = beta_s if beta_override is None else beta_override
            r = predict_monthly_retention_prob(
                price=p_new,
                base_price=base_p,
                comp_price=comp_price_eur,
                alpha_s=alpha_s,
                beta_s=b_val,
                psi_score=adj_psi,
                psi_gamma=self.hp["psi_modulation_gamma"],
                comp_cross=self.hp["competitor_cross_elasticity"],
                tenure_slope=self.hp["tenure_retention_slope"],
                avg_tenure_years=tenure_months / 12.0,
            )
            net_ltv = compute_expected_ltv(
                price=p_new,
                marginal_cost_eur=marginal_cost_eur,
                retention_prob=r,
                horizon_months=12,
                monthly_incentive_cost_eur=pol.monthly_incentive_cost_eur,
            )
            return float(net_ltv), float((1.0 - r) * 100.0), float(round(p_new, 2))

        baseline_ltv, base_churn_pct, _ = eval_policy(ACTION_CATALOG[1])  # Status Quo

        # Filter candidate actions by sensitivity tier & churn guardrail
        candidates: List[tuple[ActionPolicy, float, float, float]] = []
        for pol in ACTION_CATALOG:
            # Business rule: never apply +6% inflation hike to Critical-PSI customers
            if tier == "Crítico" and pol.action_id == "ACT_INFLATION_INDEX_PLUS_6":
                continue
            # Business rule: never give retention discount to Inelastic low-risk customers
            if tier == "Inelástico" and pol.action_id in {"ACT_RETENTION_DISCOUNT_10", "ACT_VIP_SAVE_15"}:
                continue
            net_ltv, ch_pct, p_new = eval_policy(pol)
            candidates.append((pol, net_ltv, ch_pct, p_new))

        feasible = [c for c in candidates if c[2] <= max_allowed_churn_pct]
        if feasible:
            best_pol, best_ltv, best_churn_pct, best_price = max(feasible, key=lambda x: x[1])
            guardrail_violated = False
            escalation_required = False
        else:
            # Fallback to minimum-churn candidate when no policy satisfies the guardrail
            best_pol, best_ltv, best_churn_pct, best_price = min(candidates, key=lambda x: x[2])
            guardrail_violated = best_churn_pct > max_allowed_churn_pct
            escalation_required = guardrail_violated

        beta_sd = float(post.get("posterior_sd", 0.15))
        ltv_low_b, _, _ = eval_policy(best_pol, beta_override=beta_s - 1.645 * beta_sd)
        ltv_high_b, _, _ = eval_policy(best_pol, beta_override=beta_s + 1.645 * beta_sd)
        gain_p05 = min(ltv_low_b - baseline_ltv, ltv_high_b - baseline_ltv)
        gain_p95 = max(ltv_low_b - baseline_ltv, ltv_high_b - baseline_ltv)

        rationale = [
            f"SENSITIVITY_TIER={tier} (PSI={psi_val:.3f})",
            f"CAUSAL_ELASTICITY={eff_beta:.3f}",
            f"NET_LTV_GAIN={best_ltv - baseline_ltv:+.2f} EUR (90% CI: [{gain_p05:+.2f}, {gain_p95:+.2f}]) vs Status Quo",
        ]
        if not guardrail_violated:
            rationale.append(f"CHURN_GUARDRAIL_OK ({best_churn_pct:.2f}% <= {max_allowed_churn_pct:.2f}%)")
        else:
            rationale.append(
                f"CHURN_GUARDRAIL_VIOLATED_HITL_ESCALATION ({best_churn_pct:.2f}% > {max_allowed_churn_pct:.2f}%)"
            )

        return DecisionVerdict(
            customer_id=customer_id,
            plan_segment=plan_segment,
            psi_score=round(psi_val, 4),
            sensitivity_tier=tier,
            recommended_action_id=best_pol.action_id,
            recommended_action_label=best_pol.label,
            recommended_price_eur=best_price,
            baseline_ltv_12m_eur=round(baseline_ltv, 2),
            expected_net_ltv_12m_eur=round(best_ltv, 2),
            net_ltv_gain_eur=round(best_ltv - baseline_ltv, 2),
            expected_monthly_churn_pct=round(best_churn_pct, 2),
            estimated_elasticity=round(eff_beta, 4),
            decision_rationale=rationale,
            ltv_gain_p05_eur=round(gain_p05, 2),
            ltv_gain_p95_eur=round(gain_p95, 2),
            guardrail_violated=guardrail_violated,
            escalation_required=escalation_required,
        )

    def decide_portfolio(self, export_csv: bool = True) -> Dict[str, Any]:
        """Run customer-level prescriptive decisions over the active cohort (1,200 clients)."""
        panel_df = load_causal_panel(
            DATA_DIR / "billing_panel.parquet",
            psi_features_path=DATA_DIR / "customer_psi_features.parquet",
        )
        latest_ts = panel_df["event_timestamp"].max()
        latest = panel_df[panel_df["event_timestamp"] == latest_ts].copy()

        verdicts = []
        uniform_ltv_list = []
        uniform_churn_list = []
        uniform_pol = ACTION_CATALOG[0]  # ACT_INFLATION_INDEX_PLUS_6

        for _, row in latest.iterrows():
            seg = str(row["plan_segment"])
            p_cur = float(row["price"])
            mc = float(row["marginal_cost"])
            cp = float(row["comp_price"])
            psi_v = float(row["psi_score"])
            ten_m = int(row["tenure_months"])
            verdicts.append(
                asdict(
                    self.decide_customer(
                        customer_id=int(row["customer_id"]),
                        plan_segment=seg,
                        current_price_eur=p_cur,
                        marginal_cost_eur=mc,
                        comp_price_eur=cp,
                        psi_score=psi_v,
                        tenure_months=ten_m,
                    )
                )
            )
            post = self.bayes.segment_posteriors[seg]
            p_u = max(mc * 1.10, p_cur * uniform_pol.price_multiplier)
            r_u = predict_monthly_retention_prob(
                price=p_u,
                base_price=post["base_reference_price_eur"],
                comp_price=cp,
                alpha_s=post["baseline_intercept_alpha"],
                beta_s=post["posterior_mean_elasticity"],
                psi_score=psi_v,
                psi_gamma=self.hp["psi_modulation_gamma"],
                comp_cross=self.hp["competitor_cross_elasticity"],
                tenure_slope=self.hp["tenure_retention_slope"],
                avg_tenure_years=ten_m / 12.0,
            )
            uniform_ltv_list.append(compute_expected_ltv(p_u, mc, r_u, horizon_months=12))
            uniform_churn_list.append((1.0 - r_u) * 100.0)

        dec_df = pd.DataFrame(verdicts)

        if export_csv:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            dec_df.to_csv(REPORTS_DIR / "intelligent_decisions_portfolio.csv", index=False)

        action_summary = (
            dec_df.groupby(["recommended_action_id", "recommended_action_label"])
            .agg(
                customers=("customer_id", "count"),
                avg_psi=("psi_score", "mean"),
                total_net_ltv_gain_eur=("net_ltv_gain_eur", "sum"),
                avg_churn_pct=("expected_monthly_churn_pct", "mean"),
            )
            .reset_index()
            .round(2)
            .to_dict("records")
        )

        tot_base = float(dec_df["baseline_ltv_12m_eur"].sum())
        tot_opt = float(dec_df["expected_net_ltv_12m_eur"].sum())
        tot_uniform = float(sum(uniform_ltv_list))
        avg_opt_churn = float(dec_df["expected_monthly_churn_pct"].mean())
        avg_uniform_churn = float(np.mean(uniform_churn_list))

        return {
            "total_customers_evaluated": int(len(dec_df)),
            "baseline_portfolio_ltv_eur": round(tot_base, 2),
            "prescribed_net_ltv_eur": round(tot_opt, 2),
            "net_ltv_uplift_eur": round(tot_opt - tot_base, 2),
            "net_ltv_uplift_pct": round(((tot_opt / max(1e-6, tot_base)) - 1.0) * 100.0, 2),
            "uniform_policy_benchmark": {
                "uniform_plus6_ltv_eur": round(tot_uniform, 2),
                "uniform_plus6_avg_churn_pct": round(avg_uniform_churn, 2),
                "prescribed_avg_churn_pct": round(avg_opt_churn, 2),
                "churn_reduction_vs_uniform_pp": round(avg_uniform_churn - avg_opt_churn, 3),
                "ltv_delta_vs_uniform_eur": round(tot_opt - tot_uniform, 2),
            },
            "action_distribution": action_summary,
        }


if __name__ == "__main__":
    artifact = TelcoIntelligentDecisionArtifact()
    summary = artifact.decide_portfolio(export_csv=True)
    print("=" * 78)
    print("ODYSSEUS INTELLIGENT DECISION ARTIFACT - PORTFOLIO PRESCRIPTION SUMMARY")
    print("=" * 78)
    print("  - Portfolio Summary:", {k: v for k, v in summary.items() if k != "action_distribution"})
    for act in summary["action_distribution"]:
        print(
            f"      * {act['recommended_action_id']:28s} | n={act['customers']:4d} "
            f"| Avg PSI={act['avg_psi']:.2f} | Net Gain=+{act['total_net_ltv_gain_eur']:,.2f} EUR "
            f"| Churn={act['avg_churn_pct']:.2f}%"
        )
    print("=" * 78)
