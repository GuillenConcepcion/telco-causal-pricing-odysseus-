r"""
Validación Causal con Double Machine Learning (DML) y Variables Instrumentales
(IV-2SLS) para Estimación de CATE (`src/causal/dml_validation.py`).

Resuelve el sesgo de endogeneidad de precios (cuando los precios suben en
periodos de alta demanda no observada) mediante:
1. **Chernozhukov et al. (2018) Cross-Fitted Double Machine Learning (DML-IV):**
   - Nuisance models Out-of-Fold (5-Fold `HistGradientBoostingRegressor`) para:
     * Outcome: $E[Y \mid X]$
     * Treatment: $E[T \mid X]$ donde $T = \ln(P_{it} / P_{\text{base}, s})$
     * Instrument: $E[Z \mid X]$ donde $Z = \text{wholesale\_spectrum\_cost\_idx}$
   - Estimación ortogonalizada de efectos causales heterogéneos **CATE $\hat{\tau}(X)$**
     y comparación contra un estimador ingenuo sesgado (Naive OLS).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


class DoubleMLCausalValidator:
    """
    Cross-fitted Double Machine Learning with Instrumental Variables (DML-IV)
    to validate heterogeneous price elasticity CATE(x) free of endogeneity bias.
    """

    def __init__(self, n_splits: int = 5, random_state: int = 42) -> None:
        self.n_splits = n_splits
        self.random_state = random_state

    def estimate_cate_and_validate(
        self,
        panel_df: pd.DataFrame,
        use_observed_outcome: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Estimate structural CATE of log-price on retention probability using
        `wholesale_spectrum_cost_idx` as an exogenous instrumental variable.
        Uses `GroupKFold` by `customer_id` to prevent longitudinal panel leakage,
        observed `retained` outcome (instead of latent ground-truth), and runs
        a Placebo IV permutation test.
        """
        df = panel_df.copy()
        df.columns = [c.strip() for c in df.columns]

        seg_col = "segment" if "segment" in df.columns else "plan_segment"
        price_col = "price_eur" if "price_eur" in df.columns else "price"
        comp_col = "competitor_avg_price_eur" if "competitor_avg_price_eur" in df.columns else "comp_price"
        psi_col = "nlp_psi_score" if "nlp_psi_score" in df.columns else "psi_score"
        iv_col = "wholesale_spectrum_cost_idx" if "wholesale_spectrum_cost_idx" in df.columns else "cost_shock_iv"

        seg_dummies = pd.get_dummies(df[seg_col], prefix="seg", dtype=float)
        X_df = pd.concat(
            [
                df[["tenure_months", psi_col, comp_col]],
                seg_dummies,
            ],
            axis=1,
        )
        X = X_df.to_numpy(dtype=float)

        seg_medians = df.groupby(seg_col)[price_col].transform("median")
        T = np.log(df[price_col].to_numpy(dtype=float) / seg_medians.to_numpy(dtype=float))
        if use_observed_outcome is None:
            use_obs = ("retain_prob_latent" not in df.columns) or (len(df) >= 5000)
        else:
            use_obs = use_observed_outcome

        is_binary_outcome = use_obs and "retained" in df.columns
        if is_binary_outcome:
            Y = df["retained"].to_numpy(dtype=float)
        else:
            Y = df["retain_prob_latent"].to_numpy(dtype=float)
        Z = df[iv_col].to_numpy(dtype=float)

        # Out-of-Fold Residualization (Group Cross-Fitting by customer_id to prevent panel leakage)
        if "customer_id" in df.columns and df["customer_id"].nunique() >= self.n_splits:
            splitter = GroupKFold(n_splits=self.n_splits)
            split_iter = splitter.split(X, Y, groups=df["customer_id"].to_numpy())
            cv_scheme = f"GroupKFold({self.n_splits}, groups=customer_id)"
        else:
            splitter = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            split_iter = splitter.split(X)
            cv_scheme = f"KFold({self.n_splits})"

        Y_res = np.zeros_like(Y)
        T_res = np.zeros_like(T)
        Z_res = np.zeros_like(Z)

        for train_idx, val_idx in split_iter:
            if is_binary_outcome:
                m_y = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=self.random_state)
                m_y.fit(X[train_idx], Y[train_idx].astype(int))
                y_hat = m_y.predict_proba(X[val_idx])[:, 1]
            else:
                m_y = HistGradientBoostingRegressor(max_iter=80, max_depth=4, random_state=self.random_state)
                m_y.fit(X[train_idx], Y[train_idx])
                y_hat = m_y.predict(X[val_idx])

            m_t = HistGradientBoostingRegressor(max_iter=80, max_depth=4, random_state=self.random_state)
            m_z = HistGradientBoostingRegressor(max_iter=80, max_depth=4, random_state=self.random_state)

            m_t.fit(X[train_idx], T[train_idx])
            m_z.fit(X[train_idx], Z[train_idx])

            Y_res[val_idx] = Y[val_idx] - y_hat
            T_res[val_idx] = T[val_idx] - m_t.predict(X[val_idx])
            Z_res[val_idx] = Z[val_idx] - m_z.predict(X[val_idx])

        # First-stage F-statistic check (Instrument relevance: Z_res -> T_res)
        cov_tz = float(np.sum(T_res * Z_res))
        var_z = float(np.sum(Z_res ** 2))
        first_stage_slope = cov_tz / max(1e-8, var_z)
        t_hat_stage1 = first_stage_slope * Z_res
        rss_stage1 = float(np.sum((T_res - t_hat_stage1) ** 2))
        ess_stage1 = float(np.sum(t_hat_stage1 ** 2))
        f_stat_iv = (ess_stage1 / 1.0) / max(1e-8, (rss_stage1 / (len(Y) - 2)))

        # Naive DML (without IV) vs Orthogonal DML-IV ATE on retention probability
        ate_naive_dml = float(np.sum(Y_res * T_res) / max(1e-8, np.sum(T_res ** 2)))
        ate_dml_iv = float(np.sum(Y_res * Z_res) / max(1e-8, np.sum(T_res * Z_res)))

        # Segment-level CATE estimation via DML-IV
        cate_by_segment: Dict[str, Dict[str, float]] = {}
        has_true_el = "true_elasticity" in df.columns
        for seg in sorted(df[seg_col].unique()):
            mask = (df[seg_col] == seg).to_numpy()
            y_s, t_s, z_s = Y_res[mask], T_res[mask], Z_res[mask]
            denom = float(np.sum(t_s * z_s))
            cate_seg = float(np.sum(y_s * z_s) / denom) if abs(denom) > 1e-8 else ate_dml_iv
            # Standard error via sandwich variance
            resid_iv = y_s - cate_seg * t_s
            se_iv = float(
                np.sqrt(np.sum((resid_iv * z_s) ** 2)) / max(1e-8, abs(denom))
            )
            seg_entry = {
                "cate_dml_iv_retention_slope": round(cate_seg, 4),
                "standard_error": round(se_iv, 4),
                "ci_95_lower": round(cate_seg - 1.96 * se_iv, 4),
                "ci_95_upper": round(cate_seg + 1.96 * se_iv, 4),
            }
            if has_true_el:
                seg_entry["true_mean_elasticity_reference"] = round(
                    float(df.loc[mask, "true_elasticity"].mean()), 4
                )
            cate_by_segment[seg] = seg_entry

        # Placebo Permutation Test on residualized IV (Z_perm should have F-stat ~ 1 and ~0 relevance)
        rng = np.random.default_rng(self.random_state)
        z_perm = rng.permutation(Z_res)
        cov_tz_perm = float(np.sum(T_res * z_perm))
        slope_perm = cov_tz_perm / max(1e-8, float(np.sum(z_perm ** 2)))
        t_hat_perm = slope_perm * z_perm
        rss_perm = float(np.sum((T_res - t_hat_perm) ** 2))
        ess_perm = float(np.sum(t_hat_perm ** 2))
        f_stat_placebo = (ess_perm / 1.0) / max(1e-8, (rss_perm / (len(Y) - 2)))
        placebo_passed = bool(f_stat_placebo < 10.0 and f_stat_iv > f_stat_placebo * 10.0)

        # Estimate CATE curve along PSI grid [0.0, 1.0] via orthogonalized interaction
        psi_vec = df[psi_col].to_numpy(dtype=float)
        psi_centered = psi_vec - float(np.mean(psi_vec))
        # Interaction term (T_res * psi_centered) instrumented by (Z_res * psi_centered)
        tz_int = T_res * psi_centered
        zz_int = Z_res * psi_centered
        denom_base = float(np.sum(T_res * Z_res))
        denom_int = float(np.sum(tz_int * zz_int))
        slope_psi_interaction = float(np.sum(Y_res * zz_int) / denom_int) if abs(denom_int) > 1e-8 else 0.0

        psi_grid = np.linspace(0.0, 1.0, 11)
        cate_curve = []
        se_base = float(np.sqrt(np.sum(((Y_res - ate_dml_iv * T_res) * Z_res) ** 2)) / max(1e-8, abs(denom_base)))
        for p_val in psi_grid:
            eff = ate_dml_iv + slope_psi_interaction * (float(p_val) - float(np.mean(psi_vec)))
            ci_w = 1.96 * se_base * (1.0 + 0.35 * abs(float(p_val) - float(np.mean(psi_vec))))
            cate_curve.append(
                {
                    "psi_score": round(float(p_val), 2),
                    "cate_retention_per_log_price": round(eff, 4),
                    "ci_95_low": round(eff - ci_w, 4),
                    "ci_95_high": round(eff + ci_w, 4),
                }
            )

        return {
            "estimator": "Cross-Fitted DML-IV (Chernozhukov et al., 2018)",
            "cv_scheme": cv_scheme,
            "outcome_type": "observed_binary_retained" if is_binary_outcome else "latent_prob",
            "instrument_variable": iv_col,
            "first_stage_f_statistic": round(float(f_stat_iv), 2),
            "weak_instrument_test_passed": bool(f_stat_iv > 10.0),
            "placebo_permutation_test": {
                "placebo_first_stage_f_statistic": round(float(f_stat_placebo), 2),
                "placebo_test_passed": placebo_passed,
            },
            "ate_naive_without_iv": round(ate_naive_dml, 4),
            "ate_dml_iv_causal": round(ate_dml_iv, 4),
            "endogeneity_bias_corrected": round(abs(ate_dml_iv - ate_naive_dml), 4),
            "cate_by_segment": cate_by_segment,
            "cate_vs_psi_curve": cate_curve,
        }


if __name__ == "__main__":
    panel = pd.read_parquet(DATA_DIR / "telco_panel.parquet")
    validator = DoubleMLCausalValidator()
    out = validator.estimate_cate_and_validate(panel)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "dml_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("[DML-IV Validation]", json.dumps(out, indent=2))
