"""
Benchmark NLP Clásico (Scikit-learn TF-IDF + LogisticRegression / Ridge) vs. Odysseus ABSA
(`odysseus_nlp/sklearn_nlp_baseline.py`).

Utiliza exactamente el mismo corpus (`data/raw_support_tickets.csv`, 3,120 tickets)
con validación cruzada `GroupKFold(groups=customer_id)` libre de fuga de datos para:
1. Clasificación multiclase de tópicos/sentimiento (`TfidfVectorizer` + `LogisticRegression`).
2. Predicción binaria de riesgo de churn desde texto (`ROC-AUC` out-of-fold).
3. Regresión de sensibilidad al precio (`TfidfVectorizer` + `Ridge`) comparada frente a
   `OdysseusPSIClient` (ABSA + decaimiento causal) contra `true_psi_latent`.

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

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from odysseus_nlp.absa_extractor import _deterministic_absa_fallback, scrub_pii
from odysseus_nlp.extract_psi import OdysseusPSIClient

DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"


def run_sklearn_nlp_benchmark(
    tickets_csv: Path = DATA_DIR / "raw_support_tickets.csv",
    billing_parquet: Path = DATA_DIR / "billing_panel.parquet",
    n_splits: int = 5,
    export_json: bool = True,
) -> Dict[str, Any]:
    """Run GroupKFold Scikit-learn TF-IDF baselines vs. Odysseus ABSA on the 3,120-ticket corpus."""
    df = pd.read_csv(tickets_csv)
    df.columns = [c.strip() for c in df.columns]
    df["clean_text"] = df["text"].astype(str).apply(scrub_pii)

    # Extract Odysseus ABSA signals on the exact same tickets
    client = OdysseusPSIClient()
    df["absa_topic"] = [_deterministic_absa_fallback(t).primary_topic for t in df["clean_text"]]
    df["odysseus_psi"] = [
        float(client.extract_single(int(r["customer_id"]), str(r["text"]))["price_sensitivity_index"])
        for _, r in df.iterrows()
    ]

    # Join customer-level churn indicator from billing_panel.parquet
    if billing_parquet.exists():
        bp = pd.read_parquet(billing_parquet)
        cust_churn = (
            bp.groupby("customer_id")["retained"]
            .min()
            .apply(lambda r: int(1 - r))
            .to_dict()
        )
        df["customer_churned"] = df["customer_id"].map(cust_churn).fillna(0).astype(int)
    else:
        df["customer_churned"] = 0

    X = df["clean_text"].to_numpy()
    groups = df["customer_id"].to_numpy()
    y_topic = df["absa_topic"].to_numpy()
    y_psi = df["true_psi_latent"].to_numpy(dtype=float)
    y_churn = df["customer_churned"].to_numpy(dtype=int)

    gkf = GroupKFold(n_splits=n_splits)

    oof_topic_pred = np.empty(len(df), dtype=object)
    oof_psi_pred = np.zeros(len(df), dtype=float)
    oof_churn_prob = np.zeros(len(df), dtype=float)

    for tr_idx, va_idx in gkf.split(X, y_topic, groups=groups):
        clf_topic = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)),
                ("clf", LogisticRegression(max_iter=1000, C=2.0, random_state=42)),
            ]
        )
        clf_topic.fit(X[tr_idx], y_topic[tr_idx])
        oof_topic_pred[va_idx] = clf_topic.predict(X[va_idx])

        reg_psi = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)),
                ("reg", Ridge(alpha=2.0, random_state=42)),
            ]
        )
        reg_psi.fit(X[tr_idx], y_psi[tr_idx])
        oof_psi_pred[va_idx] = np.clip(reg_psi.predict(X[va_idx]), 0.0, 1.0)

        if len(np.unique(y_churn[tr_idx])) > 1:
            clf_churn = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)),
                    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            )
            clf_churn.fit(X[tr_idx], y_churn[tr_idx])
            oof_churn_prob[va_idx] = clf_churn.predict_proba(X[va_idx])[:, 1]

    topic_acc = float(accuracy_score(y_topic, oof_topic_pred))
    topic_f1 = float(f1_score(y_topic, oof_topic_pred, average="macro"))

    rho_sklearn = float(spearmanr(oof_psi_pred, y_psi).statistic)
    mae_sklearn = float(mean_absolute_error(y_psi, oof_psi_pred))

    rho_odysseus = float(spearmanr(df["odysseus_psi"], y_psi).statistic)
    mae_odysseus = float(mean_absolute_error(y_psi, df["odysseus_psi"]))

    churn_auc_text = (
        float(roc_auc_score(y_churn, oof_churn_prob))
        if len(np.unique(y_churn)) > 1
        else 0.5
    )

    # Fit full topic model to inspect top predictive n-grams per topic
    full_topic_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)),
            ("clf", LogisticRegression(max_iter=1000, C=2.0, random_state=42)),
        ]
    )
    full_topic_pipe.fit(X, y_topic)
    feat_names = np.array(full_topic_pipe.named_steps["tfidf"].get_feature_names_out())
    coefs = full_topic_pipe.named_steps["clf"].coef_
    classes = full_topic_pipe.named_steps["clf"].classes_
    top_ngrams: Dict[str, List[str]] = {}
    for i, cls_name in enumerate(classes):
        top_idx = np.argsort(coefs[i])[-5:][::-1]
        top_ngrams[str(cls_name)] = [str(feat_names[j]) for j in top_idx]

    report: Dict[str, Any] = {
        "dataset": str(tickets_csv.name),
        "total_tickets": int(len(df)),
        "unique_customers": int(df["customer_id"].nunique()),
        "cv_scheme": f"GroupKFold({n_splits}, groups=customer_id)",
        "sklearn_topic_classifier": {
            "model": "TfidfVectorizer(1,2) + LogisticRegression",
            "oof_accuracy": round(topic_acc, 4),
            "oof_macro_f1": round(topic_f1, 4),
            "top_ngrams_by_topic": top_ngrams,
        },
        "sklearn_churn_from_text_only": {
            "model": "TfidfVectorizer(1,2) + LogisticRegression(balanced)",
            "oof_roc_auc": round(churn_auc_text, 4),
            "insight": "Texto aislado sin elasticidad causal ni tarifa tiene poder limitado sobre churn.",
        },
        "psi_estimation_comparison": {
            "sklearn_tfidf_ridge": {
                "spearman_rho_vs_latent": round(rho_sklearn, 4),
                "mae": round(mae_sklearn, 4),
            },
            "odysseus_absa_semantic": {
                "spearman_rho_vs_latent": round(rho_odysseus, 4),
                "mae": round(mae_odysseus, 4),
            },
        },
    }

    if export_json:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(REPORTS_DIR / "sklearn_nlp_benchmark.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def train_live_sklearn_scorer(
    tickets_csv: Path = DATA_DIR / "raw_support_tickets.csv",
) -> tuple[Pipeline, Pipeline]:
    """Train lightweight TF-IDF topic classifier and Ridge PSI regressor for interactive Streamlit UI."""
    df = pd.read_csv(tickets_csv)
    df.columns = [c.strip() for c in df.columns]
    X = df["text"].astype(str).apply(scrub_pii).to_numpy()
    y_topic = np.array([_deterministic_absa_fallback(t).primary_topic for t in X])
    y_psi = df["true_psi_latent"].to_numpy(dtype=float)

    clf_topic = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)),
            ("clf", LogisticRegression(max_iter=1000, C=2.0, random_state=42)),
        ]
    ).fit(X, y_topic)

    reg_psi = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)),
            ("reg", Ridge(alpha=2.0, random_state=42)),
        ]
    ).fit(X, y_psi)

    return clf_topic, reg_psi


if __name__ == "__main__":
    rep = run_sklearn_nlp_benchmark(export_json=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
