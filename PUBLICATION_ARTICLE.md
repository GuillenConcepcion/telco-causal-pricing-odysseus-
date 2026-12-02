# From Unstructured Support Tickets to Guardrailed Causal Pricing: Combining Local ABSA NLP, Hierarchical Bayes, and Orthogonal DML-IV in Telecommunications

**Author:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) — *Senior Data Scientist & MLOps Engineer*  
**Contact:** [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) • [GitHub](https://github.com/GuillenConcepcion) • `guillenconcepcion@gmail.com`  
**Repository:** [GuillenConcepcion/telco-causal-pricing-odysseus-](https://github.com/GuillenConcepcion/telco-causal-pricing-odysseus-) • [`README.md`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/README.md)

---

## Abstract

Subscription telecommunications businesses face a dual margin trap when adjusting tariffs: uniform inflation hikes trigger avoidable churn among price-sensitive subscribers, while blanket retention discounts sacrifice EBITDA on inelastic cohorts. Most open-source pricing or NLP projects solve only one fragment of this problem—either classifying ticket sentiment in isolation without connecting it to revenue optimization, or fitting causal elasticity models in disconnected notebooks without online serving or PII protection.

This work presents an end-to-end, production-oriented causal pricing engine (**Odysseus Telco Causal Pricing & LTV Optimization**) evaluated across **`1,200` active subscribers** (`7,200` longitudinal customer-month observations) and **`3,120` bilingual support tickets**. By combining **100% local PII-scrubbed Aspect-Based Sentiment Analysis (ABSA)**, **Hierarchical Bayesian Elasticity with directional economic priors**, **Cross-Fitted Double Machine Learning with Instrumental Variables (`GroupKFold` + Placebo Permutation)**, and a **churn-guardrailed Prescriptive Decision Artifact**, the system achieves:
* **`+20.81%` 12-month LTV uplift** under constrained SLSQP optimization (`$464,044.21` $\rightarrow$ **`$560,593.71`**) at **`2.12%` monthly churn** (well below the `4.50%` commercial cap).
* **`+6.71%` Net LTV gain (`+30,872.36 €`)** at the individual customer decision level with **`[P05, P95]` credible risk bands** and **Human-in-the-Loop (HITL)** guardrail escalation, reducing churn by **`0.054 pp`** relative to a flat `+6%` uniform tariff hike.
* Empirical proof that **text-only churn classification (`Scikit-learn TF-IDF + LogisticRegression`) achieves only `ROC-AUC = 0.5129`**, demonstrating why NLP signals must be coupled with causal price elasticity to drive commercial ROI.

---

## 1. Introduction & Business Problem

In telecommunications, applying a single average price elasticity destroys value at both tails of the subscriber distribution:
1. **Over-pricing sensitive cohorts:** Customers already expressing billing frustration or competitor comparison in support tickets churn disproportionately when exposed to linear price increases.
2. **Under-monetizing inelastic cohorts:** Blanket price freezes or untargeted retention bonuses erode EBITDA on low-sensitivity segments.

Moreover, observational pricing data suffers from **price endogeneity**: historical discounts are selectively granted to high-churn-risk customers, biasing naive OLS elasticity estimates toward zero or even positive ("wrong-sign") price coefficients.

---

## 2. Materials & Methods

### 2.1 End-to-End Architecture
The platform separates offline causal discovery from low-latency online serving ([`reports/architecture_end_to_end.html`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/reports/architecture_end_to_end.html)):
* **Local PII-Safe NLP Layer (`odysseus_nlp/`):** Scrubs emails, phone numbers, and account IDs (`[EMAIL]`, `[PHONE]`, `[ACCOUNT_ID]`) prior to ABSA extraction (`billing_shock`, `plan_downgrade`, `network_quality`, `general_support`), aggregating historical signals via exponential decay ($\tau = 30\text{ days}$) into a bounded Price Sensitivity Index $PSI_{it} \in [0, 1]$ without future leakage.
* **NLP Benchmark Layer (`odysseus_nlp/sklearn_nlp_baseline.py`):** Evaluates `TfidfVectorizer(1,2)` + `LogisticRegression` / `Ridge` under **`GroupKFold(5, groups=customer_id)`** on the exact same `3,120`-ticket corpus to benchmark classic supervised NLP against causal ABSA.
* **Hierarchical Bayesian Elasticity (`src/causal/bayesian_elasticity.py`):** Estimates segment-level own-price elasticities $\beta_s$ modulated by $PSI_{it}$:
  $$\beta^{\text{eff}}_{is} = \beta_s \cdot \left(1 + \gamma_{\text{PSI}} \cdot (PSI_{it} - 0.42)\right)$$
  with directional economic bounds ($\beta_s \le -0.05$, $\gamma_{\text{PSI}} \ge 0$, $\beta_{\text{comp}} \le 0$).
* **Causal Validation (`src/causal/dml_validation.py`):** Uses **Cross-Fitted DML-IV** (Chernozhukov et al., 2018) with **`GroupKFold(groups=customer_id)`** on the observed binary outcome `retained`, instrumenting price variation via wholesale spectrum cost shocks (`wholesale_spectrum_cost_idx`) and verifying exclusion/relevance via a **Placebo Permutation Test**.
* **Prescriptive Decision Artifact (`src/optimization/decision_artifact.py`):** Evaluates discrete commercial policies (`ACT_INFLATION_INDEX_PLUS_6`, `ACT_STATUS_QUO`, `ACT_VALUE_BONUS_5G`, `ACT_RETENTION_DISCOUNT_10`, `ACT_VIP_SAVE_15`) via the shared [`retention_kernel.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/src/causal/retention_kernel.py), emitting **`[P05, P95]`** uncertainty intervals and explicit **`guardrail_violated` / `escalation_required`** HITL flags.

---

## 3. Empirical Results & Ablation Studies

### 3.1 Causal Identification & Endogeneity Correction
* **First-Stage Instrument Relevance:** $F = 11,484.99 \gg 10$ (Stock-Yogo threshold), confirming strong exogenous instrument relevance.
* **Placebo Permutation Test:** Permuting the residualized instrument collapses relevance to $F_{\text{placebo}} = 0.47$ (`placebo_test_passed = True`).
* **Orthogonal DML-IV ATE:** $\hat{\tau}_{\text{DML-IV}} = -0.0152$ on observed binary `retained` across `7,200` panel observations.

### 3.2 NLP Benchmark (`3,120` Tickets, `GroupKFold`)
| Task / Model | Metric | Observed Result | Interpretation |
| :--- | :--- | :---: | :--- |
| **Sklearn Topic Classifier** (`TF-IDF + LogisticRegression`) | OOF Macro-F1 | **`1.000`** | Lexical separation of the 4 ABSA ticket topics is clean. |
| **Sklearn Churn from Text Only** (`Balanced Logistic`) | OOF ROC-AUC | **`0.5129`** | **Near-random:** text alone without price & elasticity cannot predict churn. |
| **Sklearn PSI Regressor** (`TF-IDF + Ridge`) | Spearman $\rho$ vs. latent | **`0.5157`** | Supervised TF-IDF Ridge captures continuous sensitivity well (`MAE = 0.1001`). |
| **Odysseus ABSA** (`extract_single`, uncalibrated) | Spearman $\rho$ vs. latent | **`0.3765`** | Zero-shot ABSA provides domain structure without requiring latent labels. |

![NLP Benchmark and Decision Artifact](reports/figures/06_nlp_benchmark_and_decision_artifact.png)

### 3.3 Portfolio & Customer-Level Financial Impact
* **SLSQP Segment Optimization (`12` segments `Plan × PSI Band`):** Increases 12-month LTV from **`$464,044.21`** to **`$560,593.71`** (**`+20.81%`**) at **`2.12%`** monthly churn.
* **Prescriptive Decision Artifact (`N = 1,200`):** Increases net LTV from **`459,981.74 €`** to **`490,854.10 €`** (**`+30,872.36 €`**, **`+6.71%`** vs. *Status Quo*).
* **Uniform Policy Benchmark (`+6%` flat):** A uniform `+6%` hike yields `497,547.22 €` at `2.28%` churn vs. `2.23%` under the guardrailed policy, quantifying **`0.054 pp`** of churn protection at an explicit guardrail cost of `6,693.12 €`.

---

## 4. Related Work & Reproducibility
This architecture builds upon and unifies four strands of open research:
* **Guardrailed Elasticity Pricing** ([arXiv:2512.20932v1](https://arxiv.org/html/2512.20932v1), Dec 2025) — churn-aware subscription pricing with support sentiment as an early misalignment signal.
* **EconML** ([Customer Segmentation & Pricing](https://github.com/py-why/EconML/blob/main/notebooks/CustomerScenarios/Case%20Study%20-%20Customer%20Segmentation%20at%20An%20Online%20Media%20Company.ipynb)) — CATE-driven targeted pricing vs. uniform policies.
* **PyMC Labs** ([Dynamic Pricing Across Regions](https://pathmc.pymc-labs.com/docs/examples/applied-models/dynamic_pricing.html)) & **[burningcost/bayesian-pricing](https://github.com/burningcost/bayesian-pricing)** — hierarchical partial pooling and avoiding the positive price-coefficient trap.

All results are fully reproducible locally via `python -m src.train_pipeline --draws 1000 --tune 800 --max-churn 0.045` and verified by **`13/13` automated `pytest` checks** (`FastAPI` serving, `GET /monitoring/drift` PSI monitoring, `Streamlit` + standalone HTML5 dashboard).

---

## 5. Ready-to-Publish Social Post (LinkedIn)

> 🚀 **How do you turn 3,120 raw Telco support tickets into +20.8% 12-month LTV without leaking PII or triggering churn?**
>
> Most pricing & NLP projects stop halfway: either they build a Scikit-learn sentiment classifier in isolation (`ROC-AUC = 0.51` on churn in our benchmark!) or they fit causal elasticity in a notebook that never reaches production.
>
> I just published **Odysseus Telco Causal Pricing & LTV Optimization**, an end-to-end MLOps & Causal AI blueprint combining:
> 1️⃣ **Local PII-Safe ABSA NLP** (`Ollama + ChromaDB`) + **Scikit-learn TF-IDF Benchmark** (`GroupKFold` by `customer_id`).  
> 2️⃣ **Hierarchical Bayesian Elasticity** with directional economic priors + **Orthogonal DML-IV** (`F = 11,485`, Placebo `F = 0.47`).  
> 3️⃣ **Prescriptive Decision Engine** with `[P05, P95]` risk bands, **HITL churn guardrails**, and **FastAPI** (`/decision/prescribe`, `/monitoring/drift`) + **Streamlit / Plotly.js Cockpit**.  
>
> 📊 Verified impact: **+20.81% LTV** under constrained SLSQP optimization (`2.12%` churn < `4.50%` cap) and **+6.71% Net LTV (`+30,872 €`)** at the customer decision level.
>
> Full code, architecture diagram, and reproducible `pytest` suite (`13/13` passing) on GitHub! 👇  
> `#CausalAI #MLOps #BayesianEconometrics #DynamicPricing #DataScience #FastAPI #PyMC #EconML`
