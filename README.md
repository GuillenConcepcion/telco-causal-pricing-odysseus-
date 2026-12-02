<div align="center">
  <img src="images/telco_causal_pricing_banner.jpg" alt="Telco Causal Pricing & LTV Optimization Banner" width="100%" />
</div>

# 📡 Telco Causal Pricing & LTV Optimization Engine (NLP + Bayesian Econometrics + Odysseus)

<div align="center">
  <img src="images/guillen_logo.png" alt="Guillen Concepcion Logo" width="110" onerror="this.style.display='none'"/>
  <h3>Odysseus AI Platform & Predictive MLOps Framework</h3>
  <p><strong>Lead Architect:</strong> <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">Guillén Concepción</a> <em>(Senior Data Scientist & MLOps Engineer)</em></p>
  <p>
    <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">LinkedIn</a> •
    <a href="https://github.com/GuillenConcepcion">GitHub</a> •
    <a href="https://github.com/GuillenConcepcion/telco-causal-pricing-odysseus-">Repositorio Oficial</a> •
    <a href="mailto:guillenconcepcion@gmail.com">guillenconcepcion@gmail.com</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/LTV_12m_Uplift-+20.81%25_(SLSQP)-0f766e?style=for-the-badge" alt="LTV Uplift"/>
    <img src="https://img.shields.io/badge/Prescriptive_Net_LTV-+6.71%25_(+30.8k_EUR)-0284c7?style=for-the-badge" alt="Prescriptive LTV"/>
    <img src="https://img.shields.io/badge/DML--IV_First--Stage_F-11484.99_(GroupKFold)-1d4ed8?style=for-the-badge" alt="Strong IV"/>
    <img src="https://img.shields.io/badge/Optimal_Churn-2.12%25_(Cap_4.5%25)-6d28d9?style=for-the-badge" alt="Churn"/>
    <img src="https://img.shields.io/badge/Pytest_CI-13%2F13_Passed-15803d?style=for-the-badge" alt="Pytest Passed"/>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
    <img src="https://img.shields.io/badge/FastAPI-Serving_%26_Drift-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"/>
    <img src="https://img.shields.io/badge/Streamlit-Cockpit_Interactivo-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
    <img src="https://img.shields.io/badge/Scikit--learn-TF--IDF_%2B_GroupKFold-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
    <img src="https://img.shields.io/badge/PyMC_%7C_SciPy-Bayes_%2B_SLSQP-1e40af?style=flat-square" alt="PyMC SciPy"/>
    <img src="https://img.shields.io/badge/Feast_%2B_Redis-Feature_Store-dc2626?style=flat-square" alt="Feast Redis"/>
    <img src="https://img.shields.io/badge/Ollama_%2B_ChromaDB-PII--Safe_NLP-7c3aed?style=flat-square" alt="Ollama ChromaDB"/>
    <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker"/>
  </p>
</div>

---

> **Impacto Contrafactual Verificado para Dirección:**
> * **Optimización de Portafolio (`SLSQP`):** **+20.81 % en LTV a 12 meses** (`$464,044.21` $\rightarrow$ **`$560,593.71`**, **`+$96,549.50`**) manteniendo el *churn* mensual en **`2.12 %`** (muy por debajo del techo comercial de `4.50 %`).
> * **Artefacto Prescriptivo por Cliente (`TelcoIntelligentDecisionArtifact`, `N=1,200`):** **`+6.71 %` de LTV Neto** (**`+30,872.36 €`** vs. *Status Quo*) con bandas de riesgo **`[P05, P95]`**, escalamiento **HITL** ante violación de *guardrails* y **`-0.054 pp`** menos de *churn* frente a una subida uniforme del `+6 %`.
> * **Rigor Causal & Privacidad:** `0 %` exposición de PII, `GroupKFold` libre de *panel leakage*, instrumento fuerte ($F = 11,484.99 \gg 10$) y Test Placebo superado ($F_{\text{placebo}} = 0.47$).
>
> 📊 **Presentación para Directores (C-Level):** [`EXECUTIVE_REPORT.md`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/EXECUTIVE_REPORT.md) *(Análisis CoNVO, 3 Actos, Fórmulas Técnicas, Métricas y Glosario)*

---

## 1. Problema de Negocio

En telecomunicaciones, tratar toda la base de suscriptores con una única elasticidad promedio destruye valor por ambos extremos:
* **Sobre-ajuste a clientes sensibles:** Incrementos lineales disparan la fuga (*churn*) en suscriptores que ya expresaron frustración tarifaria en soporte.
* **Sub-monetización de clientes inelásticos:** Descuentos generalizados o tarifas congeladas regalan margen en segmentos con alta disposición a pagar.

Este proyecto demuestra cómo convertir **texto no estructurado** (tickets de soporte y reseñas) en una variable econométrica auditable (**Price Sensitivity Index, $PSI \in [0, 1]$**) procesada **100 % en local** (protegiendo PII mediante **Odysseus/Ollama + ChromaDB**), validar su efecto causal frente a endogeneidad y optimizar el precio óptimo por segmento maximizando el **Lifetime Value (LTV)** bajo restricciones comerciales.

---

## 2. Arquitectura End-to-End ([Ver Diagrama HTML5 Interactivo](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/reports/architecture_end_to_end.html))

```mermaid
flowchart LR
    A[Tickets de Soporte / Reseñas<br/>3,120 Registros] --> B[Odysseus Local NLP<br/>Ollama ABSA + ChromaDB + PII Scrub]
    A --> B2[Benchmark NLP Clásico<br/>Scikit-learn TF-IDF + GroupKFold]
    B --> C[Índice Causal PSI<br/>Decaimiento Exponencial τ=30d]
    C --> D[(Feast Offline Store<br/>billing_panel + PSI Parquet)]
    D -->|Point-in-Time Join| E[Inferencia Causal & Bayesiana<br/>PyMC / L-BFGS-B + DML-IV GroupKFold + Placebo]
    D -->|Materialize| F[(Feast Online Store<br/>SQLite / Redis)]
    E --> K[Kernel Unificado LTV<br/>retention_kernel.py]
    K --> G[Optimizador SLSQP<br/>LTV por 12 Segmentos]
    K --> J[Decision Artifact<br/>P05/P95 + Guardrails HITL]
    E --> H[Artefacto Serializado<br/>bayesian_pricing_artifacts.joblib]
    H --> I[FastAPI Serving & Drift<br/>/recommend-price · /decision/prescribe · /monitoring/drift]
    J --> I
    F -->|Online / Fallback| I
    I --> L[Cockpit Ejecutivo<br/>Streamlit 3 Tabs + HTML5 5 Tabs]
```

### Escalabilidad Local $\rightarrow$ Producción
La capa de características usa **Feast** para eliminar el desfase entre entrenamiento y producción (*training-serving skew*) y garantizar uniones temporales exactas (*point-in-time joins*) sin fuga de datos:

| Componente | Entorno Local (Este Repo) | Producción en la Nube | Propósito |
| :--- | :--- | :--- | :--- |
| **NLP Privado & Benchmark** | Odysseus / Ollama (`qwen2.5:7b`) + ChromaDB + Scikit-learn TF-IDF | vLLM / Cluster GPU privado | Extracción ABSA estructurada sin fuga PII y contraste continuo frente a baselines TF-IDF (`GroupKFold`). |
| **Inferencia Causal & Kernel** | Bayesiano Jerárquico + DML-IV (`GroupKFold` + Test Placebo) + `retention_kernel.py` | Ray / Vertex AI Pipelines | Estimación de elasticidad sin sesgo de endogeneidad ni *panel leakage*, con núcleo único DRY. |
| **Almacén Offline / Online** | Parquet + SQLite / Redis (`docker-compose.yml`) | BigQuery / Snowflake + Redis Memorystore | *Point-in-time joins* históricos y lectura de $PSI$ en milisegundos. |
| **Prescripción & Serving** | FastAPI (`:8000`) + `TelcoIntelligentDecisionArtifact` + `/monitoring/drift` | Cloud Run / Kubernetes | Tarifas con bandas `[P05, P95]`, guardrails HITL (`ACT_VIP_SAVE_15`) y monitoreo PSI de *Data Drift*. |
| **Visualización & BI** | Streamlit (`:8501`) + HTML5 Plotly (`GET /dashboard`) | Cloud Run / Internal BI | Simulador contrafactual en vivo, curvas CATE, Tornado y Benchmark NLP. |

---

## 3. Resultados Empíricos Verificados (12 Micro-Segmentos `Plan x Banda PSI`)

* **Validación Causal DML-IV (`GroupKFold` + `retained` real, [`reports/cate_iv_curve.csv`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/reports/cate_iv_curve.csv)):** Estadístico $F$ de primera etapa = **`11,484.99`** ($> 10$), `Test Placebo F = 0.47` (aprobado) y `ATE Causal = -0.0152`.
* **Impacto en LTV a 12 Meses ([`reports/ltv_optimization_summary.csv`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/reports/ltv_optimization_summary.csv)):**

| Segmento (`Plan | Banda PSI`) | Clientes ($N$) | Tarifa Actual (€) | Tarifa Óptima (€) | Uplift LTV (%) |
| :--- | :---: | :---: | :---: | :---: |
| `Convergent_Pro \| Inelastico` | `124` | `91.00 €` | **`104.64 €`** | **`+20.82%`** |
| `Convergent_Pro \| Moderado` | `51` | `89.79 €` | **`103.26 €`** | **`+20.90%`** |
| `Fiber_300 \| Inelastico` | `288` | `49.32 €` | **`56.72 €`** | **`+21.23%`** |
| `Fiber_500 \| Inelastico` | `169` | `65.44 €` | **`75.25 €`** | **`+20.07%`** |
| `Mobile_Basic \| Inelastico` | `255` | `29.93 €` | **`34.42 €`** | **`+21.20%`** |

---

## 4. Notebooks de Análisis Profundo (Ejecutados)

1. [`notebooks/01_eda_and_panel_design.ipynb`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/notebooks/01_eda_and_panel_design.ipynb): Estadística robusta no paramétrica (**Mediana e IQR**), asimetría de consumo y verificación gráfica de relevancia del instrumento exógeno `cost_shock_iv`.
2. [`notebooks/02_nlp_price_sensitivity_validation.ipynb`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/notebooks/02_nlp_price_sensitivity_validation.ipynb): Acuerdo con *Golden Set* (**Kappa de Cohen $\kappa$** y **Spearman $\rho$**) y contraste **Chi-Cuadrado ($\chi^2$)** de *churn* por banda de $PSI$.
3. [`notebooks/03_counterfactual_revenue_simulation.ipynb`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/notebooks/03_counterfactual_revenue_simulation.ipynb): Curva causal heterogénea **`CATE vs. PSI`** con bandas al 95 % y comparativa de **LTV Baseline vs. Optimizado** por plan.
4. [`notebooks/04_sensitivity_and_stress_analysis.ipynb`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/notebooks/04_sensitivity_and_stress_analysis.ipynb): Análisis de sensibilidad multidimensional, Frontera de Pareto, Diagrama Tornado y calibración de vida media $\tau$.

---

## 🔬 5. Análisis de Sensibilidad e Ilustraciones ([Reporte Completo y Mejoras](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/SENSITIVITY_ANALYSIS_AND_IMPROVEMENTS.md))

| Sensibilidad Precio vs. LTV & Churn por Banda PSI | Frontera de Pareto & Diagrama Tornado de Parámetros |
| :---: | :---: |
| <img src="reports/figures/01_sensitivity_price_ltv_psi_bands.png" width="100%"/> | <img src="reports/figures/03_sensitivity_pareto_churn_cap_tornado.png" width="100%"/> |
| **Prueba de Estrés: Guerra de Precios Competitiva** | **Calibración Óptima de Memoria $\tau = 30$ días ($\rho_S = 0.3825$)** |
| <img src="reports/figures/02_sensitivity_competitor_price_war.png" width="100%"/> | <img src="reports/figures/04_sensitivity_psi_halflife_decay.png" width="100%"/> |
| **Análisis Textual ABSA & N-Gramas TF-IDF (`3,120` Tickets)** | **Resumen del Corpus Textual (`odysseus_nlp/textual_corpus_analysis.py`)** |
| <img src="reports/figures/05_textual_corpus_absa_analysis.png" width="100%"/> | • `3,120` tickets (`1,111` clientes; mediana `12.0` palabras, IQR `5.0`)<br/>• `plan_downgrade` (`PSI_med=0.513`, `n=409`) y `billing_shock` (`PSI_med=0.409`, `n=447`)<br/>• `27.44%` menciones de precio • `5.96%` amenaza de migración |
| **Benchmark NLP (Sklearn vs ABSA) & Artefacto Prescriptivo** | **Artefactos Interactivos & Capturas HTML5** |
| <img src="reports/figures/06_nlp_benchmark_and_decision_artifact.png" width="100%"/> | • **Cockpit Ejecutivo HTML5 (5 Tabs):** [`reports/telco_causal_pricing_dashboard.html`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/reports/telco_causal_pricing_dashboard.html)<br/>• **Arquitectura End-to-End HTML5:** [`reports/architecture_end_to_end.html`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/reports/architecture_end_to_end.html)<br/>• **Benchmark NLP (`GroupKFold`):** `Macro-F1 = 1.00` • `Churn Texto AUC = 0.513` • `Ridge ρ = 0.516` vs `ABSA ρ = 0.377`<br/>• **Decision Artifact (`N=1,200`):** `+30,872.36 EUR` (`+6.71%` Neto, `[P05, P95]`, banderas HITL) |

---

## 6. Inicio Rápido, Dashboard Interactivo y Contenedores (Docker + Redis + Pytest)

```powershell
# 1. Ejecutar el pipeline unificado (DGP -> Odysseus NLP PSI -> Causal -> Optimizador LTV)
python -m src.train_pipeline --draws 1000 --tune 800 --max-churn 0.045

# 2. Exportar el Dashboard Ejecutivo HTML5 (reports/telco_causal_pricing_dashboard.html)
python src/serving/dashboard.py --export-html

# 3. Lanzar el Cockpit Interactivo en Streamlit (:8501)
streamlit run src/serving/dashboard.py

# 4. Ejecutar suite completa de pruebas automatizadas (12 tests: artefactos, invariantes, drift PSI, GroupKFold y E2E)
python -m pytest tests/ -v

# 5. Levantar Redis + API FastAPI en contenedores (incluye GET /dashboard y GET /monitoring/drift)
docker compose up --build -d
```

---

## 7. Trabajo Relacionado, Benchmarking y Diferenciadores

A diferencia de los proyectos públicos que fragmentan el análisis en **notebooks aislados** o en **clasificación descriptiva de sentimiento**, esta arquitectura integra de extremo a extremo la extracción textual privada (`Odysseus NLP`), la inferencia causal con variables instrumentales (`GroupKFold` + `DML-IV`), el modelado jerárquico Bayesiano y un motor prescriptivo en producción:

| Referente Público / Paper | Enfoque del Referente | Qué Aporta / Cómo lo Integra y Supera Este Proyecto |
| :--- | :--- | :--- |
| **[Guardrailed Elasticity Pricing (arXiv, dic. 2025)](https://arxiv.org/html/2512.20932v1)** | Elasticidad bayesiana jerárquica + optimización con guardrails de *churn* y señal temprana en soporte. | Implementado productivamente vía `PSI_NLP` + `TelcoIntelligentDecisionArtifact` con banderas `guardrail_violated` / `escalation_required` e intervalos de riesgo al 90 % (`[P05, P95]`). |
| **[EconML — Customer Segmentation & Pricing](https://github.com/py-why/EconML/blob/main/notebooks/CustomerScenarios/Case%20Study%20-%20Customer%20Segmentation%20at%20An%20Online%20Media%20Company.ipynb)** | `LinearDML` / `CausalForestDML` para segmentación heterogénea y política óptima de descuentos. | Extendido con **Validación IV (`wholesale_spectrum_cost_idx`)**, Test Placebo de Permutación y benchmark cuantitativo contra una **política uniforme (`+6%` flat)**. |
| **[PyMC Labs — Dynamic Pricing Across Regions](https://pathmc.pymc-labs.com/docs/examples/applied-models/dynamic_pricing.html)** | DAG causal de precios y diagnóstico visual de la *"trampa del coeficiente de precio positivo"* en OLS. | Resuelto mediante ortogonalización DML-IV (`ate_naive_without_iv` vs. `ate_dml_iv_causal`) y priors direccionales económicos en [`bayesian_elasticity.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/src/causal/bayesian_elasticity.py). |
| **[burningcost/bayesian-pricing](https://github.com/burningcost/bayesian-pricing)** & **[Dr. Juan Camilo Orduz](https://juanitorduz.github.io/)** | *Partial Pooling* en PyMC para retención en segmentos con pocos datos (*thin data*) y visualización posterior. | Combinado con Feature Store (**Feast + Redis**), FastAPI (`/decision/prescribe`, `/monitoring/drift`) y Dashboard interactivo Streamlit / HTML5. |

---

## 👨‍💻 Lead Architect & Contacto

* **Autor:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) — *Senior Data Scientist & MLOps Engineer*
* **LinkedIn:** https://www.linkedin.com/in/guillen-concepcion-25266b127
* **GitHub:** https://github.com/GuillenConcepcion
* **Email:** `guillenconcepcion@gmail.com`
