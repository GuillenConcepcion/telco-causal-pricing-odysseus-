# 🔬 Auditoría Técnica, Mejoras Sugeridas y Análisis de Sensibilidad Multidimensional

<div align="center">
  <img src="images/guillen_logo.png" alt="Guillen Concepcion Logo" width="110" onerror="this.style.display='none'"/>
  <h3>Telco Causal Pricing & LTV Optimization Engine — Odysseus AI Platform</h3>
  <p><strong>Lead Architect:</strong> <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">Guillén Concepción</a> <em>(Senior Data Scientist & MLOps Engineer)</em></p>
</div>

---

## 🔍 1. Revisión Arquitectónica del Proyecto & Mejoras Sugeridas (Nivel Senior)

Tras auditar el código fuente de [`experiments/telco-causal-pricing-odysseus`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/README.md) bajo los criterios SEI de **Atributos de Calidad** y **Deuda Arquitectónica**, se identifican **4 mejoras clave** para llevar el sistema al siguiente nivel productivo:

| # | Área / Prioridad | Diagnóstico Actual | Mejora Propuesta | Impacto Esperado |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Desacoplamiento de Serving (`src/serving/app.py`)**<br>🔴 *Alta (Latencia & Arranque)* | `PricingContext.ensure_ready()` actualmente ejecuta `BayesianHierarchicalElasticityModel().fit()` y `DoubleMLCausalValidator()` en memoria si no carga `models/bayesian_pricing_artifacts.joblib`. | Cargar directamente el artefacto pre-entrenado `models/bayesian_pricing_artifacts.joblib` y consultar `feature_repo` Online Store en $O(1)$, reduciendo el *cold start* de la API de segundos a **$< 200\text{ ms}$**. | Cumplimiento estricto de SLA Cloud Run / K8s. |
| **2** | **Calibración de Signo Competitivo en Simulaciones Extremas**<br>🟠 *Media (Econometría)* | En el DGP actual, `delta_comp` interactúa con `cost_shock_iv`, lo que atenúa el efecto cruzado cuando el competidor baja agresivamente su tarifa. | Incorporar restricciones de signo bayesiano (*HalfNormal* positivo sobre el riesgo de fuga cuando $P_{it} > P_t^{\text{comp}}$) para reflejar guerras de precios asimétricas. | Mayor fidelidad ante ataques promocionales de competidores. |
| **3** | **Monitoreo de Data Drift (PSI) en Tiempo Real**<br>🟠 *Media (MLOps)* | Actualmente se audita `PSI_NLP` de clientes, pero no el **Population Stability Index** de las variables de entrada (`price`, `usage_gb`, `comp_price`) en FastAPI. | Exponer un endpoint `GET /monitoring/drift` que compare la distribución en vivo frente al panel de entrenamiento y dispare reentrenamiento cuando $\text{PSI} \ge 0.25$. | Prevención proactiva de degradación en producción. |
| **4** | **Pruebas de Falsificación (Placebo IV Test)**<br>🟡 *Media (Inferencia Causal)* | `dml_validation.py` valida el estadístico $F$ de primera etapa ($11,871.91 > 10$), pero no automatiza un test placebo permutando $Z$. | Añadir permutación aleatoria de `cost_shock_iv` verificando que el efecto causal desaparezca ($p > 0.05$). | Blindaje metodológico total frente a críticos técnicos. |

---

## 📊 2. Análisis de Sensibilidad sobre Variables e Informaciones Críticas

Ejecutado mediante [`src/analysis/sensitivity_analysis.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/src/analysis/sensitivity_analysis.py) ([`reports/sensitivity_analysis_report.json`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/reports/sensitivity_analysis_report.json)).

### 2.1. Sensibilidad de LTV y Churn ante Variación de Precio ($\Delta P \in [-20\%, +20\%]$) por Banda de $PSI$

![Sensibilidad de LTV y Churn por Banda PSI](reports/figures/01_sensitivity_price_ltv_psi_bands.png)

* **Hallazgo Clave:** A medida que el cliente pasa de banda **Inelástica ($PSI=0.10$)** a **Crítica ($PSI=0.85$)**, la curva de *churn* se empina drásticamente ante aumentos de tarifa, mientras que el LTV óptimo exige tarifas diferenciadas para no cruzar el techo comercial de *churn* (`4.5%`).

---

### 2.2. Prueba de Estrés: Guerra de Precios Competitiva ($\Delta P_{\text{comp}} \in [-20\%, +15\%]$)

![Guerra de Precios Competitiva](reports/figures/02_sensitivity_competitor_price_war.png)

* **Hallazgo Clave:** El optimizador `SLSQP` absorbe choques promocionales de competidores ajustando el equilibrio precio-retención, cuantificando con precisión la erosión del LTV esperado a 12 meses bajo guerras de precios agresivas.

---

### 2.3. Frontera Eficiente de Pareto (LTV vs. Techo de Churn) y Diagrama Tornado

![Frontera de Pareto y Diagrama Tornado](reports/figures/03_sensitivity_pareto_churn_cap_tornado.png)

| Parámetro Crítico Perturbado | Impacto Negativo en LTV 12m | Impacto Positivo en LTV 12m | Amplitud Total de Sensibilidad |
| :--- | :---: | :---: | :---: |
| **1. Costo Marginal (`MC` $\pm 20\%$)** | `-29.78 €` | `+29.77 €` | **`59.55 €`** (Máxima sensibilidad de margen) |
| **2. Antigüedad Cliente (`Tenure` $\pm 50\%$)** | `-32.76 €` | `+24.92 €` | **`57.68 €`** (Retención base estructural) |
| **3. Sensibilidad NLP (`PSI` $0.15$ vs. $0.85$)** | `-22.53 €` | `+14.24 €` | **`36.77 €`** (Justifica la capa Odysseus ABSA) |
| **4. Precio Competencia ($\pm 15\%$)** | `-12.49 €` | `+12.84 €` | **`25.33 €`** (Elasticidad cruzada de mercado) |

---

### 2.4. Calibración de la Memoria del Cliente ($\tau \in \{7, 15, 30, 60, 90\}$ días) en $PSI_{it}$

![Sensibilidad de Vida Media Tau](reports/figures/04_sensitivity_psi_halflife_decay.png)

| Vida Media $\tau$ (Días) | Mediana $PSI_{it}$ | IQR $PSI_{it}$ | Correlación Spearman vs. Latente ($\rho_S$) |
| :---: | :---: | :---: | :---: |
| `7 días` | `0.1362` | `0.0549` | `0.3640` (Memoria demasiado corta, olvida quejas previas) |
| `15 días` | `0.1442` | `0.0979` | `0.3744` |
| **`30 días` (Canónico)** | **`0.1755`** | **`0.1337`** | **`0.3825` (Óptimo empírico global)** |
| `60 días` | `0.2123` | `0.1570` | `0.3712` |
| `90 días` | `0.2262` | `0.1847` | `0.3596` (Satura y pierde sensibilidad reciente) |

* **Conclusión Empírica:** El pico de correlación de Spearman ($\rho_S = 0.3825$) confirma que **$\tau = 30\text{ días}$** es el horizonte óptimo de memoria exponencial para el ciclo mensual de facturación Telco.
