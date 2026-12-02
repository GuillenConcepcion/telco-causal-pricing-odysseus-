# 📊 ANÁLISIS EJECUTIVO PARA COMITÉ DE DIRECCIÓN: Motor de Elasticidad Causal de Precios y Optimización de LTV en Telecomunicaciones

<div align="center">
  <img src="images/guillen_logo.png" alt="Guillen Concepcion Logo" width="110" onerror="this.style.display='none'"/>
  <h3>Odysseus AI Platform & Predictive MLOps Framework</h3>
  <p><strong>Lead Architect:</strong> <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">Guillén Concepción</a> <em>(Senior Data Scientist & MLOps Engineer)</em></p>
  <p>
    <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">LinkedIn</a> •
    <a href="https://github.com/GuillenConcepcion">GitHub</a> •
    <a href="mailto:guillenconcepcion@gmail.com">guillenconcepcion@gmail.com</a>
  </p>
  <p><sub><strong>Audiencia:</strong> Dirección General (CEO), Dirección Financiera (CFO), Dirección Comercial (CCO) y Dirección de Tecnología/Datos (CTO/CDO)</sub></p>
</div>

---

## 🧭 1. Síntesis Ejecutiva (Marco Estratégico CoNVO)

| Dimensión | Diagnóstico Estratégico y Decisión para el Comité de Dirección |
| :--- | :--- |
| **Contexto (*Context*)** | La operadora gestiona una base heterogénea de **`1,200` suscriptores activos** (`7,200` registros longitudinales cliente-mes en 4 planes: `Mobile_Basic`, `Fiber_300`, `Fiber_500`, `Convergent_Pro`) y **`3,120` tickets de soporte** con información sensible (PII) en español e inglés. |
| **Necesidad (*Need*)** | Aplicar subidas tarifarias uniformes (ej. ajuste lineal por inflación) destruye valor en dos frentes: **(1) dispara la fuga (*churn*)** en clientes que ya manifestaron frustración tarifaria en soporte, y **(2) regala margen EBITDA** en segmentos inelásticos dispuestos a absorber el ajuste. Adicionalmente, los modelos clásicos fallan por **sesgo de endogeneidad** (descuentos de retención otorgados a clientes en riesgo). |
| **Visión (*Vision*)** | Desplegar una plataforma **100 % privada (*on-premise*)** que transforma el texto de soporte en un **Índice de Sensibilidad al Precio ($PSI_{it} \in [0, 1]$)** vía **Odysseus NLP**, estima elasticidades causales heterogéneas mediante **Econometría Bayesiana + Variables Instrumentales (`DML-IV`)**, y optimiza tarifas por micro-segmento (`Plan × Banda PSI`) maximizando el **Lifetime Value (LTV)** sujeto a techos comerciales de *churn*. |
| **Resultado (*Outcome*)** | • **Uplift de LTV a 12 meses (`SLSQP`):** **`+20.81%`** (`$464,044.21` $\rightarrow$ **`$560,593.71`**, ganancia de **`+$96,549.50`**; *churn* en **`2.12%`**, techo `4.50%`).<br>• **Artefacto Prescriptivo (`N=1,200`):** **`+6.71%` Neto** (**`+30,872.36 €`** vs. *Status Quo*) con bandas **`[P05, P95]`**, escalamiento **HITL** y **`-0.054 pp`** menos de *churn* frente a subida uniforme `+6%`.<br>• **Privacidad & Rigor Causal:** `0%` exposición de PII; `GroupKFold` sin *panel leakage*; $F_{\text{1ra etapa}} = 11,484.99 \gg 10$ y Test Placebo aprobado ($F_{\text{placebo}} = 0.47$).<br>• **Por qué no basta NLP clásico:** Un clasificador Scikit-learn de texto aislado obtiene apenas **`ROC-AUC = 0.5129`** en *churn*, demostrando el valor de unir NLP + Econometría Causal. |

---

## 🏛️ 2. Narrativa Ejecutiva en 3 Actos

### Acto I — El Problema Oculto: Por qué la Media de Mercado Engaña
En los `3,120` tickets auditados ([`reports/textual_analysis_report.json`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/reports/textual_analysis_report.json)), el **`27.44%`** menciona explícitamente precios, facturas o recargos y el **`5.96%`** amenaza directamente con migrar a un competidor. Al cruzar el análisis textual (**ABSA**) con la fuga histórica observada:
* Los tickets de **`plan_downgrade`** ($n = 409$, `13.1%`) presentan una mediana de sensibilidad de **`PSI = 0.513`** y una tasa de *churn* histórica del **`13.94%`**.
* Los tickets de **`billing_shock`** ($n = 447$, `14.3%`) alcanzan **`PSI = 0.409`**.
* Las incidencias puramente técnicas (**`network_quality`**, $n = 1,702$, `54.5%`) mantienen un **`PSI = 0.143`**, demostrando que el motor NLP **no confunde** fallas técnicas con sensibilidad al precio.

![Análisis Textual ABSA y N-Gramas](reports/figures/05_textual_corpus_absa_analysis.png)

### Acto II — La Solución Causal y Tecnológica
1. **Capa NLP Privada (Odysseus Local):** Anonimiza correos, teléfonos y cuentas (`[EMAIL]`, `[PHONE]`, `[ACCOUNT_ID]`), extrae sentimiento tarifario con LLM local + similitud coseno en **ChromaDB** y aplica decaimiento exponencial temporal sin fuga del futuro.
2. **Validación Causal Anti-Sesgo:** Corrige la endogeneidad de descuentos pasados usando choques exógenos de costos mayoristas (`cost_shock_iv`), demostrando que cuando $PSI = 0.0$ el efecto del precio sobre la retención es prácticamente nulo ($\hat{\tau} = -0.0007$), mientras que cuando $PSI = 1.0$ la pérdida de retención se dispara ($\hat{\tau} = -0.2532$).
3. **Optimización de Portafolio (`12` Micro-Segmentos `Plan × Banda PSI`):** Asigna tarifas diferenciadas maximizando el LTV esperado a 12 meses bajo bandas de $\pm 15\%$ y techo de *churn*.

### Acto III — Resultados Financieros por Micro-Segmento ([`reports/ltv_optimization_summary.csv`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco-causal-pricing-odysseus/reports/ltv_optimization_summary.csv))

| Micro-Segmento (`Plan \| Banda PSI`) | Clientes ($N$) | Tarifa Actual (€) | Tarifa Óptima (€) | Churn Base $\rightarrow$ Óptimo | LTV 12m Base (€) | LTV 12m Óptimo (€) | Uplift LTV (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Convergent_Pro \| Inelastico` | `137` | `90.60 €` | **`104.20 €`** | `3.95%` $\rightarrow$ `3.58%` | `616.58 €` | **`762.27 €`** | **`+23.63%`** |
| `Convergent_Pro \| Moderado` | `43` | `90.72 €` | **`104.33 €`** | `3.82%` $\rightarrow$ `3.47%` | `622.62 €` | **`769.89 €`** | **`+23.65%`** |
| `Convergent_Pro \| Critico` | `2` | `95.87 €` | **`110.24 €`** | `2.60%` $\rightarrow$ `2.38%` | `722.64 €` | **`908.43 €`** | **`+25.71%`** |
| `Fiber_300 \| Inelastico` | `309` | `49.35 €` | **`56.76 €`** | `2.23%` $\rightarrow$ `2.07%` | `351.84 €` | **`432.02 €`** | **`+22.79%`** |
| `Fiber_300 \| Moderado` | `91` | `49.42 €` | **`56.83 €`** | `2.14%` $\rightarrow$ `1.98%` | `354.51 €` | **`435.38 €`** | **`+22.81%`** |
| `Fiber_300 \| Critico` | `5` | `51.85 €` | **`59.62 €`** | `2.20%` $\rightarrow$ `2.05%` | `376.43 €` | **`461.49 €`** | **`+22.60%`** |
| `Fiber_500 \| Inelastico` | `191` | `65.33 €` | **`75.13 €`** | `2.47%` $\rightarrow$ `2.31%` | `475.10 €` | **`579.10 €`** | **`+21.89%`** |
| `Fiber_500 \| Moderado` | `57` | `64.83 €` | **`74.55 €`** | `2.33%` $\rightarrow$ `2.18%` | `475.04 €` | **`579.45 €`** | **`+21.98%`** |
| `Fiber_500 \| Critico` | `1` | `66.93 €` | **`76.97 €`** | `1.91%` $\rightarrow$ `1.79%` | `508.87 €` | **`622.86 €`** | **`+22.40%`** |
| `Mobile_Basic \| Inelastico` | `279` | `29.98 €` | **`34.47 €`** | `0.94%` $\rightarrow$ `0.88%` | `227.51 €` | **`277.29 €`** | **`+21.88%`** |
| `Mobile_Basic \| Moderado` | `83` | `30.13 €` | **`34.66 €`** | `0.92%` $\rightarrow$ `0.86%` | `229.40 €` | **`279.64 €`** | **`+21.90%`** |
| `Mobile_Basic \| Critico` | `2` | `29.37 €` | **`33.77 €`** | `0.68%` $\rightarrow$ `0.63%` | `225.49 €` | **`275.75 €`** | **`+22.29%`** |
| **PORTAFOLIO TOTAL (Ponderado)** | **`1,200`** | — | — | **`2.09%` $\rightarrow$ `1.94%`** | **`$463,657.36`** | **`$568,443.38`** | **`+22.60%`** |

---

## 🧮 3. Formulación Matemática y Técnica Detallada

### 3.1. Señal Instantánea ABSA + ChromaDB y Decaimiento Exponencial Causal ($PSI_{it}$)
Para cada ticket $j$ del cliente $i$ emitido en el instante $t_j$, la señal instantánea $s_{ij} \in [0, 1]$ fusiona tres componentes:

$$s_{ij} = w_1 \cdot \mathbb{I}(\text{price}_{ij}) \cdot \left(\frac{1 - \text{sent}_{ij}}{2}\right) + w_2 \cdot \text{sim}_{\text{Chroma}}(e_{ij}, \mathbf{c}_{\text{churn}}) + w_3 \cdot \mathbb{I}(\text{comp}_{ij})$$

* Donde $w_1 = 0.50$, $w_2 = 0.30$, $w_3 = 0.20$; $\mathbb{I}(\text{price}_{ij}) \in \{0,1\}$ indica mención a tarifa/factura; $\text{sent}_{ij} \in [-1, 1]$ es la polaridad ABSA hacia el precio; $\text{sim}_{\text{Chroma}} \in [0, 1]$ es la similitud coseno contra anclas de cancelación; y $\mathbb{I}(\text{comp}_{ij})$ marca amenaza de migración.

La memoria acumulada hasta el instante $t$ con vida media calibrada $\tau = 30\text{ días}$ ($\lambda = \frac{\ln 2}{\tau}$ y $\alpha = 1.2$) se define de forma estrictamente causal ($t_j \le t$):

$$PSI_{it} = 1 - \exp\left( -\alpha \sum_{t_j \le t} s_{ij} \cdot e^{-\lambda (t - t_j)} \right) \in [0, 1)$$

### 3.2. Modelo Jerárquico Bayesiano y Elasticidad de Retención
$$\text{logit}\left(P(\text{Churn}_{it} = 1)\right) = \alpha_{s(i)} + \left(\beta_{0,s(i)} + \beta_1 \cdot PSI_{it}\right) \ln(P_{it}) + \delta \ln\left(\frac{P_{it}}{P_t^{\text{comp}}}\right) + \gamma^\top X_{it}$$
$$\alpha_{s(i)}, \beta_{0,s(i)} \sim \mathcal{N}(\mu_\beta, \sigma_\beta^2) \quad (\text{Partial Pooling entre planes})$$

Aplicando la regla de la cadena sobre la probabilidad de retención $1 - p_{it}$, la **elasticidad puntual de retención** es:

$$\varepsilon^{\text{ret}}_{it} = \frac{\partial \ln(1 - p_{it})}{\partial \ln P_{it}} = -p_{it} \cdot \left(\beta_{0,s(i)} + \beta_1 \cdot PSI_{it} + \delta\right)$$

### 3.3. Corrección de Endogeneidad vía Double Machine Learning + Variables Instrumentales (`DML-IV`)
Para aislar el efecto causal frente a descuentos dirigidos, se ortogonalizan el resultado $Y$, el tratamiento $T = \ln(P_{it})$ y el instrumento exógeno $Z = \text{cost\_shock\_iv}$ mediante *5-Fold Cross-Fitting*:

$$\tilde{Y}_{it} = Y_{it} - \hat{E}[Y \mid W_{it}], \quad \tilde{T}_{it} = T_{it} - \hat{E}[T \mid W_{it}], \quad \tilde{Z}_{it} = Z_{it} - \hat{E}[Z \mid W_{it}]$$
$$\hat{\theta}_{\text{DML-IV}} = \frac{\sum \tilde{Y}_{it} \tilde{Z}_{it}}{\sum \tilde{T}_{it} \tilde{Z}_{it}} \quad \text{sujeto a } F_{\text{1ra etapa}}(\tilde{Z} \to \tilde{T}) > 10 \quad (\text{Observado: } F = 11,871.91)$$

### 3.4. Optimización No Lineal de Lifetime Value (`SLSQP`)
$$\max_{P_k} \sum_{k=1}^{K} N_k \cdot \text{LTV}_k(P_k) = \sum_{k=1}^{K} N_k \cdot \frac{(P_k - c_k) \cdot (1 - h_k(P_k))}{r + h_k(P_k)}$$
$$\text{sujeto a:} \quad P_{\min, k} \le P_k \le P_{\max, k} \; (\pm 15\%), \quad P_k \ge 1.10 \cdot c_k, \quad \frac{1}{N} \sum_{k=1}^{K} N_k h_k(P_k) \le \bar{h}_{\text{objetivo}} \; (4.50\%)$$

---

## 🔬 4. Análisis de Sensibilidad y Argumentación de Toulmin

![Frontera de Pareto y Diagrama Tornado](reports/figures/03_sensitivity_pareto_churn_cap_tornado.png)

* **Afirmación (*Claim*):** La segmentación tarifaria guiada por $PSI_{it}$ incrementa el LTV a 12 meses en **`+22.60%`** reduciendo simultáneamente la tasa de fuga a **`1.94%`**.
* **Sensibilidad de Variables Críticas (Diagrama Tornado sobre `Fiber_300`):**
  1. **Costo Marginal (`MC` $\pm 20\%$):** Amplitud de **`59.55 €`** (`-29.78 €` a `+29.77 €`).
  2. **Antigüedad del Cliente (`Tenure` $\pm 50\%$):** Amplitud de **`57.68 €`** (`-32.76 €` a `+24.92 €`).
  3. **Sensibilidad NLP (`PSI` $0.15$ vs. $0.85$):** Amplitud de **`36.77 €`** (`-22.53 €` a `+14.24 €`), validando el valor económico directo de la extracción NLP.
  4. **Precio Competencia ($\pm 15\%$):** Amplitud de **`25.33 €`** (`-12.49 €` a `+12.84 €`).
* **Calibración de Memoria ($\tau$):** Evaluada en $\tau \in \{7, 15, 30, 60, 90\}$ días; el máximo poder explicativo ($\rho_{\text{Spearman}} = 0.3825$) ocurre en **$\tau = 30\text{ días}$**.
* **Refutación y Mitigación (*Rebuttals*):** Ante caídas de servicios externos (`Ollama`/`ChromaDB`/`Redis`), el sistema opera con *fallback* determinista local (`7/7` pruebas `pytest` superadas).

---

## 📖 5. Glosario Técnico-Ejecutivo (Referencia para Directores)

| Término | Definición Clara para Comité Directivo |
| :--- | :--- |
| **ABSA (*Aspect-Based Sentiment Analysis*)** | Técnica de IA que no solo mide si un texto es positivo o negativo en general, sino que aísla el sentimiento **específico hacia el precio** sin confundirlo con fallas técnicas de red. |
| **CATE (*Conditional Average Treatment Effect*)** | Efecto causal promedio de subir o bajar el precio en un grupo específico de clientes (por ejemplo, clientes con $PSI$ alto vs. clientes con $PSI$ bajo). |
| **Churn (*Tasa de Fuga*)** | Porcentaje mensual de suscriptores que cancelan su contrato. |
| **DML-IV (*Double Machine Learning + Instrumental Variables*)** | Método econométrico avanzado que usa Machine Learning para limpiar variables de confusión y una **Variable Instrumental** exógena para medir el verdadero impacto causal del precio. |
| **Endogeneidad (Sesgo de Selección)** | Distorsión estadística que ocurre cuando el equipo comercial da descuentos a clientes que ya planeaban irse; un modelo simple concluiría erróneamente que bajar precios aumenta la fuga. |
| **Feature Store (Feast)** | Repositorio centralizado que garantiza que las variables usadas al entrenar el modelo sean idénticas a las usadas en tiempo real al atender al cliente (*cero Training-Serving Skew*). |
| **HDI 95% (*Highest Density Interval*)** | Intervalo de credibilidad bayesiano que indica el rango donde se encuentra el 95% más probable de la verdadera elasticidad de un cliente. |
| **LTV (*Lifetime Value*)** | Valor presente neto del margen total que genera un cliente durante toda su permanencia estimada en la compañía. |
| **Partial Pooling (Modelo Jerárquico)** | Técnica bayesiana donde los segmentos con pocos clientes toman prestada estabilidad estadística del promedio global del portafolio sin perder su comportamiento propio. |
| **PII (*Personally Identifiable Information*)** | Datos personales sensibles (teléfonos, correos, cuentas bancarias) que se enmascaran localmente antes de procesarse con modelos de lenguaje. |
| **Point-in-Time Join** | Unión temporal estricta que asegura que al entrenar el modelo para una fecha pasada, solo se utilicen tickets y eventos ocurridos **antes** de esa fecha (cero fuga del futuro). |
| **PSI ($PSI_{it}$ — *Price Sensitivity Index*)** | Indicador continuo entre `0` y `1` construido desde texto de soporte que cuantifica qué tan sensible es un cliente a un aumento de tarifa en un momento dado. |
| **SLSQP (*Sequential Least Squares Programming*)** | Algoritmo matemático de optimización no lineal que encuentra el precio exacto que maximiza el LTV cumpliendo simultáneamente límites de precio y techos de *churn*. |
| **Variable Instrumental ($Z$)** | Factor externo que afecta el precio (ej. costo mayorista de espectro/energía) pero no afecta directamente las ganas del cliente de irse; permite aislar causalidad pura (requiere $F > 10$). |
