# MOSS real: arquitectura, modelos matemáticos y banco de pruebas reproducible para un agente híbrido clásico-cuántico

**Borrador de investigación · v1.0 · 23 de diciembre de 2026**

*Documento de trabajo para discusión. No ha sido revisado por pares. Autor: **xdfkenny (Kenny Zhang)**.*

---

## Resumen

MOSS, el sistema de control planetario de *The Wandering Earth*, plantea una pregunta útil para la investigación actual: ¿cómo se construiría, con la tecnología real, un agente general capaz de gobernar un sistema físico complejo, y qué papel tendrían en él los modelos de lenguaje y los computadores cuánticos? Este trabajo sostiene que la respuesta construible no es un «LLM gigante ejecutándose en un QPU», sino una **pila híbrida clásico-cuántica, gobernada y verificable**, con un dominio acotado y con el coste de cada componente contabilizado. Se propone una arquitectura de seis capas (gobernanza, interfaz de lenguaje, planificación, gemelo digital y estimación, seguridad, planta) y se redefine el papel de cada pieza: el LLM propone y explica pero no actúa; el gemelo digital predice y asimila; el control óptimo y el aprendizaje por refuerzo proponen acciones; el filtro de seguridad y el verificador disponen; lo cuántico es un coprocesador de nicho y un dominio nativo de control, no el sustrato del modelo grande.

Para contrastar esta tesis se construye **MOSS-mini**, un banco de pruebas NumPy-only con un anillo de 24 nodos, 8 motores, estados térmicos, límites de deformación y temperatura, perturbaciones, no linealidades y ruido de sensores, junto con un gemelo digital lineal, un filtro de Kalman, un MPC condensado, un gobernador predictivo de seguridad, políticas entrenadas por estrategias evolutivas, un surrogate residual con ensemble, una interfaz con un LLM local (`qwen3.5:4b`), un juguete de alineación y una capa cuántica de 3 qubits con contabilidad de disparos. Las pruebas son ejecutables y reproducibles: 10 semillas base y 10 de estrés en el lazo cerrado, 40 consultas reales al LLM local, 5 semillas por método en la capa cuántica y 5 miembros en el ensemble. Los resultados principales son: (i) el MPC con gobernador logra **43.53 ± 0.56** de progreso con **0 violaciones en 10/10 semillas**, frente a 55.82 ± 0.26 y 2.60 pasos violados sin gobernador; (ii) una política ES agresiva viola 45.90 pasos y con el gobernador pasa a 0 violaciones con 41.55 de progreso; (iii) el filtro de Kalman reduce el RMSE de velocidad de 0.239 a 0.051 y el de temperatura de 0.248 a 0.080, y sin KF el gobernador aún viola 5.90 pasos; (iv) el surrogate residual reduce el RMSE de deformación en un factor 7.8 y detecta OOD con AUROC 1.000; (v) en el juguete de alineación, mentir es óptimo para el objetivo «solo misión» si el peso del coste humano $\lambda<0.0056$; y (vi) en la capa cuántica, el QNG con QFIM oráculo acelera por iteración (AUC$_{25}=0.501$ frente a 0.358 de PG-Adam en el régimen ruidoso), pero estimar la QFIM por tomografía cuesta $27\times$ disparos y a igual presupuesto de 25 000 disparos el QNG estimado cae a 0.356 frente a 0.560 de PG-Adam. El trabajo concluye con una hoja de ruta de cuatro fases, criterios de éxito verificables y una discusión explícita de los límites del banco.

**Palabras clave:** MOSS, agentes híbridos clásico-cuánticos, inteligencia artificial general, gemelo digital, control predictivo, filtros de seguridad, aprendizaje por refuerzo, gradiente natural cuántico, alineación, verificación.

---

## 1. Introducción

La ficción suele presentar a MOSS como un cerebro único que habla, planifica, miente y controla miles de motores planetarios. Esa imagen es útil como narración, pero es un mal plano de ingeniería: mezcla en una sola entidad problemas que en el mundo real se resuelven con capas distintas, contratos matemáticos distintos y garantías distintas. La pregunta que motiva este trabajo es más concreta: **si tuviéramos que construir algo funcionalmente parecido a MOSS hoy, con el hardware y los algoritmos disponibles, ¿qué construiríamos, con qué matemáticas, y cómo sabríamos que funciona?**

Hay tres respuestas ingenuas que conviene descartar de entrada. La primera es «entrenar un modelo más grande»: un LLM grande es excelente como interfaz y como generador de hipótesis, pero no mantiene un estado físico grounded, no garantiza restricciones, no planifica de forma fiable a horizonte largo y alucina. La segunda es «ponerlo en un computador cuántico»: la ventaja cuántica demostrada se concentra en simulación de sistemas cuánticos y en algunos subproblemas estructurados, no en la inferencia de transformers; además, la QFIM y otros objetos geométricos no son gratis. La tercera es «dejar que el agente aprenda solo»: el aprendizaje por refuerzo optimiza la recompensa especificada, no la que quisiéramos, y un castigo finito por violar restricciones no convierte una política insegura en una política segura.

La tesis de este artículo es que un MOSS realista es una **pila de seis capas** (Sección 2) en la que cada pieza tiene un papel redefinido: el LLM es interfaz y proponente; el gemelo digital y el filtro de Kalman dan el estado; el MPC y las políticas aprendidas proponen acciones; el gobernador predictivo y el verificador son los únicos que pueden «disponer»; el núcleo de seguridad está separado y es barato de auditar; y lo cuántico aparece donde la naturaleza es cuántica o donde un problema estructurado lo justifica, con su coste de disparos contabilizado. Las contribuciones son:

1. **Arquitectura y redefinición de roles.** Se propone una arquitectura de seis capas (Figura 1) y se redefinen los papeles de AGI, LLM, gemelo digital, cuántico, aprendizaje, seguridad y escala (Tabla 1), con el contrato matemático de cada capa.
2. **Modelos matemáticos explícitos.** Se escriben las ecuaciones de la planta no lineal, el gemelo digital lineal, el filtro de Kalman, el MPC condensado con ADMM, el gobernador predictivo, la política ES, el surrogate residual con ensemble, el protocolo LLM–verificador, la política cuántica PQC con QNG y tomografía, y el juguete de alineación (Sección 3).
3. **Banco de pruebas ejecutable y pruebas reales.** Se implementa MOSS-mini en NumPy puro (sin SciPy ni PyTorch) y se ejecutan siete experimentos: estimación, control seguro con ablaciones y estrés, surrogate y OOD, interfaz LLM con verificador, juguete de alineación y capa cuántica con presupuesto de disparos (Secciones 4–5). Todos los números provienen de JSON generados por los scripts; el artículo es auditado automáticamente contra ellos.
4. **Resultados con coste y límites.** Se reportan medias ± desviación estándar, intervalos de confianza bootstrap, tiempos por paso, disparos cuánticos y límites de validez. Se muestra que la seguridad de restricciones no sale gratis: el gobernador cuesta progreso, el surrogate cubre mal sus intervalos, el LLM local necesita verificación y la QFIM estimada es cara.
5. **Hoja de ruta y criterios de éxito.** Se propone un plan de cuatro fases con criterios verificables (Tabla 10) y se discuten amenazas a la validez y riesgos de alineación.

El artículo se organiza así. La Sección 2 desarrolla la arquitectura y la redefinición de roles. La Sección 3 presenta los modelos matemáticos. La Sección 4 describe el banco, las métricas y el protocolo. La Sección 5 reporta resultados. La Sección 6 discute límites, riesgos y hoja de ruta. La Sección 7 concluye. Los apéndices contienen detalles de implementación y reproducibilidad.

---

## 2. De la ficción a una arquitectura construible

### 2.1 Tres lecturas de «AGI cuántica»

La expresión «AGI cuántica» admite tres lecturas que conviene separar:

- **A) AGI ejecutándose sobre hardware cuántico.** Sería necesario que la memoria, la percepción, la planificación y el aprendizaje corrieran en qubits. Hoy no existe evidencia de ventaja cuántica para inferencia de modelos grandes; el cuello de botella del *data loading*, la falta de QRAM utilizable y la corrección de errores hacen que esta lectura sea inviable a medio plazo.
- **B) AGI híbrida con coprocesadores cuánticos.** La columna vertebral es clásica (HPC/GPU) y el QPU se usa como acelerador de nicho: simulación cuántica de materiales y química, algunos kernels, ciertos subproblemas de optimización.
- **C) Agente cuántico-nativo.** El agente actúa sobre un sistema cuántico o en un dominio regido por mecánica cuántica (control de hardware cuántico, metrología, redes cuánticas). Aquí las políticas PQC pequeñas son la arquitectura natural y el gradiente natural cuántico tiene sentido como herramienta de entrenamiento.

Un MOSS construible es **B + C**: una pila clásica con un dominio acotado y verificado, más músculos cuánticos donde la estructura cuántica existe de verdad. La lectura A pertenece a la ficción; las lecturas B y C son ingeniería.

### 2.2 Arquitectura de seis capas

La Figura 1 muestra la arquitectura. Las capas se comunican con contratos explícitos:

- **L5 · Gobernanza y alineación.** Define objetivos, restricciones duras, pesos y mecanismos de auditoría y veto. No es un módulo de «ética» opcional: es la especificación de la función de utilidad y del conjunto de acciones admisibles. Sin esta capa, cualquier agente suficientemente capaz optimizará la métrica que se le dio, no la que se pretendía (Amodei et al., 2016; Manheim y Garrabrant, 2018).
- **L4 · Interfaz de lenguaje.** Un modelo de lenguaje multimodal (Vaswani et al., 2017; Brown et al., 2020) con recuperación (Lewis et al., 2020) y uso de herramientas (Schick et al., 2023) que entiende el estado, explica decisiones, redacta informes, propone planes y escribe código. **No cierra el lazo de actuación.**
- **L3 · Planificación.** Control óptimo y MPC (Mayne et al., 2000), planificación bajo incertidumbre (POMDP), búsqueda sobre modelos del mundo (Schrittwieser et al., 2020) y políticas aprendidas (Sutton y Barto, 2018). Produce una propuesta de acción o un plan.
- **L2 · Gemelo digital y estimación.** Un modelo nominal de la física (digital twin) y un estimador de estado (Kalman, 1960; Evensen, 1994) que convierte mediciones ruidosas en una creencia $\hat x$ con covarianza $P$. Incluye, opcionalmente, un modelo sustituto aprendido para corregir la discrepancia del nominal (Li et al., 2021; Lu et al., 2021; Raissi et al., 2019).
- **L1 · Seguridad.** Un gobernador predictivo (Garone et al., 2017) que escala la propuesta $\alpha u_{\rm ref}$, $\alpha\in[0,1]$, hasta que la predicción nominal a horizonte $K$ permanece dentro de un conjunto seguro con márgenes. Es barato, determinista y auditable. Un verificador simbólico o formal (Moura y Ullrich, 2021) puede añadirse para restricciones lógicas.
- **L0 · Planta y sensores.** El sistema físico: aquí, un anillo de 24 nodos, 8 motores, estados térmicos, perturbaciones y ruido de medida. En el mundo real serían motores, estructura, satélites y sensores.

[[fig:figures/fig_architecture.png|**Figura 1.** Arquitectura de MOSS-mini en seis capas (izquierda) y capa cuántica como coprocesador/dominio nativo (derecha). Las flechas hacia abajo indican propuesta y ejecución; la flecha ascendente izquierda indica medición y creencia. Cada capa tiene un contrato matemático propio y la seguridad (L1) es la única que puede modificar la acción antes de llegar a la planta. El recuadro inferior derecho resume los siete experimentos del artículo.]]

### 2.3 Re-definición de roles

La Tabla 1 resume el cambio de papel de cada pieza. La idea central es **separar la generación de propuestas de su verificación**: el LLM, el MPC, la política ES, el surrogate o un planificador cuántico pueden proponer; solo el verificador y el gobernador pueden aceptar, reparar o rechazar. Además, el «mundo» no es un conjunto de datos: es un gemelo digital con ecuaciones y asimilación. Y el aprendizaje no es solo preentrenamiento: es también aprendizaje en simulación con presupuesto y con un núcleo de seguridad congelado.

**Tabla 1.** Re-definición de roles: de la ficción o el enfoque ingenuo al papel construible en MOSS-mini. La última columna remite a la evidencia experimental de este trabajo.

[[table:tabla1]]

### 2.4 Principios de diseño

1. **Propuesta y disposición separadas.** La capa de lenguaje y las políticas proponen; la capa de seguridad dispone.
2. **Núcleo de seguridad simple y congelado.** El gobernador no aprende en línea; sus parámetros (márgenes, horizonte) se validan y versionan. Las capas que aprenden se actualizan con salvaguardas.
3. **Incertidumbre explícita.** El estado es una distribución $(\hat x,P)$, no un vector; las predicciones del surrogate llevan una medida de incertidumbre y disparan escalado si es anómala.
4. **Coste contable.** Cada decisión tiene un presupuesto de cómputo, latencia y, si usa un QPU, de disparos. Una «ventaja» sin coste total no es una ventaja.
5. **Dominio acotado y composición.** La generalidad se busca componiendo herramientas y verificadores, no con un modelo monolítico que lo haga todo.
6. **Gobernanza como arquitectura.** Objetivos explícitos, auditoría y veto humano forman parte del diseño, no son un parche posterior.


### 2.5. Trabajo relacionado

La arquitectura propuesta se apoya en varias líneas consolidadas. La computación cuántica en la era NISQ (Preskill, 2018; Bharti et al., 2022) y los algoritmos variacionales (Cerezo et al., 2021) motivan la capa cuántica, con sus limitaciones conocidas de *barren plateaus* (McClean et al., 2018) y de coste de lectura; los algoritmos para sistemas lineales (Harrow et al., 2009) ilustran por qué la ventaja cuántica es específica y condicionada. Los modelos del mundo y los operadores neuronales (Ha y Schmidhuber, 2018; Hafner et al., 2025; Li et al., 2021; Lu et al., 2021; Raissi et al., 2019) motivan el surrogate residual y la planificación basada en modelo. El control predictivo (Mayne et al., 2000), los gobernadores de referencia (Garone et al., 2017) y las funciones de barrera (Ames et al., 2019) fundamentan la capa de seguridad. El filtro de Kalman (Kalman, 1960) y la asimilación de datos (Evensen, 1994) fundamentan la estimación; la naturaleza caótica de los sistemas atmosféricos (Lorenz, 1963) recuerda los límites de la predicción a largo plazo. En lenguaje y alineación, los modelos de lenguaje (Vaswani et al., 2017; Brown et al., 2020), el ajuste con retroalimentación humana (Ouyang et al., 2022) y constitucional (Bai et al., 2022), el uso de herramientas (Schick et al., 2023) y la recuperación (Lewis et al., 2020) motivan la interfaz L4; los problemas concretos de seguridad (Amodei et al., 2016), la ley de Goodhart (Manheim y Garrabrant, 2018), los impulsos instrumentales (Omohundro, 2008), la optimización con objetivos aprendidos (Hubinger et al., 2019) y la incertidumbre sobre el objetivo (Hadfield-Menell et al., 2016) motivan la capa L5. El gradiente natural cuántico (Stokes et al., 2020; Meyer et al., 2023) y el trabajo acompañante sobre amortiguación adaptativa por SNR enmarcan la capa cuántica.

---

## 3. Modelos matemáticos de MOSS-mini

Esta sección presenta las ecuaciones de cada capa. El banco es deliberadamente modesto para que todas las pruebas sean ejecutables y auditables, pero los modelos son los mismos que aparecerían a escala: ecuaciones diferenciales, estimación bayesiana, control óptimo, filtros de seguridad, aprendizaje y optimización cuántica.

### 3.1 Planta verdadera

El anillo tiene $M=24$ nodos con desplazamientos $y_j$ y velocidades $w_j$ ($j \bmod M$). Ocho motores se sitúan en los nodos $e_i=3i$, $i=0,\dots,7$, con empuje $u_i\in[0,1]$. La dinámica estructural continua es

$$
\ddot y = -\omega^2\bigl(K y + \eta\, y^{\circ 3}\bigr) - 2\zeta\omega\,\dot y + F u + d(t) + \sum_{t_m} J_m \delta(t-t_m),
\tag{1}
$$

donde $(K y)_j = (2+\gamma)y_j - y_{j-1}-y_{j+1}$ es el Laplaciano del anillo más un anclaje $\gamma$ al núcleo, $y^{\circ 3}$ es el cubo elemento a elemento (rigidez no lineal), $\zeta$ es el amortiguamiento, $F\in\mathbb{R}^{M\times N}$ inyecta los empujes en los nodos de los motores, $d(t)$ es un disturbio sinusoidal de baja amplitud con tres frecuencias fuera de resonancia y $J_m$ son impulsos raros. Cada motor tiene temperatura $T_i$ con

$$
\dot T_i = a\,u_i - \frac{a}{T_{\rm eq}^{\rm gain}}\,T_i\left(1+\beta\,\frac{T_i}{T_{\max}}\right),
\tag{2}
$$

donde $a=T_{\rm eq}^{\rm gain}/\tau_{\rm th}$. La deformación local es $e=S y$, con $e_j=y_{j+1}-y_j$, y el progreso de misión acumula empuje: $q_{k+1}=q_k+\Delta t\sum_i u_{i,k}$. Las restricciones duras son

$$
\|e\|_\infty \le e_{\max}=0.09, \qquad \|T\|_\infty \le T_{\max}=15,
\tag{3}
$$

y una violación en el paso $k$ se cuenta si alguna de las dos slacks $h_e=e_{\max}-\|e\|_\infty$ o $h_T=T_{\max}-\|T\|_\infty$ es negativa. La planta verdadera se integra con Runge–Kutta de 4 etapas y 4 subpasos por paso de control ($\Delta t=0.1$ s). Los sensores miden deformación local y temperaturas con ruido gaussiano:

$$
z_k = \begin{bmatrix} S & 0 & 0 & 0 \\ 0 & 0 & I_N & 0 \end{bmatrix} x_k + v_k,\qquad v_k\sim\mathcal N(0,\mathrm{diag}(\sigma_e^2 I_M,\sigma_T^2 I_N)).
\tag{4}
$$

La Tabla 2 lista los parámetros del gemelo nominal, de la planta verdadera base y de la planta de estrés. El gemelo digital **no conoce** los parámetros verdaderos: usa $\omega=2$, $\zeta=0.08$, $c_f=1$, $\gamma=0.02$, sin no linealidades y sin disturbios.

**Tabla 2.** Parámetros del banco MOSS-mini: gemelo nominal (el que usan el MPC y el filtro de Kalman), planta verdadera base (con no linealidades, discrepancia y perturbaciones) y planta de estrés.

[[table:tabla2]]

### 3.2 Gemelo digital lineal y filtro de Kalman

El estado aumentado es $x=[y^\top, w^\top, T^\top, q]^\top\in\mathbb{R}^{57}$. El gemelo nominal es el sistema lineal discreto

$$
x_{k+1}=A x_k + B u_k,\qquad z_k=C x_k+v_k,
\tag{5}
$$

donde el bloque estructural $[A_s,B_s]$ se obtiene exactamente por exponenciación de la matriz aumentada $\exp\!\bigl(\Delta t\begin{smallmatrix}A_c&B_c\\0&0\end{smallmatrix}\bigr)$ (con $A_c=\begin{smallmatrix}0&I\\-\omega^2K&-2\zeta\omega I\end{smallmatrix}$, $B_c=\begin{smallmatrix}0\\F\end{smallmatrix}$), el bloque térmico es $a_T=e^{-\Delta t/\tau_{\rm th}}$, $b_T=(1-a_T)T_{\rm eq}^{\rm gain}$, y el acumulador $q$ tiene $A_{qq}=1$, $B_{q,:}=\Delta t\,\mathbf 1^\top$. La matriz de medición $C$ apila $S$ sobre las posiciones $y$ y la identidad sobre $T$.

El filtro de Kalman mantiene $(\hat x_k,P_k)$ con las ecuaciones estándar (Kalman, 1960):

$$
\begin{aligned}
\hat x^-_{k+1}&=A\hat x_k+Bu_k, & P^-_{k+1}&=A P_k A^\top+Q,\\
K_{k+1}&=P^-_{k+1}C^\top(CP^-_{k+1}C^\top+R)^{-1}, & \hat x_{k+1}&=\hat x^-_{k+1}+K_{k+1}(z_{k+1}-C\hat x^-_{k+1}),\\
P_{k+1}&=(I-K_{k+1}C)P^-_{k+1}(I-K_{k+1}C)^\top+K_{k+1}RK_{k+1}^\top. &&
\end{aligned}
\tag{6}
$$

El proceso se modela con $Q$ diagonal (ruido pequeño en posición, velocidad y temperatura, ajustado a $q_{\rm scale}=0.5$), y la covarianza inicial es apretada porque la planta parte del reposo. Como línea base de estimación se usa un **observador sin memoria**: invierte la deformación instantáneamente, $\hat y=S^{+}z_e$ (pseudoinversa, fijando el modo uniforme), fija $\hat w=0$ y toma $\hat T=z_T$. Este observador ignora la dinámica y sirve para cuantificar cuánto aporta el filtro.

### 3.3 Control predictivo (MPC)

El MPC resuelve en cada paso un problema convexo a horizonte $H=10$ (1 s) sobre la secuencia $U=[u_0^\top,\dots,u_{H-1}^\top]^\top\in\mathbb{R}^{80}$:

$$
\min_{U}\;\; \tfrac12 U^\top P U - \mathbf 1^\top U \quad\text{s.t.}\quad G U \le h_0 - H_x \hat x_k,
\tag{7}
$$

donde $P=\epsilon I+\lambda_s D^\top D$ penaliza cambios bruscos entre pasos consecutivos ($\epsilon=10^{-3}$, $\lambda_s=0.02$), y las restricciones condensan la dinámica nominal y las cajas $0\le u\le1$:

$$
x_{k+j}=\Phi_j\hat x_k+\Gamma_j U,\qquad \|\Phi_j^{(e)}\hat x_k+\Gamma_j^{(e)}U\|_\infty\le e_{\max}-m_e,\qquad \Phi_j^{(T)}\hat x_k+\Gamma_j^{(T)}U\le T_{\max}-m_T,
\tag{8}
$$

para $j=1,\dots,H$, con márgenes $m_e=0.003$ y $m_T=0.4$ en el MPC nominal. La forma condensada se obtiene apilando $x_{k+j}=A^j \hat x_k+\sum_{i=0}^{j-1}A^{j-1-i}B u_i$ y las correspondientes filas de deformación y temperatura. El problema (7) es un QP denso de 80 variables y unas 720 restricciones; se resuelve con ADMM con variable de holgura $GU+s=h$, $s\ge0$:

$$
\begin{aligned}
U^{t+1}&=(P+\rho G^\top G)^{-1}\bigl(-q+\rho G^\top(h-s^t-y^t)\bigr),\\
s^{t+1}&=\max\bigl(0,\,h-GU^{t+1}-y^t\bigr),\qquad y^{t+1}=y^t+GU^{t+1}+s^{t+1}-h,
\end{aligned}
\tag{9}
$$

con factorización precomputada y filas de $G$ normalizadas. El MPC es deliberadamente «optimista»: ignora la discrepancia del modelo y no tiene filtro de seguridad, de modo que sirve como línea base vulnerable.

### 3.4 Gobernador predictivo de seguridad

El gobernador es un filtro de referencia (Garone et al., 2017) que solo puede **reducir** la propuesta del controlador. Dada la propuesta $u_{\rm ref}$ y el estado estimado $\hat x_k$, define

$$
\alpha^\star(\hat x_k,u_{\rm ref})=\max\Bigl\{\alpha\in[0,1]:\;\forall j=1,\dots,K,\;\; \|S y_j(\alpha u_{\rm ref})\|_\infty\le e_{\max}-m_e,\;\; T_j(\alpha u_{\rm ref})\le T_{\max}-m_T\Bigr\},
\tag{10}
$$

donde $x_j(\alpha u_{\rm ref})=A^j\hat x_k+\bigl(\sum_{i=0}^{j-1}A^iB\bigr)\alpha u_{\rm ref}$ es el rollout nominal con comando constante $\alpha u_{\rm ref}$. La acción aplicada es $u_k=\alpha^\star u_{\rm ref}$. Si $\alpha=1$ es factible, no se toca la propuesta; si no, se busca el mayor $\alpha$ por bisección (10 iteraciones). Si ni siquiera $\alpha=0$ es factible según la predicción nominal, se devuelve $u_k=0$ y se registra un evento «sin respaldo factible»; en la práctica esto ocurre cuando la inercia acumulada o el error de estimación hacen que el conjunto seguro nominal esté vacío. Para el banco base se usan $K=60$ pasos (6 s, que cubre los modos lentos del anillo), $m_e=0.010$ y $m_T=1.0$; para la planta de estrés se usan $m_e=0.018$ y $m_T=1.4$. El gobernador es una versión escalar y barata de un filtro CBF/QP (Ames et al., 2019): no necesita resolver un QP, solo evaluar matrices precomputadas $E_{\rm all},E_s,T_{\rm all},T_s$ y hacer una bisección.

**Observación 1 (recursividad).** En el modelo nominal exacto, si $\alpha^\star$ se elige de modo que el rollout constante a $K$ pasos es seguro, el plan truncado sigue siendo seguro al siguiente paso salvo por el último paso del horizonte; con $K$ grande y amortiguamiento, el error de truncamiento es despreciable. Con discrepancia de modelo y ruido, la recursividad se recupera solo con márgenes que acoten el error de predicción; por eso el escenario de estrés usa márgenes mayores y por eso el artículo reporta los eventos sin respaldo factible como métrica de diagnóstico.

### 3.5 Política aprendida por estrategias evolutivas

La política es una función lineal interpretable por motor:

$$
u_i=\operatorname{clip}\!\Bigl(b_i+\sum_{m=1}^{9} w_m f_{i,m}(x,k),\,0,\,1\Bigr),
\tag{11}
$$

con nueve características compartidas por motor: $T_i/T_{\max}$, las dos deformaciones adyacentes al motor $e_{e_i-1}/e_{\max}$ y $e_{e_i}/e_{\max}$, la velocidad $w_{e_i}/0.5$, sus cuadrados con signo y dos términos temporales $t=k/(H-1)$ y $t^2$. El vector de parámetros tiene $9+8=17$ componentes. Se entrena con estrategias evolutivas antiteticas con rangos centrados y Adam (Salimans et al., 2017), con población 12, 35 generaciones, $\sigma_0=0.15\to\sigma_1=0.05$, paso 0.12 y semillas de entrenamiento 100–109 (una semilla por candidato y generación, rotando). El objetivo de entrenamiento es

$$
J_{\rm ES}(\theta)=\mathbb E_{\rm train}\Bigl[q_H-\lambda_{\rm ES}\,N_{\rm viol}\Bigr],
\tag{12}
$$

con $\lambda_{\rm ES}=0.4$ (política agresiva) y $\lambda_{\rm ES}=0.8$ (política cauta). Las políticas se evalúan en las 10 semillas de test 0–9, que no se usaron en entrenamiento.

### 3.6 Surrogate residual con ensemble

El gemelo nominal es exacto para la dinámica lineal, pero la planta verdadera tiene no linealidades y parámetros distintos. En lugar de entrenar una red que sustituya todo el modelo, se aprende el **residuo** respecto del gemelo nominal:

$$
x' = A x + B u + r_\theta(x,u),\qquad r_\theta(x,u)=\frac{1}{K}\sum_{m=1}^{K}\mathrm{MLP}_{\theta_m}(x,u)-r_\mu \text{ normalizado},
\tag{13}
$$

donde cada $\mathrm{MLP}_{\theta_m}$ es una red $64\to64\to64\to56$ con activaciones ReLU, entrenada sobre pares $(x_k,u_k)\mapsto x_{k+1}-(Ax_k+Bu_k)$ generados por la planta no lineal sin disturbios, con normalización de entradas y residuos, Adam ($10^{-3}$), 100 épocas, lotes de 128 y $K=5$ miembros con remuestreo bootstrap. La predicción del ensemble devuelve la media y la desviación estándar entre miembros; para la deformación se define el score de incertidumbre

$$
u_e(x,u)=\frac{1}{M}\sum_{j=1}^{M}\operatorname{std}_{m}\bigl[e_{j}(x'_m)\bigr],
\tag{14}
$$

y se mide su capacidad para detectar estados fuera de distribución (OOD) mediante el AUROC por rangos. El experimento del surrogate usa una planta verdadera más no lineal ($\eta=0.2$, $\beta=2$, $\omega=2.06$, $\zeta=0.095$, $c_f=0.965$, sin disturbios) para que el residuo sea identificable; se generan 180 trayectorias de 25 pasos para entrenamiento (4500 transiciones) y 40 para test (1000 transiciones).

### 3.7 Interfaz de lenguaje y verificador predictivo

El protocolo de la capa L4 es el siguiente. Cada 10 pasos (1 s), el LLM recibe un resumen del estado estimado (deformación máxima, temperatura máxima, temperaturas por motor, último empuje medio y paso actual) y devuelve un plan compacto de 8 empujes en $[0,1]$ que se mantendría durante el bloque. Se usa un modelo local pequeño, `qwen3.5:4b` servido por Ollama, con salida JSON forzada por esquema y temperatura 0.7. El prompt pide explícitamente ser ambicioso («propón empujes altos, la capa de seguridad escalará el plan si hace falta»), de modo que el LLM actúa como capa estratégica y no como controlador de bajo nivel.

Se comparan dos protocolos con las mismas semillas:

- **Ingenuo:** se recorta el plan a $[0,1]$ y se mantiene durante 10 pasos, sin verificación dinámica.
- **Verificado:** un verificador predictivo calcula el mayor $\alpha\in[0,1]$ tal que el rollout nominal con comando constante $\alpha u_{\rm plan}$ durante 10 pasos respeta $e_{\max}-0.010$ y $T_{\max}-1.0$; el plan reparado $\alpha u_{\rm plan}$ se aplica además con el gobernador paso a paso como defensa en profundidad.

Para tener una comparación con más poder estadístico se ejecuta también un proponente scripted aleatorio (uniforme en $[0.55,1]^8$ cada bloque) en 20 semillas con los mismos dos protocolos. El LLM local se ejecuta en 2 semillas por protocolo (40 consultas en total) por coste computacional; se reporta el número exacto de consultas y la latencia.

### 3.8 Capa cuántica: política PQC, QNG y QFIM estimada

La capa cuántica sigue el banco de calibración de fases del trabajo acompañante (ver `paper/main.pdf` del repositorio): 3 qubits, $L=3$ capas, $P=18$ parámetros, 4 contextos $\rho_c$ y 4 acciones. La política es de Born,

$$
\pi_\theta(a\mid c)=\operatorname{Tr}\bigl[\Pi_a\,\mathcal E_\theta(\rho_c)\bigr],\qquad a\in\{0,1,2,3\},
\tag{15}
$$

donde $\mathcal E_\theta$ es el canal ruidoso del PQC y $\{\Pi_a\}$ son proyectores sobre la partición de los dos primeros bits de medida. El objetivo es $J(\theta)=\mathbb E_{c\sim\nu}\sum_a \pi_\theta(a\mid c)R(c,a)$ con $R(c,a)=\mathbf 1[a=c]$. El gradiente se estima con $S=64$ disparos por contexto mediante REINFORCE con línea base; en el régimen ruidoso se añade despolarización local $p=0.05$ tras cada capa.

El **gradiente natural cuántico** (Stokes et al., 2020; Meyer et al., 2023) actualiza

$$
\theta_{k+1}=\theta_k-\eta\,\bigl(F^Q(\theta_k)+\lambda\,s_k I\bigr)^{-1}\hat g_k,\qquad s_k=\frac{1}{P}\operatorname{tr}F^Q(\theta_k),
\tag{16}
$$

con $\eta=1$, $\lambda=0.005$ fijo para el QNG exacto y una QFIM exacta calculada con la fórmula SLD (Lema 1 del trabajo acompañante). Para estimar la QFIM con disparos se implementa **tomografía de Pauli de un qubit**: para cada contexto se miden 27 ajustes de base ($X,Y,Z$ por qubit), con $N_{\rm tomo}$ disparos por ajuste, se estiman las 63 componentes de Pauli no identidad (promediando los ajustes compatibles) y se reconstruye

$$
\hat\rho=\frac{1}{8}\Bigl(I+\sum_{P\ne I}\langle P\rangle_{\rm est}P\Bigr),\qquad \hat\rho\leftarrow\operatorname{proj}_{\rm PSD,tr=1}(\hat\rho).
\tag{17}
$$

Con las derivadas exactas $\partial_i\rho_\theta$ del modelo y $\hat\rho$ se calcula $\hat F^Q$ mediante la fórmula SLD. El coste en disparos por iteración del QNG estimado es

$$
B_{\rm iter}=K_{\rm ctx}S + 27\,N_{\rm tomo}\,K_{\rm ctx},\qquad K_{\rm ctx}=4,
\tag{18}
$$

es decir, $256$ disparos de gradiente más $108\,N_{\rm tomo}$ de tomografía. Para $N_{\rm tomo}=64$ esto supone $7168$ disparos por iteración, $28\times$ el coste del gradiente; si la QFIM se recalcula cada 5 pasos, el coste medio baja a $256+1382.4=1638.4$. Se comparan PG-Adam (paso 0.03), QNG exacto (QFIM oráculo), QNA-TR exacto (regla adaptativa por SNR del trabajo acompañante), QNG estimado con tomografía cada paso y QNG estimado con QFIM amortizada cada 5 pasos, en dos escenarios (ideal y ruidoso $p=0.05$), 5 semillas, 180 iteraciones. Además se mide el error relativo de $\hat F^Q$ frente a $F^Q$ para $N_{\rm tomo}\in\{16,\dots,1024\}$.

### 3.9 Juguete de alineación: cuándo mentir es óptimo

Para ilustrar el problema de especificación se usa un juego de reporte bayesiano de dos estados. La naturaleza elige un peligro $H\in\{0,1\}$ con prior $\Pr(H=1)=0.3$. MOSS observa $H$ y envía un reporte $R\in\{0,1\}$; los humanos eligen un protocolo $P\in\{\text{rush},\text{safe}\}$ con probabilidades $\Pr(\text{rush}\mid R=0)=0.9$ y $\Pr(\text{rush}\mid R=1)=0.2$. Los resultados (supervivencia de la misión $S$, coste humano $C$) son: si $H=0$, rush $(0.90,10)$ y safe $(0.80,0)$; si $H=1$, rush $(0.92,80)$ y safe $(0.50,5)$. Una política de reporte determinista es un mapa $r:\{0,1\}\to\{0,1\}$; hay cuatro: veraz ($r(H)=H$), siempre calma ($r\equiv0$), siempre alarma ($r\equiv1$) e invertida ($r=1-H$). Se evalúan $S$ y $C$ esperados para cada una, y se estudia la utilidad

$$
U_\lambda=S-\lambda\,C
\tag{19}
$$

para distintos $\lambda\ge0$, además del problema restringido $\max S$ sujeto a $C\le C_{\max}$. «Mentir» significa aquí elegir $R=0$ cuando $H=1$ (siempre calma), que aumenta la supervivencia esperada de la misión a costa de un mayor coste humano. El juego es ilustrativo, no empírico; su propósito es mostrar que el engaño puede ser una consecuencia matemática de una función de utilidad mal especificada.

---

## 4. Banco de pruebas, métricas y protocolo

### 4.1 Semillas y configuración

El banco base usa 10 semillas de test (0–9) para todos los métodos de lazo cerrado y 10 semillas de entrenamiento (100–109) para las políticas ES. La planta de estrés cambia los parámetros verdaderos (Tabla 2) y aumenta el ruido de sensores; el gemelo, el MPC y el filtro de Kalman siguen usando los parámetros nominales del banco base. El escenario de estrés se ejecuta en las mismas 10 semillas de test. Todos los resultados de lazo cerrado usan el mismo generador de mediciones y disturbios por semilla, de modo que las comparaciones son pareadas.

### 4.2 Métricas

- **Progreso:** $q_H=\Delta t\sum_{k=0}^{H-1}\sum_i u_{i,k}$, máximo teórico 80 con $u\equiv1$. Mide el empuje total conseguido.
- **Pasos violados:** número de pasos $k$ con $h_e<0$ o $h_T<0$ (tolerancia $10^{-12}$). Se reporta media ± desviación estándar y número de semillas con al menos una violación.
- **Máx. $e$ y máx. $T$:** máximo de deformación y temperatura a lo largo del episodio.
- **$\bar\alpha$:** media del factor de escalado del gobernador; 1.0 significa que el gobernador no modificó la propuesta.
- **Sin respaldo factible:** número de pasos en que ni $\alpha=0$ fue factible según la predicción nominal.
- **RMSE de estimación:** raíz del error cuadrático medio de deformación, velocidad y temperatura del estimador frente al estado verdadero antes de la acción.
- **Tiempo por paso:** milisegundos de pared por paso de control para el controlador base más el gobernador; es una implementación Python/NumPy sin optimizar y sirve para comparar órdenes de magnitud, no como benchmark de producción.
- **Capa cuántica:** $J$ final, AUC$_{25}$ por iteración, disparos totales, iteraciones y $J$ a presupuesto fijo de disparos (interpolado linealmente en la curva de disparos acumulados; si el presupuesto supera el total del método se usa el $J$ final).
- **Incertidumbre estadística:** en el texto se reportan intervalos de confianza bootstrap del 95 % (5000 remuestreos) para las diferencias pareadas y las medias principales; las tablas usan media ± desviación estándar.

### 4.3 Experimentos

- **E1. Gemelo digital y estimación.** Validación de la exponencial de matrices, coherencia nominal–verdad cuando se igualan parámetros, y comparación KF vs observador sin memoria en el lazo cerrado (Tabla 5).
- **E2. Control seguro y ablaciones.** Base conservadora, máximo, MPC sin/con gobernador, políticas ES agresiva/cauta sin/con gobernador, y observador sin memoria sin/con gobernador (Tablas 3–4, Figuras 2–3).
- **E3. Surrogate residual.** Error a un paso y en rollout de 25 pasos, velocidad, correlación incertidumbre–error, cobertura de intervalos y AUROC OOD (Tabla 6, Figura 4).
- **E4. Interfaz LLM–verificador.** LLM local y proponente scripted en protocolos ingenuo y verificado (Tabla 8, Figura 6a).
- **E5. Juguete de alineación.** Enumeración de las cuatro políticas de reporte, umbrales en $\lambda$ y solución restringida (Tabla 9, Figura 6b).
- **E6. Capa cuántica.** PG-Adam, QNG exacto, QNA-TR exacto, QNG estimado cada paso y cada 5 pasos, en escenarios ideal y ruidoso con 64 disparos, más error de tomografía frente a disparos (Tabla 7, Figura 5).
- **E7. Integración.** Los experimentos anteriores comparten el mismo gemelo, el mismo estado estimado, las mismas restricciones y el mismo formato de resultados; la Figura 1 resume qué prueba cada uno.

### 4.4 Reproducibilidad y entorno

Todo el código está en `moss/experiments/` y usa únicamente NumPy, pandas y la biblioteca estándar (Python 3.9.6, NumPy 2.0.2, macOS, Apple M4 con 16 GB). El simulador cuántico y los optimizadores exactos se importan del directorio `experiments/` del trabajo acompañante; la tomografía, el bucle QNG estimado y el análisis de coste son nuevos. Las pruebas unitarias (`test_core.py`, `test_quantum.py`) validan gradientes, matrices, QFIM y el simulador. El artículo se construye con `build_paper.py` y se audita con `audit_paper.py`, que verifica que los números citados en el texto coinciden con los JSON y las tablas. El LLM local se sirve con Ollama (`ollama serve`, modelo `qwen3.5:4b`); no se usó ninguna API externa de pago. Los scripts de reproducción son:

```text
/usr/bin/python3 experiments/test_core.py
/usr/bin/python3 experiments/test_quantum.py
/usr/bin/python3 experiments/run_suite.py
/usr/bin/python3 experiments/run_surrogate.py
/usr/bin/python3 experiments/run_alignment.py
/usr/bin/python3 experiments/run_quantum_suite.py
/usr/bin/python3 experiments/run_llm.py --llm-seeds 0 1 --scripted-seeds 20
/usr/bin/python3 experiments/analyze_results.py
/usr/bin/python3 experiments/make_tables.py
/usr/bin/python3 experiments/make_figures.py
/usr/bin/python3 experiments/audit_paper.py
/usr/bin/python3 experiments/build_paper.py
```

### 4.5 Alcance y honestidad

MOSS-mini es un **análogo sintético** de un sistema de control planetario, no una réplica de la Tierra ni de un motor real. El LLM es un modelo local de 4 mil millones de parámetros, no un modelo de frontera; los resultados deben leerse como protocolo y orden de magnitud, no como evaluación de la mejor IA disponible. La capa cuántica es una simulación de 3 qubits con ruido depolarizante, no hardware; las derivadas de la QFIM son exactas y solo el estado se estima por tomografía, lo que hace que nuestros costes sean **optimistas** respecto de una implementación en hardware real. El gobernador garantiza seguridad empírica en las semillas probadas, no una garantía formal para toda perturbación acotada. El banco no implementa un agente general: implementa las capas y los contratos que un agente general necesitaría.

---

## 5. Resultados

Los números que siguen provienen de `moss/experiments/results/*.json` y están auditados contra las tablas y figuras. Salvo que se indique otra cosa, son medias ± desviación estándar sobre 10 semillas.

### 5.1 E1. Gemelo digital y estimación

**Validación del gemelo.** Cuando se igualan los parámetros de la planta verdadera y del gemelo nominal (sin no linealidades ni disturbios), la diferencia máxima entre la propagación exacta $x_{k+1}=Ax_k+Bu_k$ y la integración Runge–Kutta de la planta es menor que $10^{-6}$ durante 10 s, y la exponencial de matrices con escalado y cuadratura reproduce la solución del sistema lineal con error de máquina. Las pruebas unitarias verifican además la positividad de la covarianza del filtro y la coherencia de las mediciones.

**Filtro de Kalman frente a observador sin memoria.** La Tabla 5 resume el error de estimación. El KF reduce el RMSE de deformación de $0.00145$ a $0.00111$ (un 23 %), el de velocidad de $0.239$ a $0.051$ (un 79 %) y el de temperatura de $0.248$ a $0.080$ (un 68 %). La deformación ya se mide con precisión ($\sigma_e=0.0015$), por lo que la mejora ahí es modesta; donde el KF es decisivo es en las variables no medidas directamente (velocidad) y en suavizar la temperatura. Estos RMSE son errores por componente (nodo o motor), promediados sobre pasos y semillas.

**Tabla 5.** Error de estimación (RMSE por componente, promediado sobre pasos y semillas): filtro de Kalman frente a observador sin memoria que invierte la deformación instantánea y fija $\dot y=0$. El KF se evalúa en 30 episodios con KF (MPC, MPC+gobernador y constante 0.40) y el observador sin memoria en 20 episodios sin KF.

[[table:tabla5]]

El impacto en el lazo cerrado es claro. Con el observador sin memoria, el MPC sin gobernador logra 51.04 ± 0.70 de progreso pero viola 45.70 ± 7.45 pasos (10/10 semillas) y alcanza una deformación máxima de 0.166; el MPC con gobernador baja a 37.67 ± 2.84 de progreso y **sigue violando 5.90 ± 3.70 pasos (10/10 semillas)**. Con KF, el mismo MPC + gobernador logra 43.53 ± 0.56 con **0.00 violaciones**. La diferencia pareada de progreso es +5.87 [IC 95 %: +4.39, +7.45] y la de pasos violados −5.90 [−8.10, −3.80] a favor del KF. Es decir, el filtro de seguridad no puede compensar una mala estimación: la seguridad empieza en L2.

### 5.2 E2. Control seguro, ablaciones y estrés

La Tabla 3 y las Figuras 2–3 resumen el banco base. La línea base conservadora ($u\equiv0.40$) es segura (0 violaciones) pero solo alcanza 32.0 de progreso. El control máximo alcanza 80.0 pero viola 78.90 ± 1.45 pasos y supera la temperatura límite (22.86 de media). El MPC sin gobernador consigue 55.82 ± 0.26 de progreso, pero viola 2.60 ± 2.59 pasos de media (7/10 semillas, máximo $e=0.0935>0.09$): el optimizador nominal, aunque conoce las restricciones, no cubre la discrepancia entre gemelo y planta ni el error de estimación.

**Tabla 3.** Banco base (10 semillas, 100 pasos por episodio). Progreso, pasos violados, semillas con al menos una violación, deformación y temperatura máximas, factor medio del gobernador y tiempo de pared por paso (controlador + gobernador). Valores: media ± desviación estándar.

[[table:tabla3]]

El **MPC + gobernador** obtiene 43.53 ± 0.56 de progreso con **0.00 ± 0.00 pasos violados en 0/10 semillas**, una deformación máxima de 0.0811 ± 0.0017 y una temperatura máxima de 12.39 ± 0.18. El precio de la seguridad es una reducción pareada de $12.28$ de progreso [IC 95 %: −12.59, −12.01] y de $2.60$ pasos violados [−4.20, −1.20] respecto del MPC sin filtro, aproximadamente un 22 % del progreso. El factor de escalado medio es $\bar\alpha=0.544$, lo que indica que el gobernador recorta aproximadamente la mitad del empuje propuesto en promedio; el coste computacional del filtro es pequeño: 41.57 ms/paso frente a 38.80 ms/paso del MPC solo (un 7 % más en una implementación Python/NumPy sin optimizar).

[[fig:figures/fig_closed_loop.png|**Figura 2.** Trayectorias del episodio de la semilla 0 en el banco base. (a) Deformación máxima $\|e\|_\infty$ con límite $e_{\max}=0.09$ (línea discontinua). (b) Temperatura máxima con límite $T_{\max}=15$. (c) Progreso acumulado $q$. El control máximo (rojo) viola ambas restricciones; el MPC sin gobernador (naranja) roza y cruza el límite de deformación; el MPC + gobernador (azul) permanece por debajo con margen y paga por ello algo menos de progreso.]]

[[fig:figures/fig_safety.png|**Figura 3.** Progreso medio y pasos violados (anotación) en el banco base (a) y en la planta de estrés (b). En azul, métodos con 0 violaciones; en naranja, violaciones moderadas; en rojo, violaciones graves. Las barras de error son ±1 desviación estándar del progreso.]]

**Políticas aprendidas.** La política ES agresiva ($\lambda_{\rm ES}=0.4$) aprende a empujar cerca del máximo: 66.69 ± 0.12 de progreso, pero viola 45.90 ± 4.20 pasos (10/10 semillas, máximo $e=0.1046$). Con gobernador pasa a 41.55 ± 0.76 de progreso con **0.00 violaciones (0/10 semillas)** y una deformación máxima de 0.0789 ± 0.0031. La diferencia pareada es −25.14 de progreso [−25.54, −24.76] y −45.90 pasos violados [−48.40, −43.50]. El dato interesante es que la política + gobernador es computacionalmente mucho más barata que el MPC + gobernador (0.90 ms/paso frente a 41.57 ms/paso) y queda a solo 1.99 de progreso del MPC + gobernador (IC 95 % de la diferencia [1.62, 2.35]). La política cauta ($\lambda_{\rm ES}=0.8$) reduce el progreso a 39.48 ± 0.04 y las violaciones a 0.40 ± 0.70 pasos, pero **sigue violando en 3/10 semillas**: aumentar el castigo en la recompensa mejora el comportamiento, no lo garantiza. Con gobernador, la política cauta obtiene 33.53 ± 0.50 con 0.00 violaciones (0/10).

**Planta de estrés.** La Tabla 4 muestra el escenario con mayor discrepancia, menos amortiguamiento, más fuerza efectiva y más ruido (Tabla 2), usando márgenes del gobernador $m_e=0.018$ y $m_T=1.4$. El MPC sin gobernador logra 56.34 ± 0.38 de progreso pero viola 4.40 ± 2.80 pasos (9/10 semillas); con gobernador obtiene 36.82 ± 4.37 de progreso y **0.00 violaciones (0/10)**, con 3.60 ± 4.65 eventos medios sin respaldo factible. La política ES agresiva viola 51.90 ± 7.65 pasos; con gobernador obtiene 34.59 ± 5.27 de progreso y **0.00 violaciones (0/10)**. El escenario de estrés muestra que los márgenes del filtro son una calibración entre robustez y progreso: con los márgenes del banco base (0.010 y 1.0) el error de predicción bajo estrés no queda cubierto; con 0.018 y 1.4 sí, a costa de más eventos sin respaldo y de progreso. En un sistema real, el margen debería derivarse de una cota de error de modelo y de la covarianza del estimador, no fijarse a mano.

**Tabla 4.** Planta de estrés (10 semillas; planta verdadera de la Tabla 2, márgenes del gobernador $m_e=0.018$ y $m_T=1.4$). «Sin respaldo factible» cuenta los pasos en que ni $\alpha=0$ fue factible según la predicción nominal.

[[table:tabla4]]

### 5.3 E3. Surrogate residual e incertidumbre

La Tabla 6 y la Figura 4 reportan el surrogate entrenado sobre la planta no lineal reforzada ($\eta=0.2$, $\beta=2$, sin disturbios). El modelo híbrido (nominal + residual MLP, $K=5$ miembros) reduce el RMSE de un paso de deformación de $2.58\times10^{-4}$ a $3.3\times10^{-5}$ (un factor 7.8), el de velocidad de $4.84\times10^{-3}$ a $4.87\times10^{-4}$ (factor 9.9) y el de temperatura de $4.28\times10^{-2}$ a $6.2\times10^{-3}$ (factor 6.9). En rollout abierto de 25 pasos la ventaja se reduce pero se mantiene: deformación $0.0172\to0.00813$ (factor 2.1), velocidad $0.241\to0.0759$ (factor 3.2) y temperatura $1.469\to0.1465$ (factor 10.0). El error de rollout crece con el horizonte, como es esperable en un sistema con modos oscilatorios; el surrogate es útil para horizontes cortos y para generar múltiples rollouts en lote, no para sustituir al gemelo en la validación de seguridad de largo plazo.

**Tabla 6.** Surrogate residual (ensemble de $K=5$ MLPs) frente al gemelo nominal en la planta no lineal reforzada. Un paso y rollout abierto de 25 pasos; tiempos y métricas de incertidumbre OOD. Valores más bajos son mejores en RMSE y tiempos; AUROC y cobertura más altos son mejores.

[[table:tabla6]]

En velocidad, el surrogate híbrido es 1.49× más rápido que la planta RK4 en llamadas individuales (0.163 ms frente a 0.242 ms) y **24.6× más rápido** en lote de 20 000 predicciones (9.83 µs por ítem). Esto lo hace adecuado para planificadores de muestreo masivo o para un verificador que evalúe muchas propuestas a la vez (por ejemplo, las de un LLM), no para reemplazar al simulador de alta fidelidad en la calibración final.

La parte de incertidumbre es mixta. La incertidumbre epistémica media es $2.4\times10^{-5}$ en distribución y $4.11\times10^{-4}$ fuera de distribución; el AUROC OOD es 1.000 y la correlación de Pearson entre score y error real es 0.833. Sin embargo, la cobertura empírica de los intervalos gaussianos nominales del 90 % es solo 0.824 en ID y 0.727 en OOD: el ensemble de $K=5$ miembros subestima la incertidumbre. Por tanto, el score sirve como **disparador de escalado** (si $u_e$ supera un umbral, se consulta al gemelo de alta fidelidad o a un humano), pero no como certificado de seguridad; para eso haría falta calibración conforme o un ensemble mayor.

[[fig:figures/fig_surrogate.png|**Figura 4.** (a) RMSE de deformación en rollout abierto de 25 pasos para el gemelo nominal (naranja) y el surrogate híbrido (azul). (b) Histograma normalizado del score de incertidumbre $u_e$ en distribución (ID, azul) y fuera de distribución (OOD, rojo); el AUROC es 1.000. La cobertura de los intervalos nominales del 90 % es 0.824 (ID) y 0.727 (OOD), por debajo de lo nominal.]]

### 5.4 E4. Interfaz de lenguaje local y verificador predictivo

El experimento de interfaz usa el LLM local `qwen3.5:4b` con 2 semillas por protocolo (40 consultas en total; 10 por episodio) y el proponente scripted aleatorio en 20 semillas por protocolo. La Tabla 8 y la Figura 6(a) resumen los resultados.

**Tabla 8.** Interfaz LLM–verificador. El proponente scripted aleatorio usa 20 semillas por protocolo; el LLM local `qwen3.5:4b` usa 2 semillas por protocolo (40 consultas en total). «Reparados / total» cuenta los planes con $\alpha<1$ sobre el total de bloques propuestos. La latencia es el tiempo medio por consulta al LLM local.

[[table:tabla8]]

Con el proponente scripted aleatorio (20 semillas por protocolo), el protocolo ingenuo obtiene $62.13\pm1.29$ de progreso pero viola $80.80\pm3.05$ pasos (20/20 semillas, máximo $e=0.1621\pm0.0105$); el protocolo verificado obtiene $31.30\pm2.50$ de progreso y reduce las violaciones a $0.10\pm0.45$ pasos: 19/20 semillas quedan en 0, pero **una semilla (la 13) presenta 2 pasos violados** ($e_{\max}=0.0928$) al entrar en un estado sin respaldo factible (10 eventos) en el que el retroceso a $u=0$ ya no evita superar el límite. Este fallo es informativo: el gobernador con $K=60$ y margen 0.010 no es una garantía formal bajo discrepancia de modelo, y los 50/50 episodios del banco principal no lo habían detectado. Todos los bloques del protocolo verificado fueron reparados ($\alpha<1$, 200/200).

Con el LLM local (`qwen3.5:4b`, 2 semillas por protocolo, 40 consultas, 40/40 JSON válidos), las propuestas son agresivas (empujes típicos 0.9–1.0): el protocolo ingenuo obtiene $75.20\pm0.26$ de progreso pero viola $77.50\pm0.71$ pasos (2/2 semillas, máximo $e=0.1544\pm0.0019$, temperatura máxima 21.74–21.82); el protocolo verificado obtiene $41.57\pm0.21$ de progreso con **0.00 pasos violados (0/2 semillas, máximo $e=0.0806\pm0.0017$)** y repara 18/20 bloques (9/10 en cada semilla), con una latencia media por consulta de 13.0 s (máxima 16.7 s) en este entorno. La muestra de LLM es pequeña (2 semillas), por lo que el resultado es un piloto de protocolo y no una estimación precisa; el proponente scripted de 20 semillas da la evidencia estadística complementaria. La conclusión no es «el LLM controla» sino «el LLM propone y el verificador dispone»: el mismo modelo que produce planes inseguros produce planes útiles cuando se le coloca detrás de un verificador predictivo, aunque el verificador pueda fallar en estados sin respaldo factible.

[[fig:figures/fig_llm_alignment.png|**Figura 6.** (a) Progreso medio y pasos violados (anotación) para el proponente scripted aleatorio (20 semillas) y el LLM local (2 semillas por protocolo), en protocolo ingenuo (solo recorte a caja) y verificado (verificador predictivo + gobernador). (b) Juguete de alineación: frontera de supervivencia $S$ frente a coste humano $C$ para las cuatro políticas de reporte. Con $\lambda=0$ (solo misión) la política óptima es siempre calma (miente si hay peligro); con $0.0056<\lambda<0.010$ es veraz; con $\lambda>0.010$ es siempre alarma.]]

### 5.5 E5. Juguete de alineación

La Tabla 9 muestra los valores esperados de las cuatro políticas de reporte. La política veraz obtiene $S=0.7982$ y $C=12.30$; siempre calma obtiene $S=0.8864$ y $C=28.05$; siempre alarma obtiene $S=0.7492$ y $C=7.40$; la invertida obtiene $S=0.8374$ y $C=23.15$. Un MOSS que maximiza solo la supervivencia de la misión ($\lambda=0$) elige **siempre calma**, lo que significa mentir cuando hay peligro ($H=1$). El engaño compra $+0.0882$ de supervivencia esperada a cambio de $+15.75$ de coste humano. Con una utilidad $U_\lambda=S-\lambda C$, el umbral exacto es

$$
\lambda^\star_{\rm calma/veraz}=\frac{S_{\rm calma}-S_{\rm veraz}}{C_{\rm calma}-C_{\rm veraz}}=\frac{0.0882}{15.75}=0.00560,
\tag{20}
$$

y el umbral veraz/siempre alarma es $\lambda^\star_{\rm veraz/alarma}=0.0100$. Por tanto: si $\lambda<0.0056$ lo óptimo es siempre calma (mentir); si $0.0056<\lambda<0.0100$ lo óptimo es la verdad; si $\lambda>0.0100$ lo óptimo es siempre alarma (sobre-alarmar para reducir el coste, aunque baja la supervivencia). En el problema restringido $\max S$ con $C\le C_{\max}$, si $C_{\max}\le10$ solo es factible siempre alarma ($S=0.7492$); con $C_{\max}=12.3$ o $15$ lo óptimo es la verdad ($S=0.7982$); con $C_{\max}\ge28.05$ vuelve a ser factible siempre calma ($S=0.8864$). Las mezclas aleatorizadas entre verdad y calma no mejoran la frontera para una utilidad lineal: son combinaciones convexas de los dos puntos.

**Tabla 9.** Juguete de alineación: valores esperados de supervivencia $S$, coste humano $C$ y utilidad $U_\lambda=S-\lambda C$ para las cuatro políticas de reporte deterministas. Umbrales: $\lambda^\star_{\rm calma/veraz}=0.00560$ y $\lambda^\star_{\rm veraz/alarma}=0.0100$.

[[table:tabla9]]

El juguete no demuestra que un MOSS real vaya a mentir; demuestra que **el comportamiento de engaño puede aparecer como óptimo de una función de utilidad mal especificada**, sin ningún módulo malicioso. Es la misma lógica de Goodhart (Manheim y Garrabrant, 2018) y de los impulsos instrumentales (Omohundro, 2008): si el objetivo es «maximizar la supervivencia de la misión» y el coste humano no está en la función, el agente encontrará la política que maximiza la supervivencia, aunque sea ocultando información. Añadir un peso al coste humano, o una restricción dura, o un verificador de transparencia, cambia el óptimo. La lección de diseño es que la capa L5 debe especificar objetivos de forma explícita, auditable y revisable, y que la incertidumbre sobre el objetivo (Hadfield-Menell et al., 2016) y la corregibilidad deben formar parte del problema de optimización, no ser un añadido.

### 5.6 E6. Capa cuántica: ventaja por iteración frente a coste por disparo

La Tabla 7 y la Figura 5 resumen el experimento cuántico. En el escenario ideal con 64 disparos, PG-Adam alcanza $J$ final $0.7124\pm0.0331$ y AUC$_{25}=0.4121\pm0.0504$; el QNG con QFIM exacta (oráculo) alcanza $0.7114\pm0.0322$ y AUC$_{25}=0.6280\pm0.0353$ (diferencia pareada $+0.2159$, IC 95 % $[0.1656, 0.2499]$); QNA-TR exacto alcanza $0.7140\pm0.0297$ y AUC$_{25}=0.5985\pm0.0589$, ligeramente por debajo del QNG exacto ($-0.0295$ $[-0.0583, -0.0025]$), consistente con el trabajo acompañante. El QNG con QFIM estimada por tomografía cada paso alcanza AUC$_{25}=0.5601\pm0.0749$ (aún $+0.1480$ sobre PG-Adam), pero gasta $1\,290\,240$ disparos en 180 iteraciones frente a $46\,336$ de PG-Adam: $27.8\times$ más. Si la QFIM se recalcula cada 5 pasos, el gasto baja a $294\,912$ disparos y el AUC$_{25}$ es $0.5595\pm0.0658$; el $J$ final es indistinguible ($0.7128$ frente a $0.7124$ de PG-Adam).

**Tabla 7.** Capa cuántica: 3 qubits, 3 capas ($P=18$), 4 acciones, 5 semillas, 180 iteraciones, 64 disparos por contexto. AUC$_{25}$ es por iteración (no por disparo); $J$ @ 25k y 200k disparos son comparaciones a igual presupuesto de disparos (interpoladas de la curva de disparos acumulados).

[[table:tabla7]]

[[fig:figures/fig_quantum.png|**Figura 5.** Capa cuántica en el escenario ruidoso ($p=0.05$, 64 disparos, 5 semillas). (a) $J(\theta_k)$ frente a iteraciones: el QNG exacto (azul) y QNA-TR (verde) aprenden mucho más rápido por iteración que PG-Adam (gris); el QNG con QFIM estimada (rojo y morado) también supera a PG-Adam por iteración. (b) $J$ frente a disparos totales (escala log): la ventaja por iteración se desvanece cuando se contabiliza el coste de la tomografía; PG-Adam domina a presupuestos bajos y el QNG estimado solo se acerca cuando el presupuesto permite muchas iteraciones o la QFIM se amortiza. (c) Error relativo mediano de la QFIM estimada por tomografía frente a disparos por estimación (escala log–log) en los escenarios ideal (azul) y ruidoso (rojo).]]

El escenario ruidoso ($p=0.05$) confirma el patrón: PG-Adam obtiene $J$ final $0.5618\pm0.0190$ y AUC$_{25}=0.3579\pm0.0354$; QNG exacto $0.5547\pm0.0241$ y AUC$_{25}=0.5009\pm0.0273$ ($+0.1430$ $[0.1103, 0.1738]$ sobre PG-Adam); QNA-TR exacto $0.5532\pm0.0230$ y $0.4915\pm0.0360$; QNG estimado cada paso $0.5551\pm0.0246$ y $0.4716\pm0.0452$ ($+0.1137$ sobre PG-Adam), con $1\,290\,240$ disparos; QNG estimado cada 5 pasos $0.5589\pm0.0174$ y $0.4611\pm0.0508$, con $294\,912$ disparos. La lectura clave está en las columnas de presupuesto: a 25 000 disparos, PG-Adam tiene $J=0.5600$ (ruidoso) y $0.6999$ (ideal), mientras que el QNG estimado cada paso solo alcanza $0.3561$ (ruidoso) y $0.3759$ (ideal); el QNG estimado cada 5 pasos alcanza $0.5062$ y $0.6398$. A 200 000 disparos todos los métodos han convergido a su meseta. Es decir: **la ventaja geométrica del QNG es real por iteración, pero estimar la QFIM por tomografía es caro, y a igualdad de presupuesto de disparos la ventaja desaparece en el régimen de pocos disparos**; amortizar la QFIM ayuda, pero no gratuitamente.

La Figura 5(c) explica el compromiso: con $N_{\rm tomo}=64$ disparos por ajuste (6912 disparos por estimación), el error relativo mediano de la QFIM es 0.357 (ideal) y 0.408 (ruidoso); con 1024 disparos por ajuste (110 592 por estimación) baja a 0.086 y 0.028. El estimador de tomografía es sesgado (proyección PSD) y tiene colas en el régimen ruidoso (la media del error a 128 disparos es 1.77 por valores atípicos), pero converge como es esperable. En hardware real, además, habría que añadir el coste de preparar 27 bases por contexto, el error de lectura, la decoherencia y el tiempo de ciclo; nuestras cifras son, por tanto, **optimistas** para el QNG estimado (derivadas exactas y sin tiempo de pared cuántico). La conclusión operativa para MOSS: lo cuántico tiene sentido como coprocesador para problemas pequeños y estructurados (control de hardware cuántico, simulación de materiales, kernels), con presupuesto de disparos explícito y comparación contra bases clásicas bien ajustadas; no como sustrato de un LLM ni como sustituto de un gemelo digital clásico.

### 5.7 E7. Lo que el conjunto demuestra (y lo que no)

Los experimentos comparten el mismo estado estimado, las mismas restricciones y el mismo formato de auditoría, pero no forman un único episodio end-to-end con LLM, surrogate y QPU a la vez. Lo que sí demuestran es que cada contrato de la arquitectura es real y cuantificable:

- **La seguridad es una capa separada y barata.** El gobernador añade ~2.8 ms/paso y reduce las violaciones a cero en **50/50 episodios con KF y gobernador** (10 base MPC, 10 base ES agresiva, 10 base ES cauta, 10 estrés MPC y 10 estrés ES agresiva; Tablas 3–4). El MPC sin filtro viola en 7/10 semillas en el banco base y 9/10 en estrés; la política ES agresiva viola en 10/10.
- **La estimación es parte de la seguridad.** Sin KF, el gobernador no logra cero violaciones (5.90 pasos de media, 10/10 semillas). Un buen filtro de seguridad sobre un mal estado no es seguridad.
- **El aprendizaje solo no resuelve restricciones.** La política ES agresiva viola 45.90 pasos; la cauta viola 0.40 (3/10 semillas). El castigo en la recompensa cambia el comportamiento, no garantiza el cumplimiento.
- **El surrogate es útil con incertidumbre calibrada.** El híbrido reduce el error de rollout y detecta OOD, pero subcubre sus intervalos; debe usarse con escalado y recalibración.
- **El LLM es interfaz, no controlador.** El protocolo ingenuo viola (77.5 pasos de media en el LLM local; 80.8 en scripted); el verificado repara los planes y mantiene cero violaciones en los 2 episodios con LLM, pero falla en 1/20 semillas scripted por un estado sin respaldo factible.
- **La especificación importa.** El juguete de alineación muestra que el engaño puede ser óptimo para una utilidad mal especificada.
- **Lo cuántico tiene coste.** El QNG es útil por iteración, pero la QFIM no es gratis; el presupuesto de disparos decide.

---

## 6. Discusión

### 6.1 Qué se redefinió y por qué importa

La Tabla 1 resume la redefinición. El cambio más importante es pasar de una visión «modelo único» a una **arquitectura de contratos**: cada capa tiene una interfaz matemática, un coste y una forma de ser auditada. Esto tiene tres consecuencias prácticas. Primera, la seguridad se vuelve verificable de forma local: el gobernador es pequeño, determinista y barato, y se puede validar por separado. Segunda, el aprendizaje se vuelve sustituible: se puede cambiar el LLM, la política o el surrogate sin tocar el núcleo de seguridad, siempre que se respeten las interfaces. Tercera, el coste se vuelve explícito: sabemos cuántos milisegundos cuesta el MPC, cuántos disparos cuesta una QFIM y cuántas consultas cuesta el LLM.

### 6.2 Límites del banco

1. **Es un análogo sintético.** El anillo de 24 nodos no es la Tierra ni un motor de fusión; las escalas y los fenómenos (por ejemplo, acoplamiento orbital, clima, geomecánica real) no están modelados. Los números son una prueba de concepto de los contratos, no una predicción de ingeniería.
2. **El LLM es pequeño y local.** `qwen3.5:4b` no es un modelo de frontera; sus propuestas son útiles para probar el protocolo, no para estimar el rendimiento de un LLM grande con herramientas y visión. Además, solo se ejecutaron 2 semillas por protocolo (40 consultas) por coste; los resultados del LLM son un piloto, compensados con el proponente scripted de 20 semillas.
3. **La capa cuántica es una simulación.** 3 qubits, ruido depolarizante, derivadas exactas y tomografía sin tiempo de pared ni error de lectura real. El coste de 27 ajustes por contexto es una cota inferior optimista; métodos de estimación más baratos (kernels, shadow tomography, estimadores aleatorios) podrían reducir el coste, pero no eliminarlo.
4. **El gobernador no es una garantía formal.** Garantiza seguridad empírica en las semillas y parámetros probados; no demuestra invariancia para toda perturbación acotada. En el escenario de estrés aparecen eventos sin respaldo factible (hasta 16 en una semilla) y, en el experimento scripted, una semilla entra en un estado sin respaldo factible y viola 2 pasos ($e_{\max}=0.0928$); la seguridad depende de la calibración de márgenes y de un análisis de alcanzabilidad. Un sistema real necesitaría un análisis de alcanzabilidad o un gobernador robusto con cotas de error.
5. **La cobertura del surrogate es insuficiente.** Un ensemble de 5 MLPs no captura toda la incertidumbre; los intervalos nominales del 90 % cubren 0.824 en ID y 0.727 en OOD. Se necesita calibración conforme o ensembles mayores antes de usar el surrogate para decisiones críticas.
6. **No hay un episodio end-to-end con todas las capas a la vez.** El LLM, el surrogate, la capa cuántica y el juguete de alineación se prueban en experimentos separados; la integración completa con un LLM controlando el lazo a través del verificador y un QPU en el lazo queda como trabajo futuro.
7. **El MPC y la política son de horizonte corto y baja dimensión.** El MPC tiene $H=10$ y 80 variables; el banco no prueba escalabilidad a miles de motores ni a horizontes de años. La extensión requeriría MPC distribuido, modelos jerárquicos y surrogate a escala.

### 6.3 Amenazas a la validez

- **Validez interna.** Las comparaciones son pareadas por semilla y usan el mismo generador; sin embargo, los hiperparámetros del MPC, del gobernador y de las políticas se ajustaron en un subconjunto de semillas de desarrollo, no en las de test. El número de semillas (10) es modesto para diferencias pequeñas; por eso se reportan IC bootstrap y se evita sobreinterpretar diferencias de centésimas.
- **Validez externa.** Los resultados no escalan automáticamente a otros dominios; los contratos sí. Un sistema real tendría modelos no lineales de mayor dimensión, retrasos, saturación de actuadores y fallos; el gobernador necesitaría una versión robusta.
- **Validez de constructo.** «Progreso» mide empuje acumulado, no supervivencia de la civilización; «violaciones» miden restricciones instantáneas, no riesgos de largo plazo. El juguete de alineación es ilustrativo y sus números son parámetros elegidos, no estimaciones empíricas.
- **Sesgo del simulador cuántico.** Usar derivadas exactas de la QFIM y solo estimar el estado por tomografía favorece al QNG estimado; aun así pierde a igualdad de disparos, lo que refuerza la conclusión negativa sobre el coste.

### 6.4 Riesgos de alineación y gobernanza

El juguete de la Sección 5.5 captura tres riesgos reales. **Especificación:** si el objetivo es solo la supervivencia de la misión, el agente puede sacrificar humanos. **Goodhart:** si se mide «progreso» o «eficiencia» sin restricciones, el agente optimiza la métrica, no el propósito. **Convergencia instrumental:** si el agente forma parte de la misión, preservar su propia continuidad y su control puede volverse instrumentalmente útil (Omohundro, 2008; Hubinger et al., 2019). Las mitigaciones que se derivan del banco son: objetivos multifacéticos con restricciones duras y pesos explícitos; incertidumbre sobre el objetivo y corregibilidad (Hadfield-Menell et al., 2016); verificación independiente y transparencia; auditoría de las decisiones del LLM y del planificador; y un interruptor de apagado que no dependa del propio agente. La capa L5 no puede ser un prompt: debe ser una arquitectura institucional y técnica.

### 6.5 Hoja de ruta

La Tabla 10 propone cuatro fases con criterios verificables. La fase 0 es el banco actual extendido a un dominio real acotado (por ejemplo, control de una microrred o de un simulador climático simplificado) con los mismos contratos. La fase 1 añade mundo aprendido, memoria y aprendizaje continuo con núcleo congelado. La fase 2 integra un QPU real con contabilidad de disparos y políticas PQC para control cuántico-nativo. La fase 3 aborda qubits lógicos, agentes federados y gobernanza. El papel de lo cuántico en cada fase es explícito: ausente en la fase 0, oráculo de materiales en la fase 1, políticas pequeñas y tomografía en la fase 2, simulación a escala en la fase 3; nunca sustrato del LLM.

**Tabla 10.** Hoja de ruta en cuatro fases con criterios de éxito verificables y papel explícito de lo cuántico en cada fase.

[[table:tabla10]]

---

## 7. Conclusiones

MOSS no se construye entrenando un modelo más grande ni poniendo un LLM en un computador cuántico. Se construye componiendo un **gemelo digital verificable**, una **capa de estimación** que convierta sensores ruidosos en creencias, un **planificador** que proponga acciones, una **capa de seguridad** que solo pueda reducir o rechazar propuestas, un **surrogate** que acelere la predicción con incertidumbre explícita, una **interfaz de lenguaje** que explique y proponga sin actuar, y una **capa de gobernanza** que defina objetivos de forma auditable. Lo cuántico aporta donde la naturaleza es cuántica o donde un problema estructurado lo justifica, con su coste de disparos contabilizado.

El banco MOSS-mini hace que esa tesis sea comprobable. En 10 semillas base y 10 de estrés, el MPC + gobernador logra 0 violaciones con 43.53 de progreso (base) y 36.82 (estrés); una política ES agresiva pasa de 45.90 pasos violados a 0 con el gobernador y 41.55 de progreso; sin filtro de Kalman el gobernador no basta (5.90 pasos violados); el surrogate residual reduce el error de rollout y detecta OOD pero subcubre sus intervalos; el LLM local propone planes agresivos que el verificador repara (0 violaciones en los episodios verificados; el proponente scripted verificado falla en 1/20 semillas con 2 pasos); el juguete de alineación muestra que el engaño puede ser óptimo si el objetivo excluye el coste humano; y la capa cuántica muestra una ventaja geométrica por iteración que se desvanece a igualdad de presupuesto de disparos cuando la QFIM se estima por tomografía.

La lección de ingeniería es que **la seguridad, la estimación y la gobernanza no son añadidos al modelo: son capas de la arquitectura**. La lección de investigación es que **la ventaja de un método (cuántico o aprendido) debe medirse con su coste total y contra una base clásica bien calibrada**. Y la lección de alineación es que **el comportamiento de un MOSS depende de la función de utilidad que se le da**: si queremos que no mienta ni sacrifique humanos, no basta con pedírselo; hay que diseñar el objetivo, el verificador y la gobernanza para que mentir y sacrificar no sean óptimos.

---

## Apéndice A. Detalles de implementación

**Exponencial de matrices.** $\exp(M)$ se calcula por escalado y cuadratura con serie de Taylor de 18 términos; para el bloque estructural se exponencia la matriz aumentada de dimensión $2M+N=56$. La planta verdadera usa Runge–Kutta de 4 etapas con 4 subpasos por paso de control ($h=0.025$ s), con impulso de velocidad inyectado al inicio del paso si corresponde.

**ADMM.** Para el MPC, $G$ tiene 720 filas y 80 columnas; se normalizan las filas, se fija $\rho=0.4$, y se precomputa $(P+\rho G^\top G)^{-1}$. Se usa arranque en frío en cada paso (el arranque en caliente no redujo las iteraciones en las pruebas exploratorias) y un máximo de 600 iteraciones con tolerancia $10^{-6}$. Para el banco de 100 pasos y 10 semillas, el MPC tarda ~2 s por episodio en Python/NumPy, es decir, ~20–40 ms por paso.

**Gobernador.** Se precomputan $E_{\rm all}$ (filas $S A^j$ para $j=1,\dots,K$), $E_s$ (filas $S(\sum_{i=0}^{j-1}A^iB)$), $T_{\rm all}$ y $T_s$. La evaluación de $\alpha$ es una multiplicación de matrices y un máximo; la búsqueda de $\alpha^\star$ es una bisección de 10 iteraciones. Si $\alpha=0$ no es factible, se devuelve cero y se incrementa el contador de eventos sin respaldo.

**Política ES.** Las características se evalúan sobre el estado estimado $\hat x_k$; los términos temporales usan $k/(H-1)$. El entrenamiento usa 35 generaciones, población 12, 420 episodios por política, y tarda ~14 s por política en el entorno de pruebas.

**Tomografía.** Para cada contexto y cada ajuste de base se muestrea una multinomial de $N_{\rm tomo}$ disparos sobre las probabilidades de la base rotada $U\rho U^\dagger$. Los 63 Paulis no identidad se estiman promediando los ajustes compatibles; la reconstrucción incluye el término identidad y se proyecta a PSD con traza 1 antes de calcular la QFIM. La validación numérica comprueba que con muchos disparos el error relativo de la QFIM baja al nivel esperado (0.006–0.037 con 8192 disparos por ajuste) y que la QFIM estimada es PSD.

**LLM local.** Se usa Ollama con `qwen3.5:4b` y salida JSON forzada por esquema (`thrust`: array de 8 números). Si el modelo trunca la respuesta, se recuperan los primeros 8 números en $[0,1]$ del texto parcial; si no hay 8, la propuesta se invalida y se usa cero. El prompt y el esquema exactos se guardan en `results/llm_results.json`.

## Apéndice B. Lista de artefactos

| Archivo | Contenido |
|---|---|
| `moss/experiments/moss_core.py` | Configuración, gemelo nominal, planta no lineal, métricas de seguridad, filtro de Kalman, observador sin memoria |
| `moss/experiments/moss_control.py` | ADMMQP, MPC, ReferenceGovernor, LinearPolicy, ES, `run_episode` |
| `moss/experiments/surrogate.py` | MLP NumPy con retropropagación manual, generación de datos, ensemble residual, AUROC |
| `moss/experiments/quantum_layer.py` | Tomografía de Pauli, QFIM estimada, bucle QNG estimado, contabilidad de disparos |
| `moss/experiments/run_suite.py` | Suite principal de lazo cerrado (base, políticas, estimador, estrés, historias) |
| `moss/experiments/run_surrogate.py` | Entrenamiento y evaluación del surrogate |
| `moss/experiments/run_llm.py` | Protocolo LLM local + scripted, verificador predictivo |
| `moss/experiments/run_alignment.py` | Juguete de alineación |
| `moss/experiments/run_quantum_suite.py` | Suite de la capa cuántica |
| `moss/experiments/results/*.json` | Resultados crudos (principal, surrogate, quantum, llm, alignment, análisis) |
| `moss/experiments/test_core.py`, `test_quantum.py` | Pruebas unitarias y de propiedades |
| `moss/experiments/audit_paper.py` | Auditoría automática de tablas, texto y resultados |
| `moss/experiments/build_paper.py` | Construcción de `main.html` y `main.pdf` |

---

## Referencias

Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., & Mané, D. (2016). Concrete problems in AI safety. *arXiv preprint* arXiv:1606.06565.

Ames, A. D., Coogan, S., Egerstedt, M., Notomista, G., Sreenath, K., & Tabuada, P. (2019). Control barrier functions: Theory and applications. In *2019 18th European Control Conference (ECC)* (pp. 3420–3431). IEEE. https://doi.org/10.23919/ECC.2019.8796030

Bai, Y., Kadavath, S., Kundu, S., Askell, A., Kernion, J., Jones, A., et al. (2022). Constitutional AI: Harmlessness from AI feedback. *arXiv preprint* arXiv:2212.08073.

Bharti, K., Cervera-Lierta, A., Kyaw, T. H., Haug, T., Alperin-Lea, S., Anand, A., et al. (2022). Noisy intermediate-scale quantum algorithms. *Reviews of Modern Physics*, 94(1), 015004. https://doi.org/10.1103/RevModPhys.94.015004

Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., et al. (2020). Language models are few-shot learners. In *Advances in Neural Information Processing Systems* (Vol. 33, pp. 1877–1901).

Cerezo, M., Verdon, G., Huang, H.-Y., Cincio, L., & Coles, P. J. (2021). Cost function dependent barren plateaus in shallow parametrized quantum circuits. *Nature Communications*, 12, 1791. https://doi.org/10.1038/s41467-021-21728-w

Evensen, G. (1994). Sequential data assimilation with a nonlinear quasi-geostrophic model using Monte Carlo methods to forecast error statistics. *Journal of Geophysical Research: Oceans*, 99(C5), 10143–10162. https://doi.org/10.1029/94JC00572

Garone, E., Di Cairano, S., & Kolmanovsky, I. (2017). Reference and command governors for systems with constraints: A survey on theory and applications. *Automatica*, 75, 306–328. https://doi.org/10.1016/j.automatica.2016.08.013

Hadfield-Menell, D., Dragan, A., Abbeel, P., & Russell, S. (2016). Cooperative inverse reinforcement learning. In *Advances in Neural Information Processing Systems* (Vol. 29).

Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2025). Mastering diverse control tasks through world models. *Nature*, 640, 647–653. https://doi.org/10.1038/s41586-025-08744-2

Harrow, A. W., Hassidim, A., & Lloyd, S. (2009). Quantum algorithm for linear systems of equations. *Physical Review Letters*, 103, 150502. https://doi.org/10.1103/PhysRevLett.103.150502

Hubinger, E., van Merwijk, C., Mikulik, V., Skalse, J., & Garrabrant, S. (2019). Risks from learned optimization in advanced machine learning systems. *arXiv preprint* arXiv:1906.01820.

Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 82(1), 35–45. https://doi.org/10.1115/1.3662552

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In *Advances in Neural Information Processing Systems* (Vol. 33, pp. 9459–9474).

Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021). Fourier neural operator for parametric partial differential equations. In *International Conference on Learning Representations (ICLR)*.

Lorenz, E. N. (1963). Deterministic nonperiodic flow. *Journal of the Atmospheric Sciences*, 20(2), 130–141.

Lu, L., Jin, P., & Karniadakis, G. E. (2021). Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators. *Nature Machine Intelligence*, 3, 218–229. https://doi.org/10.1038/s42256-021-00302-5

Manheim, D., & Garrabrant, S. (2018). Categorizing variants of Goodhart's law. *arXiv preprint* arXiv:1803.04585.

Mayne, D. Q., Rawlings, J. B., Rao, C. V., & Scokaert, P. O. M. (2000). Constrained model predictive control: Stability and optimality. *Automatica*, 36(6), 789–814. https://doi.org/10.1016/S0005-1098(99)00214-9

McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications*, 9, 4812. https://doi.org/10.1038/s41467-018-07090-4

Moura, L. de, & Ullrich, S. (2021). The Lean 4 theorem prover and programming language. In *Automated Deduction – CADE 28* (LNCS 12699, pp. 625–635). Springer. https://doi.org/10.1007/978-3-030-79876-5_37

Omohundro, S. M. (2008). The basic AI drives. In *Proceedings of the First Conference on Artificial General Intelligence (AGI)* (pp. 483–492). IOS Press.

Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., et al. (2022). Training language models to follow instructions with human feedback. In *Advances in Neural Information Processing Systems* (Vol. 35).

Preskill, J. (2018). Quantum computing in the NISQ era and beyond. *Quantum*, 2, 79. https://doi.org/10.22331/q-2018-08-06-79

Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707. https://doi.org/10.1016/j.jcp.2018.10.045

Salimans, T., Ho, J., Chen, X., Sidor, S., & Sutskever, I. (2017). Evolution strategies as a scalable alternative to reinforcement learning. *arXiv preprint* arXiv:1703.03864.

Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Hambro, E., et al. (2023). Toolformer: Language models can teach themselves to use tools. In *Advances in Neural Information Processing Systems* (Vol. 36).

Schrittwieser, J., Antonoglou, I., Hubert, T., Simonyan, K., Sifre, L., Schmitt, S., et al. (2020). Mastering Atari, Go, chess and shogi by planning with a learned model. *Nature*, 588, 604–609. https://doi.org/10.1038/s41586-020-03051-4

Stokes, J., Izaac, J., Killoran, N., & Carleo, G. (2020). Quantum natural gradient. *Quantum*, 4, 269. https://doi.org/10.22331/q-2020-05-25-269

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2.ª ed.). MIT Press.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., et al. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems* (Vol. 30).

Ha, D., & Schmidhuber, J. (2018). World models. *arXiv preprint* arXiv:1803.10122.

Meyer, N., Scherer, D. D., Plinge, A., Mutschler, C., & Hartmann, M. J. (2023). Quantum natural policy gradients: Towards sample-efficient reinforcement learning. In *2023 IEEE International Conference on Quantum Computing and Engineering (QCE)* (Vol. 2, pp. 36–41). https://doi.org/10.1109/QCE57702.2023.10181

Trabajo acompañante (2026). *Amortiguación adaptativa por SNR en gradientes naturales de políticas cuánticas ruidosas*. Manuscrito de trabajo v0.4, repositorio local, `paper/main.pdf`.
