# Amortiguación adaptativa por SNR para gradientes naturales de políticas cuánticas ruidosas: un estudio en *bandits* contextuales y una cota con amortiguación acotada

**Borrador de investigación · v0.4 · 22 de diciembre de 2026**

*Documento de trabajo para discusión. No ha sido revisado por pares. Autor: **xdfkenny (Kenny Zhang)**.*

---

## Resumen

La optimización de políticas cuánticas parametrizadas (PQC) en dispositivos ruidosos combina la geometría de la información, gradientes estocásticos por disparos finitos y un compromiso entre velocidad y precisión. Este trabajo estudia, con teoría y experimentos controlados, si una regla de amortiguación adaptativa basada en la relación señal–ruido (SNR) aporta una ventaja real frente a una amortiguación fija bien calibrada. Se formula el problema en la métrica híbrida $M=F^Q+\kappa F^\pi$ y se propone **QNA-TR**, un gradiente natural cuántico con amortiguación adaptativa por SNR y una región de confianza KL/Bures opcional. Se demuestran tres resultados: (i) el paso natural es el ascenso más pronunciado por unidad de longitud de Bures/Fisher; (ii) en el caso escalar, la amortiguación óptima frente a ruido de gradiente escala como $\lambda^\star=\mu/\mathrm{SNR}^2$; y (iii) para cualquier amortiguación acotada $0\le\lambda_k\le\bar\lambda$ y paso $\eta=1/L$, bajo suavidad métrica y una condición PL local, el método converge linealmente hasta un piso de ruido $\sigma_M^2/(2\tilde\mu)$, con $\tilde\mu=\mu_{\mathrm{PL}}/(1+\bar\lambda/\mu)$ y $K$, $N_{\mathrm{sh}}$ explícitos. Esta última es una cota para gradiente natural con amortiguación acotada: no usa la regla adaptativa (14) y se verifica en una cuadrática controlada. En un *bandit* de discriminación de fases cuánticas con 3 qubits se realizan 1.755 ejecuciones: 490 iniciales y 1.265 adicionales (rejilla densa de $\lambda$ fijo, 10 semillas, baselines de FIM clásica, QNG con región de confianza, *schedules* de paso y cambio de recompensa). Los resultados muestran que: (a) el estimador de SNR por mitades usado inicialmente tiene un piso de ruido $\approx1$ y sesga la regla hacia una amortiguación excesiva ($\lambda_{\mathrm{rel}}\approx0.2$ con disparos); (b) un $\lambda$ fijo pequeño ($\approx0.001$–$0.02$) con una sola configuración iguala o supera a QNA-TR en $\mathrm{AUC}_{25}$ y $J$ final en todos los regímenes principales, y una variante con SNR insesgado (QNA-v2) corrige la brecha pero no supera al $\lambda$ fijo; (c) la región de confianza no se activa y ni el QNG con TR ni los *schedules* mejoran sustancialmente al QNG fijo; (d) la FIM clásica es competitiva en $J$ final y más lenta al inicio; y (e) el cambio de recompensa se recupera igual de rápido con $\lambda$ fijo pequeño ($\approx14.4$ pasos) que con QNA-TR ($14.2$). El resultado principal es, por tanto, una evaluación crítica y reproducible: en este banco, la amortiguación adaptativa por SNR no demuestra ventaja frente a una amortiguación fija calibrada. Se discuten los límites de esta conclusión y las direcciones futuras. El código, los datos y las figuras son reproducibles y están incluidos.

**Palabras clave:** agentes cuánticos, aprendizaje por refuerzo cuántico, gradiente natural cuántico, información cuántica de Fisher, optimización estocástica, amortiguación adaptativa, región de confianza, ruido cuántico, NISQ.

---

## 1. Introducción

Los dispositivos cuánticos de escala intermedia y ruidosa (NISQ) han impulsado una familia de algoritmos híbridos en los que un circuito cuántico parametrizado (PQC) es entrenado por un optimizador clásico (Preskill, 2018; Cerezo et al., 2021a; Bharti et al., 2022). Una de sus aplicaciones más prometedoras es el aprendizaje por refuerzo cuántico (QRL): el agente representa su política mediante un PQC y aprende a partir de recompensas mediante actualizaciones clásicas (Dunjko et al., 2016; Meyer et al., 2024a; Kaldari et al., 2025). Estas políticas cuánticas han demostrado ser competitivas en *bandits* contextuales y tareas de control con pocos parámetros (Jerbi et al., 2021; Sequeira et al., 2023), y pueden entrenarse en hardware real (Meyer et al., 2023).

Sin embargo, optimizar un agente cuántico no es simplemente aplicar un optimizador clásico a un circuito. En primer lugar, el objetivo es una recompensa esperada sobre trayectorias, no una fidelidad de estado; la métrica natural del estado cuántico (la información cuántica de Fisher, QFIM) no coincide necesariamente con la métrica de la política (la información de Fisher clásica de las acciones). En segundo lugar, el gradiente se estima con un número finito de disparos y, en hardware real, con ruido de compuertas y de lectura. En tercer lugar, la QFIM puede ser singular o estar muy mal condicionada, y los gradientes pueden concentrarse exponencialmente alrededor de cero en *barren plateaus* inducidas por la inicialización, por el observable o por el ruido (McClean et al., 2018; Cerezo et al., 2021b; Wang et al., 2021). En cuarto lugar, la estimación de la QFIM tiene un coste en preparaciones de circuito que debe considerarse frente al número de iteraciones.

El gradiente natural cuántico (QNG) de Stokes et al. (2020) sustituye la métrica euclídea por la métrica de Fubini–Study, lo que acelera la optimización de circuitos variacionales. Meyer et al. (2023) extendieron esta idea al aprendizaje por refuerzo con su *quantum natural policy gradient* (QNPG), usando una aproximación diagonal o por bloques de la QFIM y una regresión ridge para estabilizar la inversa. Trabajos posteriores han propuesto generalizaciones a estados mezclados y circuitos ruidosos (Koczor y Benjamin, 2022), pasos adaptativos basados en un núcleo gaussiano de fidelidad (Haug y Kim, 2021), aproximaciones de Broyden con momento (Fitzek et al., 2024) y estimadores aleatorios de la información de Fisher clásica que reducen el coste de $O(P^2)$ a $O(P)$ (Kolotouros y Wallden, 2024). En optimización variacional, Atif et al. (2022) propusieron un QNG adaptativo con búsqueda de línea de Armijo y convergencia demostrada, y Alwan et al. (2026) una formulación de región de confianza del QNG amortiguado con una regla de amortiguación basada en el *gain ratio*. En aprendizaje por refuerzo clásico, TRPO (Schulman et al., 2015), Levenberg–Marquardt (Levenberg, 1944; Marquardt, 1963) y K-FAC (Martens y Grosse, 2015) son los marcos de referencia para región de confianza, amortiguación adaptativa y precondicionamiento; Giwa et al. (2026) aplican precondicionamiento de Fisher a un *policy gradient* cuántico-inspirado en canales inalámbricos. Al mismo tiempo, Sequeira et al. (2024a) mostraron que la QFIM no garantiza por sí sola un mejor rendimiento que la información de Fisher clásica en agentes con PQC: la elección de la métrica importa y no existe una dominancia universal.

Esta literatura deja una pregunta abierta: **¿aporta una regla de amortiguación adaptativa por SNR una ventaja real frente a una amortiguación fija bien calibrada en gradientes naturales de políticas cuánticas ruidosas, y qué garantías teóricas la respaldan?** El presente trabajo aborda esta pregunta con un marco teórico y un estudio empírico controlado, y llega a una conclusión mixta y en buena parte negativa que se detalla a continuación. Las contribuciones son:

1. **Formulación geométrica y cota para amortiguación acotada.** Se formula el entrenamiento de un agente cuántico como un ascenso estocástico precondicionado por la métrica $M(\theta)=F^Q(\theta)+\kappa F^\pi(\theta)$. Se demuestra que el paso natural es el ascenso máximo por unidad de longitud de Bures/Fisher (Proposición 1), que en el caso escalar la amortiguación óptima escala como $\lambda^\star=\mu/\mathrm{SNR}^2$ (Lema 2) y que, para **cualquier** amortiguación acotada $0\le\lambda_k\le\bar\lambda$ y paso $\eta=1/L$, bajo suavidad métrica y una condición PL local se obtiene convergencia lineal hasta un piso $\sigma_M^2/(2\tilde\mu)$ (Teorema 1 y Corolario 1). La cota no usa la regla adaptativa y se verifica numéricamente en una cuadrática controlada.

2. **Regla adaptativa y análisis del estimador de SNR.** Se propone QNA-TR, una regla de amortiguación $s_k[\lambda_{\min}+(\lambda_{\max}-\lambda_{\min})/(1+(\mathrm{SNR}_k/s_0)^2)]+\lambda_{\mathrm{abs}}$ con una región de confianza KL/Bures opcional. Se muestra analítica y sintéticamente que el estimador de SNR por mitades $\|\bar g\|/\sqrt{\hat\Sigma^2}$ tiene un piso de ruido $\approx1$ y comprime la SNR alta; se propone un estimador insesgado de la potencia de señal, $\max(g^{(1)\top}g^{(2)},0)/\hat\Sigma^2$ (QNA-v2), que reduce el sesgo pero tampoco supera al $\lambda$ fijo.

3. **Evaluación empírica crítica y reproducible.** Se implementa un *bandit* de discriminación de fases cuánticas con 3 qubits, ruido depolarizante y disparos finitos, y se realizan 1.755 ejecuciones en más de 20 configuraciones experimentales. La comparación incluye una rejilla densa de $\lambda$ fijo ($0.001$–$0.5$) con $\eta=1$, validación pareada a 10 semillas, FIM clásica pura, QNG con región de confianza, *schedules* coseno y exponencial, una tarea de 8 acciones, partición de paridad y un entorno no estacionario. El hallazgo central es que un $\lambda$ fijo pequeño ($\approx0.001$–$0.02$) con una sola configuración iguala o supera a QNA-TR en la mayoría de los regímenes; la región de confianza no se activa y la adaptación por SNR no muestra una ventaja consistente.

4. **Posicionamiento honesto y artefactos abiertos.** Se discute la relación con QNG adaptativo con búsqueda de línea (Atif et al., 2022), región de confianza del QNG amortiguado (Alwan et al., 2026), TRPO, Levenberg–Marquardt y K-FAC, y se liberan el simulador, los optimizadores, los datos crudos, las pruebas numéricas y una auditoría automática de 149 comprobaciones.

El resto del artículo se organiza así. La Sección 2 presenta el problema y las herramientas geométricas. La Sección 3 desarrolla el marco, el algoritmo y el análisis teórico. La Sección 4 describe el banco de pruebas, los métodos, las métricas y la suite experimental. La Sección 5 reporta los resultados: la suite inicial (Secciones 5.1–5.5), los escenarios extendidos (Sección 5.6) y la comparación justa con rejilla densa, baselines, validación a 10 semillas y sondas de seguimiento (Sección 5.7). La Sección 6 discute interpretación, validez y trabajo futuro, y la Sección 7 concluye.

---

## 2. Formulación del problema y geometría cuántica

### 2.1. Agente cuántico híbrido

Sea un agente con $n$ qubits y un PQC de $L$ capas descrito por un vector de parámetros reales $\theta\in\mathbb{R}^{P}$. Un contexto (u observación) cuántico $c$ se prepara en un estado $\rho_c$ perteneciente a una familia $\{\rho_c\}_{c\in\mathcal{C}}$ con distribución $\nu$. El agente aplica un canal cuántico parametrizado $\mathcal{E}_\theta$, que puede incluir compuertas unitarias y ruido, y mide un conjunto de proyectores $\{\Pi_a\}_{a\in\mathcal{A}}$ que satisfacen $\sum_a\Pi_a=I$. La política de Born resultante es

$$
\pi_\theta(a\mid c)=\operatorname{Tr}\!\left[\Pi_a\,\mathcal{E}_\theta(\rho_c)\right], \qquad a\in\mathcal{A}.
$$

Para un problema de horizonte $H$ con recompensas $r_t$ y factor de descuento $\gamma\in[0,1]$, el objetivo es maximizar el retorno esperado

$$
J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\!\left[\sum_{t=0}^{H-1}\gamma^t r_t\right],
$$

donde $\tau=(c_0,a_0,r_0,\dots)$ es una trayectoria. En el caso de un *bandit* contextual ($H=1$), el objetivo se reduce a

$$
J(\theta)=\mathbb{E}_{c\sim\nu}\!\left[\sum_{a\in\mathcal{A}}\pi_\theta(a\mid c)\,R(c,a)\right].
\tag{1}
$$

El gradiente de política viene dado por el teorema del gradiente de política (Williams, 1992; Sutton y Barto, 2018). Con una línea base $b(c)$ que no depende de $a$,

$$
\nabla_\theta J(\theta)=\mathbb{E}_{c\sim\nu}\,\mathbb{E}_{a\sim\pi_\theta(\cdot\mid c)}\!\left[(R(c,a)-b(c))\,\nabla_\theta\log\pi_\theta(a\mid c)\right].
\tag{2}
$$

En un dispositivo real, $\pi_\theta$ y su gradiente se estiman con $N_{\mathrm{sh}}$ disparos; para compuertas de Pauli, $\partial_\theta\pi_\theta$ puede obtenerse mediante la regla de desplazamiento de parámetros (*parameter-shift rule*) (Schuld et al., 2019). En este trabajo se usa (2) con una línea base por contexto y se modela explícitamente el ruido de muestreo.

**Observación 1 (alcance).** El marco se centra en agentes híbridos NISQ, que son los realizables a corto plazo. Los agentes plenamente cuánticos con acceso a oráculos cuánticos del entorno (por ejemplo, Xu y Aggarwal, 2025) comparten la estructura de optimización sobre $\theta$, pero tienen garantías y costes de consulta distintos; se discuten en la Sección 6.

### 2.2. Métricas: información de Fisher cuántica y de la política

La **información cuántica de Fisher** (QFIM) de una familia de estados $\rho_\theta$ se define a partir de los operadores simétricos de logaritmo (SLD) $L_i$, que satisfacen

$$
\partial_i\rho_\theta=\tfrac12\left(L_i\rho_\theta+\rho_\theta L_i\right), \qquad
F^Q_{ij}(\theta)=\tfrac12\operatorname{Tr}\!\left(\rho_\theta\{L_i,L_j\}\right).
\tag{3}
$$

En la base propia $\rho_\theta=\sum_a\lambda_a|a\rangle\langle a|$, la QFIM toma la forma

$$
F^Q_{ij}(\theta)=\sum_{a,b:\,\lambda_a+\lambda_b>0}\frac{2\,\mathrm{Re}\!\left(\langle a|\partial_i\rho_\theta|b\rangle\langle b|\partial_j\rho_\theta|a\rangle\right)}{\lambda_a+\lambda_b}.
\tag{4}
$$

Para un estado puro $\rho_\theta=|\psi_\theta\rangle\langle\psi_\theta|$, (4) se reduce a

$$
F^Q_{ij}(\theta)=4\,\mathrm{Re}\!\left(\langle\partial_i\psi_\theta|\partial_j\psi_\theta\rangle-\langle\partial_i\psi_\theta|\psi_\theta\rangle\langle\psi_\theta|\partial_j\psi_\theta\rangle\right),
\tag{5}
$$

que es cuatro veces la métrica de Fubini–Study $g_{ij}$ usada por Stokes et al. (2020). Esta normalización coincide con la de Haug y Kim (2021) y garantiza que la fidelidad infinitesimal sea $|\langle\psi_\theta|\psi_{\theta+d}\rangle|^2=1-\frac14 d^\top F^Q d+O(\|d\|^3)$.

La **información de Fisher clásica de la política** es

$$
F^\pi_{ij}(\theta)=\mathbb{E}_{c\sim\nu}\!\left[\sum_{a\in\mathcal{A}}\pi_\theta(a\mid c)\,\partial_i\log\pi_\theta(a\mid c)\,\partial_j\log\pi_\theta(a\mid c)\right].
\tag{6}
$$

La QFIM describe la sensibilidad del estado cuántico; $F^\pi$ describe la sensibilidad de la distribución de acciones que realmente se muestrea. En general $F^\pi\preceq F^Q$ por la desigualdad de procesamiento de datos cuando la medición es de Born sobre el estado puro; la desigualdad puede ser estricta si la medición es de baja localidad o si hay ruido. Por ello se considera la métrica híbrida

$$
M(\theta)=F^Q(\theta)+\kappa\,F^\pi(\theta),\qquad \kappa\ge 0.
\tag{7}
$$

El parámetro $\kappa$ interpola entre la geometría puramente cuántica ($\kappa=0$) y una métrica que pondera la geometría de la política. En los experimentos principales se usa $\kappa=0$; la Sección 5.5 reporta una ablación con $\kappa=0.5$.

### 2.3. Dos lemas geométricos

**Lema 1 (Bures, fidelidad y KL).** Sea $\rho_\theta$ diferenciable y $d\in\mathbb{R}^{P}$ con $\|d\|$ pequeño. Entonces

$$
D_B(\rho_\theta,\rho_{\theta+d})=\tfrac12\sqrt{d^\top F^Q(\theta)\,d}+O(\|d\|^2),
\tag{8}
$$

donde $D_B(\rho,\sigma)=\sqrt{2-2\sqrt{\mathcal{F}(\rho,\sigma)}}$ es la distancia de Bures y $\mathcal{F}$ es la fidelidad. Si $\rho_\theta$ es puro,

$$
1-\mathcal{F}(\rho_\theta,\rho_{\theta+d})=\tfrac14\,d^\top F^Q(\theta)\,d+O(\|d\|^3).
\tag{9}
$$

Análogamente, para la política,

$$
\mathrm{KL}\!\left(\pi_\theta\,\|\,\pi_{\theta+d}\right)=\tfrac12\,d^\top F^\pi(\theta)\,d+O(\|d\|^3).
\tag{10}
$$

La forma gaussiana (9) aparece en Haug y Kim (2021); la generalización a estados mezclados se sigue de la expansión de la fidelidad de Bures (Koczor y Benjamin, 2022). El resto de (8) es $O(\|d\|^2)$ (no $O(\|d\|^3)$), como comprueba `test_simulator.py`; el de (9) y (10) es $O(\|d\|^3)$.

**Proposición 1 (ascenso más pronunciado en una métrica).** Sea $M\succ0$ y $g\in\mathbb{R}^{P}$. Entonces

$$
d^\star=\arg\max_{d\in\mathbb{R}^P}\left\{g^\top d:\; d^\top M d\le 1\right\}=\frac{M^{-1}g}{\sqrt{g^\top M^{-1}g}}.
\tag{11}
$$

*Prueba.* El problema es convexo y la restricción es activa si $g\neq0$. La condición de Lagrange $\nabla_d[g^\top d-\tfrac{\alpha}{2}(d^\top M d-1)]=0$ da $d=\alpha^{-1}M^{-1}g$; imponiendo $d^\top M d=1$ se obtiene $\alpha=\sqrt{g^\top M^{-1}g}$. $\square$

La proposición dice que el gradiente natural es la dirección de ascenso que produce el mayor incremento de $J$ por unidad de longitud en la métrica $M$. Con amortiguación $\lambda I$ se optimiza la misma cantidad en la métrica aumentada $M+\lambda I$; equivalentemente, se resuelve $(M+\lambda I)d=g$.

### 2.4. El problema de optimización estocástica

En la práctica no se dispone de $g(\theta)=\nabla J(\theta)$ sino de un estimador $\hat g(\theta)$ con $\mathbb{E}[\hat g(\theta)]=g(\theta)$ y covarianza finita. Tampoco se dispone de $F^Q$ exacta a gran escala. El gradiente natural clásico (Amari, 1998; Kakade, 2001) resuelve el problema análogo usando la información de Fisher de la política; aquí se combina con la geometría cuántica. El problema que se aborda es:

$$
\theta_{k+1}=\theta_k+\eta_k\,d_k,\qquad d_k=\left(M(\theta_k)+\lambda_k I\right)^{-1}\hat g_k,
\tag{12}
$$

donde $\hat g_k$, $\lambda_k$ y $\eta_k$ deben elegirse de forma que (a) se explote la geometría para acelerar la convergencia, (b) se controle la varianza inducida por el ruido de disparos y de hardware, y (c) se mantenga un cambio de política localizado que preserve la validez del modelo cuadrático. Las secciones siguientes proponen una regla concreta y la analizan.

---

## 3. Marco propuesto: QNA-TR

### 3.1. Idea general

QNA-TR combina tres ingredientes en un bucle clásico exterior (Figura 1):

1. **Dirección geométrica:** $d_k=(M_k+\lambda_k I)^{-1}\hat g_k$, que es un paso natural amortiguado en la métrica (7).
2. **Amortiguación adaptativa:** $\lambda_k$ se ajusta según la SNR del gradiente estimado; cuando la señal domina sobre el ruido, $\lambda_k$ se acerca al piso $\lambda_{\min}$ y el método se comporta como QNG; cuando el ruido domina, $\lambda_k$ crece hacia $\lambda_{\max}$ y contrae las direcciones mal determinadas.
3. **Región de confianza:** $\eta_k$ se elige para que el cambio de política local, medido por KL y por la infidelidad de Fubini–Study, no supere radios $\varepsilon_{\mathrm{TR}}$ y $\delta_{\mathrm{FS}}$; si es necesario, se aplica retroceso (*backtracking*).

[[fig:figures/fig_framework.png|**Figura 1.** Arquitectura del marco QNA-TR. El agente cuántico prepara un estado a partir del contexto, aplica el PQC ruidoso, mide y obtiene una recompensa. El optimizador clásico recibe el retorno estimado, el gradiente y la geometría (QFIM y, opcionalmente, información de Fisher de la política), estima la SNR y la amortiguación adaptativa, calcula la dirección natural y aplica un paso limitado por una región de confianza.]]

### 3.2. Algoritmo

**Algoritmo 1: QNA-TR (una iteración)**

**Entrada:** parámetros $\theta_k$; hiperparámetros $\kappa\ge0$, $\lambda_{\min}\le\lambda_{\max}$, $s_0>0$, $\eta_{\max}>0$, $\varepsilon_{\mathrm{TR}},\delta_{\mathrm{FS}}>0$, $\rho_{\mathrm{bt}}=1.25$; presupuesto de disparos $N_{\mathrm{sh}}$; número de retrocesos $B_{\max}$.

1. **Muestrear y estimar.** Recolectar $N_{\mathrm{sh}}$ disparos (por contexto o por lote de trayectorias) y estimar el gradiente $\hat g_k$. Dividir los disparos en dos mitades independientes y calcular $\hat g_k^{(1)},\hat g_k^{(2)}$; definir $\bar g_k=\frac12(\hat g_k^{(1)}+\hat g_k^{(2)})$ y
   $$
   \hat\Sigma_k^2=\tfrac14\left\|\hat g_k^{(1)}-\hat g_k^{(2)}\right\|^2,\qquad
   \mathrm{SNR}_k^{\mathrm{ratio}}=\frac{\|\bar g_k\|}{\sqrt{\hat\Sigma_k^2}+\epsilon}.
   \tag{13}
   $$
   El estimador (13) es el usado en la suite inicial (QNA-TR *legacy*). Como el numerador es $\|\bar g_k\|$ y no $\|g_k\|$, tiene un piso de ruido $\approx1$ cuando $g_k=0$ (Sección 5.7.1). Se considera también el estimador con potencia de señal insesgada
   $$
   \widehat{\|g_k\|^2}=\max\!\left(g_k^{(1)\top}g_k^{(2)},\,0\right),\qquad
   \mathrm{SNR}_k^{\mathrm{deb}}=\frac{\sqrt{\widehat{\|g_k\|^2}}}{\sqrt{\hat\Sigma_k^2}+\epsilon},
   \tag{13b}
   $$
   porque $\mathbb{E}[g_k^{(1)\top}g_k^{(2)}]=\|g_k\|^2$ para mitades independientes. La variante QNA-v2 usa (13b).
2. **Construir la métrica.** Calcular $F^Q(\theta_k)$ (o su aproximación) y, si $\kappa>0$, $F^\pi(\theta_k)$ a partir de las probabilidades de acción. Formar $M_k=F^Q(\theta_k)+\kappa F^\pi(\theta_k)$ y $s_k=\max\{\operatorname{Tr}(M_k)/P,\,s_{\min}\}$.
3. **Amortiguación adaptativa.**
   $$
   \lambda_k=s_k\left[\lambda_{\min}+\frac{\lambda_{\max}-\lambda_{\min}}{1+(\mathrm{SNR}_k/s_0)^2}\right]+\lambda_{\mathrm{abs}}.
   \tag{14}
   $$
4. **Dirección natural.** Resolver $(M_k+\lambda_k I)\,d_k=\bar g_k$ mediante Cholesky (con $O(P^3)$ operaciones clásicas).
5. **Región de confianza.** Calcular
   $$
   \eta_k^{\mathrm{TR}}=\min\left\{\eta_{\max},\;
   \sqrt{\frac{2\varepsilon_{\mathrm{TR}}}{d_k^\top F^\pi_k d_k+\epsilon}},\;
   2\sqrt{\frac{\delta_{\mathrm{FS}}}{d_k^\top F^Q_k d_k+\epsilon}}\right\},
   \tag{15}
   $$
   y fijar $\eta_k=\eta_k^{\mathrm{TR}}$. Opcionalmente, imponer $\|\eta_k d_k\|_{M_k}\le R$ para mantener la región de validez del análisis.
6. **Retroceso y actualización.** Evaluar la política candidata $\pi_{\theta_k+\eta_k d_k}$ (con pocos disparos o de forma exacta en simulación). Mientras $\mathrm{KL}(\pi_{\theta_k}\|\pi_{\theta_k+\eta_k d_k})>\rho_{\mathrm{bt}}\,\varepsilon_{\mathrm{TR}}$ y no se alcance $B_{\max}$, reducir $\eta_k\leftarrow\eta_k/2$. Actualizar $\theta_{k+1}=\theta_k+\eta_k d_k$.

**Salida:** $\theta_{k+1}$ y diagnósticos $(\lambda_k,\eta_k,\mathrm{SNR}_k,\mathrm{KL}_k)$.

En (15), el primer término acota el cambio de política predicho por la aproximación cuadrática de KL, $\mathrm{KL}\approx\frac12\eta^2d^\top F^\pi d$; el segundo acota la infidelidad de Fubini–Study, $1-\mathcal{F}\approx\frac14\eta^2d^\top F^Q d$. Cuando $d^\top F^\pi d$ o $d^\top F^Q d$ son nulos, el cociente se hace grande y el límite efectivo es $\eta_{\max}$. En la implementación, $\epsilon=10^{-12}$ y el retroceso solo se activa si la KL empírica supera $1.25\,\varepsilon_{\mathrm{TR}}$.

**Coste computacional.** El coste dominante en el dispositivo cuántico es estimar $F^Q$; el método no añade un coste asintótico nuevo respecto de QNG/QNPG. En la literatura, la QFIM puede aproximarse por bloques con un coste manejable (Stokes et al., 2020; Meyer et al., 2023), estimarse con mediciones aleatorias y la información de Fisher clásica en $O(P)$ preparaciones (Kolotouros y Wallden, 2024), o actualizarse mediante Broyden en $O(P)$ evaluaciones después de la inicialización (Fitzek et al., 2024). El término $F^\pi$ puede estimarse clásicamente a partir de las mismas probabilidades y derivadas ya empleadas para el gradiente (o de los mismos circuitos desplazados), sin un conjunto adicional de circuitos en el caso ideal. La resolución del sistema lineal es $O(P^3)$ clásica, despreciable frente al coste cuántico para los tamaños actuales.

### 3.3. Justificación de la amortiguación adaptativa

La regla (14) se inspira en un problema de contracción sesgo–varianza. Considérese el caso escalar $M=\mu I$ y un estimador $\hat g=g+\varepsilon$ con $\mathbb{E}[\varepsilon]=0$ y $\mathbb{E}\|\varepsilon\|^2=\Sigma^2$. El error cuadrático medio del paso amortiguado $d(\lambda)=\hat g/(\mu+\lambda)$ respecto del paso natural ideal $d^\star=g/\mu$ es

$$
\mathrm{MSE}(\lambda)=\mathbb{E}\left\|\frac{\hat g}{\mu+\lambda}-\frac{g}{\mu}\right\|^2
=\frac{\Sigma^2+\lambda^2\|g\|^2/\mu^2}{(\mu+\lambda)^2}.
\tag{16}
$$

**Lema 2 (amortiguación óptima en el caso escalar).** Sea $\mathrm{SNR}=\|g\|/\Sigma$ y $a=\|g\|/\mu$. Entonces el minimizador de (16) es

$$
\lambda^\star=\frac{\mu}{\mathrm{SNR}^2},
\tag{17}
$$

y el error mínimo es

$$
\mathrm{MSE}(\lambda^\star)=\frac{a^2}{1+\mathrm{SNR}^2}.
\tag{18}
$$

En particular, sin amortiguación ($\lambda=0$) el error es $a^2/\mathrm{SNR}^2$; la amortiguación óptima lo reduce en un factor $\mathrm{SNR}^2/(1+\mathrm{SNR}^2)$, de modo que la mejora es marginal cuando la SNR es alta y muy significativa cuando la SNR es baja.

*Prueba.* Escribiendo $u=\lambda/\mu$ y $\mathrm{SNR}=\|g\|/\Sigma=\mu a/\Sigma$, (16) se convierte en $a^2(1/\mathrm{SNR}^2+u^2)/(1+u)^2$. Derivando respecto de $u$ e igualando a cero: $u(1+u)-(\mathrm{SNR}^{-2}+u^2)=0$, luego $u=\mathrm{SNR}^{-2}$ y $\lambda=\mu/\mathrm{SNR}^2$. Sustituyendo se obtiene (18). $\square$

La regla (14) es una versión acotada y suave de la ley (17): si $\mathrm{SNR}_k\gg s_0$, $\lambda_k\to s_k\lambda_{\min}$; si $\mathrm{SNR}_k\ll s_0$, $\lambda_k\to s_k\lambda_{\max}$. **No es exactamente la ley $\lambda^\star=\mu/\mathrm{SNR}^2$** —es una sigmoide que satura en $\lambda_{\min}$ y $\lambda_{\max}$—, de modo que la conexión con el Lema 2 es motivacional y no una equivalencia. El techo finito $\lambda_{\max}$ evita que la amortiguación diverja cuando el gradiente se acerca a cero por convergencia (no solo por ruido), pero también fija el máximo de prudencia alcanzable. El escalado por $s_k=\operatorname{Tr}(M_k)/P$ hace que la amortiguación sea aproximadamente invariante frente a la escala global de la métrica. El lema 2 no captura la anisotropía de $M$ ni la no convexidad de $J$; por eso se complementa con la región de confianza y con el análisis de descenso de la Sección 3.4.

### 3.4. Análisis de convergencia y precisión

El siguiente resultado cuantifica el descenso esperado por iteración y el efecto del ruido de estimación para **gradiente natural con amortiguación acotada**. No utiliza la regla adaptativa (14) ni demuestra una ventaja de ella; es una cota general para cualquier sucesión $0\le\lambda_k\le\bar\lambda$. Las constantes no pretenden ser ajustadas en el problema PQC; describen escalamientos y se verifican en una cuadrática controlada en la Sección 5.7.5.

**Hipótesis 1 (suavidad en la métrica y ruido).** Existen constantes $L>0$, $\mu>0$, $\bar\lambda\ge0$ y $\sigma_M^2\ge0$ tales que, para todo $k$ y todo $\Delta$ en la región de confianza $\|\Delta\|_{M_k}\le R$:

1. $M_k=F^Q(\theta_k)+\kappa F^\pi(\theta_k)\succeq \mu I$ y $0\le\lambda_k\le\bar\lambda$;
2. $J(\theta_k+\Delta)\ge J(\theta_k)+g_k^\top\Delta-\frac{L}{2}\,\Delta^\top M_k\Delta$;
3. $\mathbb{E}[\hat g_k\mid\theta_k]=g_k$ y $\mathbb{E}\big[\|\hat g_k-g_k\|_{M_k^{-1}}^2\mid\theta_k\big]\le\sigma_M^2$;
4. los pasos satisfacen $\|\Delta_k\|_{M_k}\le R$, con $\Delta_k=\eta_k d_k$, $d_k=(M_k+\lambda_k I)^{-1}\hat g_k$ y $0<\eta_k\le 1/L$.

La condición 2 es una suavidad relativa a la métrica variable $M_k$; la condición 3 es estándar para estimadores insesgados con ruido de disparos acotado. En particular, si $\mathbb{E}\|\hat g_k-g_k\|^2\le\sigma^2/N_{\mathrm{sh}}$, entonces $\sigma_M^2\le\sigma^2/(N_{\mathrm{sh}}\mu)$. La cota $\lambda_k\le\bar\lambda$ es necesaria para controlar el efecto de la amortiguación; si $\bar\lambda$ es grande, la amortiguación reduce el paso efectivo (véase el factor $1+\bar\lambda/\mu$ más abajo).

Sea $A_k=(M_k+\lambda_k I)^{-1}$. Como $M_k\succeq\mu I$ y $\lambda_k\le\bar\lambda$, se tienen las desigualdades de operadores

$$
(1+\bar\lambda/\mu)^{-1}M_k^{-1}\;\preceq\;A_k\;\preceq\;M_k^{-1}.
\tag{18b}
$$

La primera desigualdad se sigue de $M_k+\lambda_k I\preceq(1+\bar\lambda/\mu)M_k$; la segunda, de $M_k+\lambda_k I\succeq M_k$.

**Teorema 1 (descenso esperado con amortiguación).** Bajo la Hipótesis 1, si $0<\eta_k\le 1/L$, entonces

$$
\mathbb{E}[J_{k+1}\mid\theta_k]\;\ge\;J(\theta_k)+\frac{\eta_k}{2}\,\|g_k\|_{A_k}^2-\frac{L\eta_k^2}{2}\,\sigma_M^2,
\tag{19}
$$

donde $\|g\|_{A}^2=g^\top A g$. En consecuencia, tomando $\eta_k=1/L$ constante,

$$
\frac1K\sum_{k=0}^{K-1}\mathbb{E}\left[\|g_k\|_{A_k}^2\right]
\;\le\;\frac{2L\,(J^\star-J(\theta_0))}{K}+\sigma_M^2,
\tag{20}
$$

y, usando la cota inferior de (18b),

$$
\frac1K\sum_{k=0}^{K-1}\mathbb{E}\left[\|g_k\|_{M_k^{-1}}^2\right]
\;\le\;\left(1+\frac{\bar\lambda}{\mu}\right)\left[\frac{2L\,(J^\star-J(\theta_0))}{K}+\sigma_M^2\right],
\tag{20b}
$$

donde $J^\star=\sup_\theta J(\theta)$. Sin amortiguación ($\lambda_k=0$, $\bar\lambda=0$) se recupera la cota usual con $A_k=M_k^{-1}$ y sin el factor $1+\bar\lambda/\mu$.

*Prueba.* Sea $\varepsilon_k=\hat g_k-g_k$ y $\Delta_k=\eta_k A_k\hat g_k$. Por la Hipótesis 1(2), condicionando en $\theta_k$,

$$
J_{k+1}\ge J_k+\eta_k\,g_k^\top A_k\hat g_k-\frac{L\eta_k^2}{2}\,\hat g_k^\top A_k M_k A_k\hat g_k.
$$

Como $0\prec A_k\preceq M_k^{-1}$ y $A_k M_k A_k\preceq A_k$ (ya que $M_k\preceq M_k+\lambda_k I$), se tiene $\hat g_k^\top A_k M_k A_k\hat g_k\le\hat g_k^\top A_k\hat g_k$. Además $\mathbb{E}[\hat g_k\mid\theta_k]=g_k$ y $\mathbb{E}[\varepsilon_k^\top A_k\varepsilon_k\mid\theta_k]\le\mathbb{E}[\varepsilon_k^\top M_k^{-1}\varepsilon_k\mid\theta_k]\le\sigma_M^2$. Por tanto,

$$
\mathbb{E}[J_{k+1}\mid\theta_k]\ge J_k+\eta_k\,g_k^\top A_k g_k-\frac{L\eta_k^2}{2}\left(g_k^\top A_k g_k+\sigma_M^2\right).
$$

Si $\eta_k\le 1/L$, el coeficiente de $g_k^\top A_k g_k$ satisface $\eta_k(1-L\eta_k/2)\ge\eta_k/2$, lo que da (19). Sumando (19) para $k=0,\dots,K-1$ con $\eta_k=1/L$, tomando esperanza y usando $J_K\le J^\star$:

$$
\frac{1}{2L}\sum_{k=0}^{K-1}\mathbb{E}\,\|g_k\|_{A_k}^2\;\le\;J^\star-J_0+\frac{K}{2L}\sigma_M^2,
$$

que equivale a (20). Aplicando $(1+\bar\lambda/\mu)^{-1}M_k^{-1}\preceq A_k$ a cada término se obtiene (20b). $\square$

**Corolario 1 (convergencia lineal hasta un piso de ruido y precisión).** Supóngase la Hipótesis 1 con $\eta_k=1/L$, una cota uniforme $0\le\lambda_k\le\bar\lambda$ y una condición PL local en la métrica: existe $\mu_{\mathrm{PL}}>0$ tal que, para todo $\theta$ en la región visitada,

$$
J^\star-J(\theta)\;\le\;\frac{1}{2\mu_{\mathrm{PL}}}\,\|g(\theta)\|_{M(\theta)^{-1}}^2.
\tag{21}
$$

Definamos la constante PL amortiguada

$$
\tilde\mu=\frac{\mu_{\mathrm{PL}}}{1+\bar\lambda/\mu},
\tag{21b}
$$

y supóngase $\tilde\mu\le L$. Entonces

$$
\mathbb{E}\left[J^\star-J(\theta_{k+1})\right]\;\le\;\left(1-\frac{\tilde\mu}{L}\right)\mathbb{E}\left[J^\star-J(\theta_k)\right]+\frac{\sigma_M^2}{2L},
\tag{22}
$$

y por tanto

$$
\mathbb{E}\left[J^\star-J(\theta_K)\right]\;\le\;\left(1-\frac{\tilde\mu}{L}\right)^{K}\left(J^\star-J(\theta_0)\right)+\frac{\sigma_M^2}{2\tilde\mu}.
\tag{23}
$$

En particular, para cualquier $\varepsilon>0$, si

$$
K\;\ge\;\left\lceil\frac{L}{\tilde\mu}\log\frac{2(J^\star-J(\theta_0))}{\varepsilon}\right\rceil
\qquad\text{y}\qquad
\sigma_M^2\;\le\;\tilde\mu\,\varepsilon,
\tag{24}
$$

entonces $\mathbb{E}[J^\star-J(\theta_K)]\le\varepsilon$. Si además $\mathbb{E}\|\hat g-g\|^2\le\sigma^2/N_{\mathrm{sh}}$, la condición sobre el ruido se satisface cuando

$$
N_{\mathrm{sh}}\;\ge\;\frac{\sigma^2}{\mu\,\tilde\mu\,\varepsilon}
\;=\;\frac{\sigma^2\,(1+\bar\lambda/\mu)}{\mu\,\mu_{\mathrm{PL}}\,\varepsilon}.
\tag{25}
$$

Sin amortiguación ($\bar\lambda=0$) se tiene $\tilde\mu=\mu_{\mathrm{PL}}$ y se recuperan las expresiones sin el factor $1+\bar\lambda/\mu$.

*Prueba.* Partiendo de (19) con $\eta_k=1/L$, $\mathbb{E}[J_{k+1}\mid\theta_k]\ge J_k+\frac{1}{2L}\|g_k\|_{A_k}^2-\frac{\sigma_M^2}{2L}$. Por (18b) y (21),

$$
\|g_k\|_{A_k}^2\;\ge\;\frac{1}{1+\bar\lambda/\mu}\,\|g_k\|_{M_k^{-1}}^2\;\ge\;\frac{2\mu_{\mathrm{PL}}}{1+\bar\lambda/\mu}\left(J^\star-J(\theta_k)\right)=2\tilde\mu\left(J^\star-J(\theta_k)\right).
$$

Restando de $J^\star$ y tomando esperanza se obtiene (22). Iterando (22) y usando $\sum_{j=0}^{K-1}(1-\tilde\mu/L)^j\le L/\tilde\mu$ se obtiene (23). Si se cumplen (24), el primer término de (23) es a lo sumo $\varepsilon/2$ y el segundo a lo sumo $\varepsilon/2$. La cota sobre $N_{\mathrm{sh}}$ se sigue de $\sigma_M^2\le\sigma^2/(N_{\mathrm{sh}}\mu)$. $\square$

**Observaciones sobre el alcance del teorema.**

- **La cota no cubre la regla adaptativa.** El Teorema 1 y el Corolario 1 valen para cualquier $0\le\lambda_k\le\bar\lambda$ con paso $\eta=1/L$; la regla (14), que depende de la SNR estimada, no aparece en la demostración. En consecuencia, la teoría no explica ni predice el comportamiento de QNA-TR frente a un $\lambda$ fijo: es una garantía para el gradiente natural amortiguado, no para el algoritmo adaptativo. La Proposición 1 es un ejercicio de multiplicadores de Lagrange y el Lema 2 es cálculo elemental; su valor es fijar los escalamientos y el piso de ruido, no justificar la adaptación.
- La cota (23) separa dos fuentes de error: un término de optimización que decae geométricamente con tasa $1-\tilde\mu/L$ y un piso irreducible $\sigma_M^2/(2\tilde\mu)$ que solo disminuye aumentando los disparos o reduciendo la varianza del estimador. La amortiguación tiene un precio explícito: reduce la tasa efectiva de $\mu_{\mathrm{PL}}$ a $\tilde\mu=\mu_{\mathrm{PL}}/(1+\bar\lambda/\mu)$ y eleva el piso en el mismo factor $1+\bar\lambda/\mu$. La cota (25) hace explícito el coste de precisión: reducir $\varepsilon$ a la mitad exige duplicar $N_{\mathrm{sh}}$ (o mejorar $\sigma^2$, la geometría o la amortiguación).
- La condición PL (21) es fuerte y no se cumple globalmente en paisajes no convexos. El resultado debe leerse como una garantía local en la región donde el método converge, no como una garantía de optimalidad global. Los experimentos de la Sección 5 muestran precisamente la aparición de mesetas subóptimas.
- La Hipótesis 1(1) exige $\mu>0$. En presencia de *barren plateaus* o de ruido inductivo de mesetas, los gradientes y la curvatura pueden volverse exponencialmente pequeños (McClean et al., 2018; Wang et al., 2021; Sequeira et al., 2024b); en ese régimen $\mu$ y $\mu_{\mathrm{PL}}$ son exponencialmente pequeños y QNA-TR no puede crear información donde no la hay. El método es un complemento de un buen diseño de ansatz, codificación y observable, no un sustituto.
- La región de confianza (15) no aparece explícitamente en (19), pero es la que justifica que la desigualdad de suavidad sea válida para el paso realizado. En los experimentos principales los radios son holgados y la región de confianza rara vez se activa; su papel es actuar como salvaguarda frente a pasos excesivos cuando la curvatura local cambia o el gradiente es anómalamente grande.
- El Corolario 1 se refiere a la variante con paso fijo $\eta_k=1/L$, no a la regla práctica (15) con $\eta_{\max}=1$ que usan los experimentos. Las cotas no certifican cuantitativamente los resultados empíricos ni estiman $L,\mu,\mu_{\mathrm{PL}},\sigma_M^2$ en el problema PQC; su comprobación numérica se limita a la cuadrática controlada de la Sección 5.7.5.

### 3.5. Relación con trabajos previos

La siguiente tabla resume el posicionamiento respecto de los trabajos previos.

| Trabajo | Métrica / dirección | Manejo del ruido y la amortiguación | Objetivo |
|---|---|---|---|
| Stokes et al. (2020) | QNG con QGT de Fubini–Study; aproximación diagonal/bloques | Regularización fija; resuelve sistema lineal | Optimización variacional (VQE, etc.) |
| Meyer et al. (2023) | QNPG con QFIM aproximada y regresión ridge | $\xi$ fijo; gradiente por *parameter-shift* | Políticas cuánticas en *bandits* |
| Koczor y Benjamin (2022) | QNG para estados mezclados (QFI de SLD) | Canales CPTP y ruido no unitario | Circuitos ruidosos |
| Haug y Kim (2021) | QNG generalizado $F^{-\beta}\nabla K$ | Tasa de aprendizaje adaptativa basada en fidelidad | Preparación de estados |
| Fitzek et al. (2024) | qBang: Broyden + momento | Aproximación incremental de la QFIM | Optimización variacional |
| Kolotouros y Wallden (2024) | Random NG: FIM clásica con mediciones aleatorias | Menor coste de estimación ($O(P)$) | Optimización variacional |
| Atif et al. (2022) | QNG adaptativo con búsqueda de línea de Armijo | Tamaño de paso adaptativo por retroceso | VQAs ruidosos |
| Alwan et al. (2026) | QNG amortiguado con región de confianza | Tikhonov + regla de amortiguación por *gain ratio* | VQAs |
| Schulman et al. (2015) | Gradiente de política con región de confianza KL (TRPO) | Paso acotado por KL | RL clásico |
| Levenberg (1944); Marquardt (1963) | Gauss–Newton amortiguado | Amortiguación adaptativa | Mínimos cuadrados no lineales |
| Martens y Grosse (2015) | K-FAC: aproximación Kronecker de la FIM | Precondicionamiento por bloques | Redes neuronales |
| Giwa et al. (2026) | QPPG: *policy gradient* precondicionado por Fisher (cuántico-inspirado) | Regularización de Tikhonov | Adaptación de enlace inalámbrico |
| Sequeira et al. (2024a) | Compara QFIM vs FIM clásica con desigualdades de Löwner | Muestra que la QFIM no domina siempre | Políticas cuánticas |
| Xu y Aggarwal (2025) | QNPG con oráculo cuántico del MDP | Estimación determinista truncada | Complejidad de muestra |
| **Este trabajo** | **QNA-TR: $F^Q+\kappa F^\pi$, amortiguación por SNR; región de confianza KL/Bures opcional** | **Se compara $\lambda_k$ adaptativa con una rejilla densa de $\lambda$ fijo, TR, *schedules* y FIM clásica** | **Estudio crítico en *bandits* contextuales; conclusión mixta/negativa** |

El posicionamiento frente a Atif et al. (2022) y Alwan et al. (2026) es importante: ambos estudian ya mecanismos adaptativos de tamaño de paso o de amortiguación con región de confianza para QNG. Nuestra contribución es más modesta y en buena parte empírica: evaluamos una regla concreta de amortiguación por SNR en políticas cuánticas ruidosas, analizamos el sesgo de su estimador de SNR y la confrontamos con una rejilla densa de $\lambda$ fijo, FIM clásica, QNG con TR y *schedules*. El resultado es que la regla adaptativa no supera a un $\lambda$ fijo bien calibrado en este banco; el valor del trabajo reside en el benchmark crítico, en el análisis del estimador y en la cota de amortiguación acotada, no en una nueva garantía para el algoritmo adaptativo. La métrica híbrida $F^Q+\kappa F^\pi$ es opcional; el resultado de Sequeira et al. (2024a) aconseja no asumir que $\kappa>0$ sea siempre mejor, y nuestros propios datos (Sección 5.5) confirman que no lo es.

---

## 4. Metodología experimental

### 4.1. Banco de pruebas: *bandit* de discriminación de fases cuánticas

Para aislar el efecto del optimizador se diseña un problema de decisión con observaciones genuinamente cuánticas y solución exacta tratable. Se utilizan $n=3$ qubits organizados en dos registros de contexto y un ancilla. Los cuatro contextos son

$$
|\psi_c\rangle=\left(\frac{|0\rangle+e^{i c\pi/2}|1\rangle}{\sqrt{2}}\right)^{\!\otimes 2}\otimes|0\rangle,\qquad c\in\{0,1,2,3\},
\tag{26}
$$

es decir, dos copias de cuatro estados ecuatoriales simétricos no ortogonales. El agente aplica un PQC y mide los tres qubits en la base computacional; la acción $a\in\{0,1,2,3\}$ se codifica en los dos primeros bits medidos, ignorando el tercero. La recompensa es $R(c,a)=\mathbb{1}[a=c]$. El escenario de estrés utiliza $L=5$ capas y $p=0.08$.

Este problema tiene varias propiedades deseables:

- **Límite de Helstrom conocido.** Para los cuatro estados puros de dos copias $|\psi_c\rangle$, la matriz de Gram compleja $G_{cd}=\langle\psi_c|\psi_d\rangle$ tiene autovalores $2,1,1,0$, y la probabilidad máxima de acierto es $P_{\mathrm{succ}}^\star=(\sum_k\sqrt{\lambda_k})^2/16=(2+\sqrt{2})^2/16\approx0.7286$. El PQC alcanzó $J=0.7286$ en las semillas no atrapadas, igualando el límite de Helstrom y validando que el ansatz es suficientemente expresivo para esta tarea.
- **Medición local.** La acción depende de dos bits, por lo que el observable es 2-local. Esto evita la dificultad de entrenamiento documentada para particiones no contiguas o de paridad (Sequeira et al., 2024b), que en la Sección 5.6 se estudia por separado. Es importante precisar que la «partición de paridad» de la Sección 5.6 se implementa como post-procesado de una medición en la base computacional (observables 2-locales $Z_iZ_j$), no como una medición global física.
- **Ruido y disparos controlables.** El ruido se introduce de forma explícita y el número de disparos por contexto $S$ se varía de forma sistemática.

### 4.2. Circuito, ruido y simulación

Cada capa $\ell=1,\dots,L$ consta de:

1. rotaciones locales $R_y(\alpha_{\ell,q})$ seguidas de $R_z(\beta_{\ell,q})$ en cada qubit $q=1,2,3$ ($2n=6$ parámetros por capa);
2. una capa de entrelazamiento en anillo: CNOT$(1\to2)$, CNOT$(2\to3)$, CNOT$(3\to1)$;
3. un canal depolarizante local independiente en cada qubit, con probabilidad $p$:
   $$
   \mathcal{E}_{\mathrm{dep}}(\rho)=(1-p)\rho+\frac{p}{3}\left(X\rho X+Y\rho Y+Z\rho Z\right).
   \tag{27}
   $$

El número de parámetros es $P=2nL$: $18$ para $L=3$ y $30$ para $L=5$. Con $L=3$ y $p=0$ el PQC es suficientemente expresivo para alcanzar el límite de Helstrom; con $p>0$ la mejor recompensa observada se reduce a $J\approx0.5733$ para $p=0.05$. La simulación utiliza matrices de densidad de $8\times 8$ y superoperadores de $64\times 64$ con vectorización por columnas; el código es autocontenido y usa solo NumPy.

**Verificación numérica.** El script `experiments/test_simulator.py` comprueba: (i) que el superoperador de ruido preserva la traza; (ii) que el gradiente analítico coincide con diferencias finitas centrales ($4.6\times10^{-11}$ sin ruido y $2.8\times10^{-11}$ con $p=0.05$); (iii) que la QFIM pura coincide con $4\,\mathrm{Re}$ de la métrica de Fubini–Study calculada por diferencias finitas ($2.7\times10^{-10}$); (iv) que la expansión (9) se cumple con error relativo $6.5\times10^{-4}$ para $\|d\|\approx0.04$; (v) que el límite de Helstrom para los estados de dos copias es $0.728553$ (autovalores de la matriz de Gram compleja: $2,1,1,0$) y para los estados de tres copias de $K=8$ es $0.466506$ (autovalores $3,3,1,1,0,0,0,0$); y (vi) que la QFIM mixta (SLD) coincide con la expansión de Bures para $p=0.05$ (error relativo $3.2\times10^{-5}$). Además, `test_snr_estimator.py` valida los estimadores de SNR sobre ruido gaussiano sintético con $P=18$ y SNR conocida (Sección 5.7.1), y `test_theory_quadratic.py` comprueba la cota del Corolario 1 en una cuadrática controlada (Sección 5.7.5).

### 4.3. Estimación del gradiente y de la SNR

En el régimen de **gradiente exacto** se usa el gradiente analítico de $J(\theta)$ calculado por el simulador (sin ruido de disparos). En el régimen de **disparos finitos** se usa el estimador REINFORCE (2) con línea base por contexto: para cada contexto se muestrean $S$ acciones de $\pi_\theta(\cdot\mid c)$ y se calcula

$$
\hat g=\frac{1}{|\mathcal{C}|}\sum_{c}\frac{1}{S}\sum_{m=1}^{S}\left(R(c,a_{c,m})-\bar R_c\right)\nabla_\theta\log\pi_\theta(a_{c,m}\mid c),
\tag{28}
$$

donde $\bar R_c$ es la recompensa media de las muestras del contexto $c$. **El estimador no es exactamente insesgado**: al usar la misma muestra para la línea base y para el gradiente, $\mathbb E[\hat g]=(1-1/h)\,\nabla J$ por mitad, donde $h$ es el número de disparos por mitad; en la implementación con $S=64$ y dos mitades de $h=32$, el factor es $1-1/32\approx0.969$ (un sesgo de $\approx3\%$). Es asintóticamente insesgado y podría hacerse exactamente insesgado con una línea base *leave-one-out* o fija; el sesgo no afecta al régimen de gradiente exacto. Las puntuaciones $\nabla_\theta\log\pi_\theta$ se obtienen de la derivada analítica de la política en el simulador; en hardware se obtendrían con la regla de desplazamiento de parámetros (Schuld et al., 2019), con un coste de $2P$ circuitos por contexto. Para estimar la SNR se divide el lote de cada contexto en dos mitades independientes, se calculan $\hat g^{(1)}$ y $\hat g^{(2)}$ y se aplica (13) en la suite inicial o (13b) en QNA-v2. En todos los experimentos con disparos se usa $S=64$ por contexto (256 disparos por iteración) salvo en los barridos de disparos. El coste de estimar la QFIM **no** se contabiliza en las curvas de iteraciones ni en los disparos de política; esta limitación se discute en la Sección 6.

### 4.4. Métodos comparados e hiperparámetros

Se comparan cinco métodos:

- **PG-SGD:** ascenso de gradiente de política con tasa fija $\eta=0.3$.
- **PG-Adam:** gradiente de política con Adam, $\eta=0.03$, $\beta_1=0.9$, $\beta_2=0.999$.
- **QNG fijo, $\lambda=0.05$:** $d_k=(F^Q_k+\lambda s_k I)^{-1}\hat g_k$, $\eta_k=1.0$. Representa un QNG agresivo, rápido en regímenes benignos.
- **QNG fijo, $\lambda=0.30$:** misma familia con $\eta_k=0.8$. Representa un QNG conservador, más estable con ruido.
- **QNA-TR (propuesto):** $\kappa=0$, $\lambda_{\min}=0.005$, $\lambda_{\max}=0.5$, $s_0=1.0$, $s_{\min}=10^{-8}$, $\eta_{\max}=1.0$, $\varepsilon_{\mathrm{TR}}=0.2$, $\delta_{\mathrm{FS}}=0.5$, $\lambda_{\mathrm{abs}}=10^{-8}$, retroceso con $\rho_{\mathrm{bt}}=1.25$ y hasta 8 reducciones. La misma configuración se usa en todos los escenarios; solo cambian $L$ y el número de iteraciones.

Los hiperparámetros se fijaron tras una exploración preliminar y no se ajustaron por semilla ni por escenario. Se incluyen dos QNG con amortiguaciones muy distintas para evaluar la sensibilidad a esta elección. **Esta primera comparación es limitada**: solo usa dos anclas de $\lambda$ fijo (0.05 con $\eta=1$ y 0.30 con $\eta=0.8$), por lo que no permite afirmar que QNA-TR compita con «el mejor QNG». La Sección 5.7 corrige esa limitación con una rejilla densa de $\lambda\in[0.001,0.5]$, $\eta=1$ para todos los métodos fijos, FIM clásica, QNG con TR, *schedules*, QNA-v2 y una validación pareada a 10 semillas. Las tablas de las Secciones 5.1–5.6 se conservan como suite inicial (QNA-TR *legacy*).

### 4.5. Escenarios, semillas y métricas

Los escenarios principales son:

1. **Ideal, gradiente exacto:** $p=0$, $S=\infty$, $L=3$.
2. **Ruidoso, gradiente exacto:** $p=0.05$, $S=\infty$, $L=3$.
3. **Ideal, 64 disparos por contexto:** $p=0$, $S=64$, $L=3$.
4. **Ruidoso, 64 disparos por contexto:** $p=0.05$, $S=64$, $L=3$.

Como **prueba de estrés** se añade un escenario con $L=5$, $p=0.08$ y $S=64$ (3 semillas, 150 iteraciones), que aumenta el número de parámetros a 30 y el número de capas ruidosas. Cada escenario principal se ejecuta durante 180 iteraciones con 5 semillas independientes. La inicialización es $\theta_0\sim\mathcal{N}(0,0.3^2 I_P)$, idéntica para todos los métodos dentro de cada semilla; el generador de disparos usa una semilla determinista por escenario y semilla, compartida entre métodos para favorecer la comparación emparejada (en la ablación de $\kappa$, la variante híbrida usa un flujo independiente). En total se realizaron 132 ejecuciones principales, 90 suplementarias (80 del barrido de disparos y 10 de la ablación de $\kappa$) y 268 extendidas en la Sección 5.6 (490 en total).

La métrica principal es la **recompensa esperada verdadera** $J(\theta_k)$, evaluada exactamente en el simulador, que el optimizador no observa. Se reportan: $J$ final, $J$ en las iteraciones 25 y 50, y el área bajo la curva de aprendizaje normalizada en las primeras 25, 50 y 100 iteraciones ($\mathrm{AUC}_{25}$, $\mathrm{AUC}_{50}$, $\mathrm{AUC}_{100}$). También se registran la norma del paso, la KL entre políticas consecutivas, la amortiguación $\lambda_k$, el factor de paso $\eta_k$, la SNR y el número de condición de la métrica.

Para evaluar robustez y generalización, la Sección 5.6 añade **268 ejecuciones** en seis escenarios distintos: barridos de ruido (5 valores), profundidad (4 valores) y disparos bajos (4 valores) con 4 semillas cada uno, y tareas de paridad, $K=8$ y cambio de recompensa con 5 semillas. En todos ellos se comparan los cuatro métodos principales (PG-Adam, QNG fijo con $\lambda=0.05$, QNG fijo con $\lambda=0.30$ y QNA-TR).

La revisión v0.4 añade **1.265 ejecuciones adicionales** (total **1.755**, más 17 sondas específicas): (i) una rejilla densa de 440 ejecuciones con $\lambda$ fijo $\in\{0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.3,0.5\}$ y $\eta=1$, en los cuatro escenarios principales, el estrés y cinco escenarios extendidos (paridad, $S=4$, $p=0.12$, $L=7$, $L=2$); (ii) 385 ejecuciones de baselines justos (FIM clásica, QNG con TR, *schedules* coseno y exponencial, QNA-TR *legacy* y tres variantes QNA-v2 con SNR insesgado) en ocho escenarios; (iii) 400 ejecuciones de validación pareada a 10 semillas en cinco escenarios (semillas 5–9 nunca usadas en la exploración preliminar); (iv) 40 ejecuciones de comparación justa en el cambio de recompensa; y (v) 17 sondas de seguimiento para $L=2$ y $K=8$. Todas las comparaciones de la Sección 5.7 usan $\eta=1$ para los métodos de amortiguación fija.

---

## 5. Resultados

### 5.1. Rendimiento global

Las Tablas 1 y 2 resumen el $J$ final y el $\mathrm{AUC}_{25}$ para todos los métodos y escenarios; la Figura 2 muestra las curvas de aprendizaje completas. La Figura 3(a) muestra la evolución de la SNR y la amortiguación adaptativa, y la Figura 3(b) el efecto del número de disparos.

**Tabla 1.** Recompensa esperada final $J$ (media ± desviación estándar sobre 5 semillas; † 3 semillas y 150 iteraciones). Valores más altos son mejores. En el escenario ideal sin ruido, la meseta de 0.7137 corresponde a 4 de 5 semillas en el óptimo de Helstrom (0.7286) y 1 semilla atrapada en una meseta subóptima (0.6545); el límite de Helstrom es 0.7286.

[[table:tabla1]]

**Tabla 2.** Media temporal de la recompensa en las primeras 25 iteraciones ($\mathrm{AUC}_{25}=\frac{1}{25}\int_0^{25}J(\theta_k)\,dk$ por la regla del trapecio; media ± desviación estándar). **No está normalizada respecto de $J_0$ ni de la meseta**: como $J_0\approx0.22$, parte de su valor es la línea base. Valores más altos indican aprendizaje más rápido. † 3 semillas, 150 iteraciones.

[[table:tabla2]]

[[fig:figures/fig_learning_curves.png|**Figura 2.** Curvas de aprendizaje (media ± desviación estándar sobre 5 semillas) en los cuatro escenarios principales: (a) ideal con gradiente exacto; (b) ruido depolarizante $p=0.05$ con gradiente exacto; (c) ideal con 64 disparos por contexto; (d) ruido $p=0.05$ con 64 disparos por contexto. Las bandas sombreadas representan ±1 desviación estándar. La línea roja es QNA-TR; las azul y verde son QNG con amortiguación fija 0.05 y 0.30; la gris es PG-Adam.]]

Los resultados principales son:

1. **La geometría acelera el aprendizaje de forma sustancial.** En los cuatro escenarios principales, los métodos de la familia del gradiente natural (QNG y QNA-TR) alcanzan valores de $\mathrm{AUC}_{25}$ entre 0.459 y 0.628, frente a 0.319–0.413 de PG-SGD y PG-Adam. En la iteración 25, QNG/QNA-TR ya están en $J\approx0.55$–$0.714$ (según el escenario), mientras que PG-Adam está en $0.44$–$0.55$. La ventaja es especialmente clara en el régimen con ruido, donde el método de primer orden necesita del orden de 50–100 iteraciones para acercarse a la meseta que el gradiente natural alcanza en 25–50.

2. **En la suite inicial, QNA-TR supera a las dos anclas fijas elegidas, pero la conclusión no sobrevive a una rejilla densa.** QNA-TR obtiene el mayor $\mathrm{AUC}_{25}$ frente a $\lambda=0.05$ y $\lambda=0.30$ en tres de los cuatro escenarios principales (0.6279 en ideal exacto, 0.4986 en ruidoso exacto y 0.4953 en ruidoso con 64 disparos) y el mayor $\mathrm{AUC}_{50}$ y $\mathrm{AUC}_{100}$ en tres de cuatro (0.6708/0.6923, 0.5267/0.5445 y 0.5241/0.5394). En el escenario ideal con 64 disparos queda ligeramente por debajo de QNG con $\lambda=0.05$ (0.5978 frente a 0.6032 en $\mathrm{AUC}_{25}$; 0.6548 frente a 0.6576 en $\mathrm{AUC}_{50}$), una diferencia menor que una desviación estándar. En la prueba de estrés ($L=5$, $p=0.08$, 3 semillas), QNA-TR obtiene el mejor $J$ final medio (0.4236 frente a 0.4225 de QNG $\lambda=0.05$, 0.4177 de QNG $\lambda=0.30$ y 0.4187 de PG-Adam) y un $\mathrm{AUC}_{25}$ prácticamente idéntico al del mejor QNG (0.3809 frente a 0.3805).

3. **La elección de $\lambda$ fijo implica un compromiso.** El QNG agresivo ($\lambda=0.05$) aprende más rápido al principio y es mejor en el escenario ideal, pero con ruido su $J$ final medio es inferior (0.5554/0.5550 con $p=0.05$, frente a 0.5643/0.5641 para $\lambda=0.30$). El QNG conservador ($\lambda=0.30$) llega más alto al final con ruido, pero paga un $\mathrm{AUC}_{25}$ entre 0.034 y 0.061 menor en los escenarios principales. QNA-TR se sitúa cerca del mejor de ambos mundos: aprende como el agresivo al principio y termina como el conservador con ruido exacto (0.5642), aunque con 64 disparos su $J$ final (0.5550) no alcanza al conservador (0.5641) en media de 5 semillas.

4. **Las diferencias de $J$ final están dominadas por mesetas subóptimas.** La inspección por semilla muestra que, por ejemplo, la semilla 1 queda atrapada en $J=0.6545$ (sin ruido) o $0.5286$ (con ruido) para varios métodos, mientras que la semilla 3 queda atrapada con $p=0.05$ para QNG $\lambda=0.05$ y QNA-TR en algunos regímenes. Por eso el $J$ final medio cambia en saltos de una semilla a otra y no debe interpretarse como una diferencia fina de precisión. El límite de Helstrom sin ruido (0.7286) y la mejor recompensa observada con ruido (0.5733) son las referencias relevantes.

**Advertencia de alcance.** Los puntos 2 y 3 comparan QNA-TR solo con dos anclas de $\lambda$ fijo. La rejilla densa de la Sección 5.7 muestra que $\lambda$ fijo $\approx0.001$–$0.02$ supera a QNA-TR en $\mathrm{AUC}_{25}$ en todos los escenarios principales y que el mejor $\lambda$ fijo por escenario también la iguala o supera en $J$ final; por tanto, las afirmaciones de esta sección no deben citarse sin la Sección 5.7.

### 5.2. Amortiguación adaptativa y estabilidad

La Figura 3(a) muestra la SNR estimada por mitades a lo largo del entrenamiento para QNA-TR. Al inicio, cuando el gradiente es grande en relación con el ruido de disparos, $\log_{10}\mathrm{SNR}\approx0.6$–$1.0$ (SNR $\approx4$–$9$); tras unas 15–25 iteraciones, el gradiente se acerca a su valor de meseta y la SNR cae alrededor de 1 (y por debajo en algunas semillas). La regla (14) traduce esa caída en un aumento de $\lambda_k$: en el escenario ruidoso con 64 disparos, la mediana de $\lambda_k$ en las primeras cinco iteraciones es $\approx0.005$–$0.015$ y al final se sitúa en $\approx0.07$–$0.10$, mientras que en el escenario ideal con 64 disparos la SNR cae mucho más rápido y la mediana final de $\lambda_k$ es $\approx0.15$–$0.20$, con picos de $\approx0.35$–$0.38$. Esta adaptación explica que QNA-TR sea rápido en la fase de señal alta y conservador en la fase de ruido. Sin embargo, el estimador (13) tiene un piso de ruido $\approx1$ (Sección 5.7.1), de modo que la SNR estimada no refleja fielmente la SNR verdadera cuando el gradiente es pequeño y la regla tiende a una amortiguación casi fija $\lambda_{\mathrm{rel}}\approx0.2$ durante la meseta; esta observación se analiza en la Sección 5.7.

[[fig:figures/fig_diagnostics.png|**Figura 3.** (a) Relación señal–ruido estimada por QNA-TR (mediana e IQR de $\log_{10}\mathrm{SNR}_k$ en 5 semillas) para los escenarios ideal y ruidoso con 64 disparos por contexto. La línea discontinua marca el umbral $s_0=1$ de la regla de amortiguación. (b) $\mathrm{AUC}_{25}$ en función del número de disparos por contexto $S$ para $p=0.05$ (5 semillas); $S=\infty$ corresponde al gradiente exacto. Las barras verticales indican ±1 desviación estándar.]]

La región de confianza actúa como salvaguarda. En los escenarios principales, la KL entre políticas consecutivas se mantuvo pequeña (máximo $\approx0.038$ para QNA-TR y $\approx0.040$ para QNG $\lambda=0.05$; $\approx0.0025$ para PG-Adam), muy por debajo de $\varepsilon_{\mathrm{TR}}=0.2$. El retroceso se activó solo de forma ocasional (el $\eta_k$ medio fue $\approx0.99$–$1.0$ en la mayoría de los escenarios; en ideal con 64 disparos, $\approx0.92$–$1.0$ por semilla). La comparación con la variante sin región de confianza (QNA-TR sin TR) fue indistinguible en $J$ final y $\mathrm{AUC}_{25}$ (0.5550 ± 0.0244 y 0.4953 ± 0.0304 en ambos casos en el escenario ruidoso con 64 disparos). En consecuencia, **en este banco de pruebas la región de confianza no mejora el rendimiento; su función es garantizar que el paso permanezca en el régimen local y proporcionar un mecanismo de seguridad para paisajes más difíciles o pasos mal condicionados.**

### 5.3. Precisión frente a presupuesto de disparos

La Tabla 3 y la Figura 3(b) muestran el efecto de variar $S\in\{16,64,256,\infty\}$ con $p=0.05$. El $\mathrm{AUC}_{25}$ de QNA-TR crece de forma monótona con $S$: 0.4882 (16), 0.4953 (64), 0.4965 (256) y 0.4986 ($\infty$). El QNG $\lambda=0.30$ muestra la misma tendencia (0.4452, 0.4570, 0.4588, 0.4595), y QNG $\lambda=0.05$ también (0.4877, 0.4912, 0.4930, 0.4944). La mejora es modesta porque, incluso con 16 disparos por contexto (64 disparos por iteración), la SNR temprana del estimador REINFORCE con línea base es moderada ($\approx2.5$–$3.7$); en estos experimentos, el cuello de botella dominante parece ser la existencia de mesetas subóptimas más que el ruido de disparos.

**Tabla 3.** $\mathrm{AUC}_{25}$ (media ± desviación estándar, 5 semillas) en función del número de disparos por contexto $S$, con $p=0.05$, $L=3$ y 180 iteraciones. $S=\infty$ denota gradiente exacto.

[[table:tabla3]]

El $J$ final (Tabla 4) no sigue una tendencia monótona con $S$: por ejemplo, QNA-TR obtiene 0.5545, 0.5534, 0.5554 y 0.5642 para $S=16,64,256,\infty$, respectivamente. La razón es que, con 5 semillas, el $J$ final depende de si una semilla escapa o no de la meseta subóptima; el estimador exacto QNA-TR obtiene el mayor $J$ final medio (0.5642), mientras que con disparos finitos la aleatoriedad del gradiente puede ayudar o perjudicar esa huida según la semilla. Esta observación es coherente con el Corolario 1: el piso de ruido afecta a la precisión fina, pero la convergencia a la bacía correcta es un fenómeno no convexo que el análisis local no captura.

**Tabla 4.** $J$ final (media ± desviación estándar, 5 semillas) en el mismo barrido de disparos de la Tabla 3.

[[table:tabla4]]

### 5.4. Prueba de estrés: más profundidad y más ruido

La Figura 4 muestra las curvas para $L=5$ ($P=30$ parámetros), $p=0.08$ y $S=64$ (3 semillas). El aumento de profundidad y ruido reduce la recompensa máxima alcanzable ($\approx0.42$–$0.43$) y hace que la brecha entre primer orden y gradiente natural sea más persistente: PG-Adam se queda en $0.4187$ de media y no alcanza la meseta en 150 iteraciones, mientras que QNA-TR y QNG $\lambda=0.05$ llegan a $\approx0.41$–$0.42$ en unas 15–25 iteraciones. QNA-TR obtiene el mejor $J$ final medio (0.4236 ± 0.0057), ligeramente por encima de QNG $\lambda=0.05$ (0.4225 ± 0.0059) y por encima de QNG $\lambda=0.30$ (0.4177 ± 0.0012). El $\mathrm{AUC}_{25}$ de QNA-TR y QNG $\lambda=0.05$ es esencialmente el mismo (0.3809 y 0.3805). Dado el tamaño de muestra (3 semillas), estas diferencias deben considerarse indicativas y no concluyentes.

[[fig:figures/fig_stress.png|**Figura 4.** Curvas de aprendizaje en la prueba de estrés ($L=5$, $p=0.08$, 64 disparos por contexto, 3 semillas): media ± desviación estándar de $J(\theta_k)$ para PG-Adam, QNG con $\lambda=0.05$, QNG con $\lambda=0.30$ y QNA-TR.]]

### 5.5. Ablación de la métrica híbrida

La Tabla 5 compara $\kappa=0$ (métrica puramente cuántica) con $\kappa=0.5$ (métrica híbrida $F^Q+0.5F^\pi$) en el escenario $p=0.05$, $S=64$, con 5 semillas. La métrica híbrida aprende más despacio al principio ($\mathrm{AUC}_{25}=0.4565$ frente a 0.4953), pero obtiene un $J$ final medio mayor (0.5625 frente a 0.5534). El análisis por semilla muestra que $\kappa=0.5$ alcanza $J>0.56$ en 4 de 5 semillas (frente a 3 de 5 con $\kappa=0$), lo que indica una mayor tasa de escape de la meseta subóptima en esta muestra. Este resultado es un ejemplo claro de que la métrica de la política no es un añadido gratuito: puede cambiar la dinámica de escape de mesetas y no domina uniformemente, en línea con la advertencia de Sequeira et al. (2024a). Por ello, el método propuesto usa $\kappa=0$ por defecto y deja $\kappa$ como hiperparámetro opcional.

**Tabla 5.** Ablación de la métrica híbrida ($p=0.05$, $S=64$, 5 semillas, 180 iteraciones).

[[table:tabla5]]

---

### 5.6. Robustez y generalización: seis escenarios adicionales

Para comprobar si el comportamiento observado en la Sección 5.1 depende del escenario base, se ejecutaron 268 experimentos adicionales con los cuatro métodos principales (PG-Adam, QNG fijo con $\lambda=0.05$, QNG fijo con $\lambda=0.30$ y QNA-TR *legacy*, con el estimador (13)). La Figura 5 y las Tablas 6–10 resumen los resultados. Los escenarios son: barrido de ruido $p\in\{0,0.02,0.05,0.08,0.12\}$; barrido de profundidad $L\in\{2,3,5,7\}$; barrido de disparos bajos $S\in\{4,8,16,64\}$; tarea con partición no contigua de acciones por paridad (post-procesado en la base computacional); tarea de discriminación con 8 contextos y 8 acciones ($K=8$, tres copias de los estados de fase); y un entorno no estacionario en el que la acción óptima de cada contexto cambia en la iteración 80. **Esta sección conserva la comparación inicial de dos anclas; la Sección 5.7 la revisa con una rejilla densa de $\lambda$ fijo y baselines adicionales, y muestra que varias conclusiones de aquí quedan matizadas o invertidas.**

[[fig:figures/fig_extended.png|**Figura 5.** Escenarios extendidos (media ± desviación estándar; 4 métodos). (a) $J$ final frente a la probabilidad de ruido depolarizante $p$ ($S=64$, $L=3$, 4 semillas). (b) $J$ final frente al número de capas $L$ ($p=0.05$, $S=64$, 4 semillas). (c) $\mathrm{AUC}_{25}$ frente al número de disparos por contexto $S$ ($p=0.05$, $L=3$, 4 semillas). (d) Curvas de aprendizaje en el entorno no estacionario: la recompensa cambia en $k=80$ (línea discontinua) y se muestra la media ± desviación estándar de $J(\theta_k)$ (5 semillas).]]

#### 5.6.1. Ruido, profundidad y presupuesto de disparos

**Tabla 6.** $J$ final (media ± desviación estándar; 4 semillas) en el barrido de ruido depolarizante $p$, con $S=64$ y $L=3$.

[[table:tabla6]]

**Ruido (Tabla 6, Figura 5a).** El rendimiento final cae de forma monótona con $p$: de $\approx0.709$ sin ruido a $\approx0.421$–$0.424$ con $p=0.12$, una pérdida de $\approx0.285$ (un 40 % del valor inicial). Los cuatro métodos llegan a valores finales casi idénticos en cada nivel de ruido (diferencias $\le0.004$), de modo que el ruido fija el techo de rendimiento y el optimizador decide principalmente la velocidad con la que se alcanza. Esa velocidad sí depende del método: el $\mathrm{AUC}_{25}$ de QNA-TR es el más alto en los cinco niveles (0.6387, 0.5868, 0.5186, 0.4650 y 0.4062), seguido muy de cerca por QNG $\lambda=0.05$ (0.6360, 0.5804, 0.5142, 0.4621 y 0.4051); PG-Adam queda muy por detrás (0.4437 a 0.3201), con una ventaja relativa de QNA-TR sobre PG-Adam que pasa de $\approx44\%$ a $p=0$ a $\approx27\%$ a $p=0.12$. La amortiguación adaptativa de QNA-TR decrece con el ruido (mediana final $\lambda_k\approx0.166,0.148,0.083,0.059,0.034$ para $p=0,0.02,0.05,0.08,0.12$), porque la QFIM y el gradiente se contraen conjuntamente; el mecanismo se adapta a la escala del problema pero no produce una ventaja final apreciable frente a QNG fijo en este barrido. Además, la rejilla densa de la Sección 5.7 muestra que $\lambda$ fijo pequeño ($0.001$–$0.02$) supera el $\mathrm{AUC}_{25}$ de QNA-TR también en este barrido (p. ej., 0.4075 con $\lambda=0.001$ frente a 0.4062 con QNA-TR para $p=0.12$).

**Tabla 7.** $J$ final (media ± desviación estándar; 4 semillas) en el barrido de profundidad $L$ ($P=2nL$ parámetros), con $p=0.05$ y $S=64$.

[[table:tabla7]]

**Profundidad (Tabla 7, Figura 5b).** El rendimiento es no monótono en $L$ y muestra un claro óptimo en $L=3$ ($\approx0.562$). Con $L=2$ ($P=12$), los métodos de gradiente natural se estancan en $J\approx0.389$ (0.3888–0.3890) mientras PG-Adam alcanza $0.4085\pm0.0200$; el gradiente natural aprende más rápido al principio ($\mathrm{AUC}_{25}\approx0.35$–$0.36$ frente a $0.310$), pero converge a una meseta peor. Las sondas de la Sección 5.7.6 indican que se trata de un problema de paisaje/optimización más que de expresividad: con 800 iteraciones y la misma semilla, PG-Adam alcanza $0.4258$, y en 8 reinicios aleatorios PG-Adam llega a $0.426$ en 6/8 (los otros dos quedan en $0.389$), mientras el gradiente natural permanece en $0.389$ tras 500 iteraciones. La geometría acelera la optimización dentro de una bacía, pero no escapa de ella. Con $L=5$ ($P=30$), QNA-TR obtiene el mejor $J$ final ($0.5062\pm0.0038$), ligeramente por encima de QNG $\lambda=0.30$ ($0.5048$) y QNG $\lambda=0.05$ ($0.5034$). Con $L=7$ ($P=42$), QNG $\lambda=0.30$ obtiene el mejor final ($0.4509\pm0.0030$) y QNG $\lambda=0.05$ y QNA-TR empatan ($0.4493\pm0.0006$); el aumento de profundidad a $p=0.05$ fijo acumula más ruido y reduce el techo ($0.562\to0.506\to0.449$). El número de condición mediano de la métrica amortiguada de QNA-TR se mantiene entre 10 y 20 en todos los $L$, frente a 37–78 para QNG $\lambda=0.05$ y 8.7–14.4 para QNG $\lambda=0.30$; la amortiguación adaptativa regula el condicionamiento, aunque no siempre gana en $J$ final.

**Tabla 8.** $J$ final (media ± desviación estándar; 4 semillas) en el barrido de disparos por contexto $S$, con $p=0.05$ y $L=3$.

[[table:tabla8]]

**Disparos bajos (Tabla 8, Figura 5c).** El $J$ final es notablemente plano frente a $S$ (0.553–0.562 en todos los casos) porque, incluso con 4 disparos por contexto, el sesgo de la política hacia la meseta se mantiene y las diferencias finales quedan dentro de la variabilidad entre semillas. El comportamiento temprano sí cambia: el $\mathrm{AUC}_{25}$ de QNA-TR cae de 0.5209 con $S=64$ a 0.4937 ($S=8$) y 0.4525 ($S=4$), mientras que QNG $\lambda=0.05$ se mantiene en 0.5159, 0.5013 y 0.4692. Es decir, con muy pocos disparos el QNG agresivo aprende más rápido al principio; QNA-TR reacciona subiendo la amortiguación inicial (mediana de $\lambda_k$ en las primeras cinco iteraciones: 0.005 con $S=64$, 0.015 con $S=16$, 0.059 con $S=8$ y 0.055 con $S=4$) y se vuelve más conservador, lo que reduce la velocidad inicial a cambio de una política de paso más prudente. QNG $\lambda=0.30$ es aún más lento (AUC$_{25}=0.4153$ con $S=4$). Con $S=64$, QNA-TR recupera el mejor $\mathrm{AUC}_{25}$ (0.5209). Por tanto, la adaptación por SNR funciona como se diseñó, pero en este régimen de ruido extremo su prudencia tiene un coste medible en velocidad temprana. La rejilla densa de la Sección 5.7 lo confirma: con $S=4$, $\lambda$ fijo $0.005$ obtiene 0.4779 / 0.5671 (AUC$_{25}$ / $J$ final) y QNA-v2 0.4741 / 0.5655, ambos por encima de QNA-TR *legacy* (0.4525 / 0.5532).

#### 5.6.2. Partición de paridad y tarea de 8 acciones

**Tabla 9.** Tareas alternativas: partición no contigua de acciones por paridad (post-procesado en base computacional, $K=4$) y discriminación con 8 contextos/acciones ($K=8$), con $p=0.05$, $S=64$ y $L=3$ (5 semillas). Se reportan $J$ final y $\mathrm{AUC}_{25}$ (media ± desviación estándar).

[[table:tabla9]]

**Partición de paridad (Tabla 9, izquierda).** Sustituir la partición contigua 2-local por una partición no contigua de paridad (acción determinada por $b_0\oplus b_1$ y $b_1\oplus b_2$; es post-procesado de una medición en la base computacional, con observables 2-locales $Z_iZ_j$, no una medición global física) degrada el rendimiento final de todos los métodos de gradiente natural y aumenta mucho su varianza: PG-Adam obtiene $0.5645\pm0.0190$, QNG $\lambda=0.05$ $0.5387\pm0.0810$, QNG $\lambda=0.30$ $0.5385\pm0.0818$ y QNA-TR $0.5025\pm0.0992$. El análisis por semilla muestra que la causa es la presencia de una meseta subóptima en $J\approx0.394$: QNG $\lambda=0.05$ y $\lambda=0.30$ quedan atrapados en ella en 1 de 5 semillas y QNA-TR en 2 de 5; PG-Adam evita esa meseta en 4 de 5 semillas (su quinta semilla queda en 0.531, cerca de la meseta buena). En $\mathrm{AUC}_{25}$, QNG $\lambda=0.05$ (0.4250) y QNA-TR (0.4217) siguen muy por delante de PG-Adam (0.3417). Este resultado es coherente con la literatura sobre particiones no contiguas y *barren plateaus* (Sequeira et al., 2024b): la partición de paridad crea un paisaje más difícil, y la amortiguación adaptativa, al contraer el paso cerca de una meseta, puede dificultar el escape ruidoso que ayuda a otros métodos. No se observa una dominancia de QNA-TR en esta tarea; de hecho, la rejilla densa de la Sección 5.7 muestra que $\lambda$ fijo $0.02$ obtiene $J=0.5732$ (AUC$_{25}=0.4168$), superando a QNA-TR *legacy* y a PG-Adam en $J$ final.

**Tarea de 8 acciones (Tabla 9, derecha).** Con 8 contextos/acciones (tres copias de los estados de fase) el problema es sustancialmente más difícil: la recompensa inicial es 0.125 y todos los métodos se quedan alrededor de $J\approx0.269$–$0.276$ tras 160 iteraciones, lejos de la precisión del caso $K=4$. QNG $\lambda=0.05$ (0.1942) y QNA-TR (0.1927) aprenden más rápido al principio que QNG $\lambda=0.30$ (0.1744) y PG-Adam (0.1714), pero PG-Adam obtiene el mejor $J$ final medio (0.2762 ± 0.0065, frente a 0.2709 de QNG $\lambda=0.05$ y 0.2690 de QNA-TR). La diferencia final es pequeña ($\approx0.007$) y del orden de la desviación estándar. Además, el límite de Helstrom para tres copias de los 8 estados de fase es $P_{\mathrm{succ}}^\star\approx0.4665$ (autovalores de la matriz de Gram compleja $3,3,1,1,0,0,0,0$), de modo que todos los métodos quedan muy lejos incluso del techo sin ruido. Las sondas de la Sección 5.7.6 (semilla 0, 600 iteraciones) muestran que $L=3$ satura en $J\approx0.277$ para PG-Adam, QNG y QNA-v2, mientras que $L=5$ alcanza $J\approx0.300$; el estancamiento se debe al ansatz/tarea y no solo al número de iteraciones, por lo que las diferencias de $J$ final no deben interpretarse como una medida limpia del optimizador.

#### 5.6.3. Entorno no estacionario: cambio de la recompensa óptima

**Tabla 10.** Entorno no estacionario: durante $k<80$ la recompensa es $R(c,a)=\mathbb{1}[a=c]$; en $k=80$ la acción óptima cambia a la permutación $(2,0,3,1)$. Se reportan $J$ medio antes del cambio ($k=70$–$79$), $J$ inmediatamente después ($k=80$), $J$ final, $\mathrm{AUC}_{50}$ de las 50 iteraciones posteriores y pasos hasta recuperar el 90 % del nivel previo (media y número de semillas recuperadas). 5 semillas.

[[table:tabla10]]

**Cambio de recompensa (Tabla 10, Figura 5d).** Al cambiar la recompensa en $k=80$, la recompensa esperada cae bruscamente de $\approx0.553$–$0.562$ a $\approx0.142$–$0.148$ en todos los métodos: la política aprendida asigna alta probabilidad a las acciones antiguas, que ahora son incorrectas. Todos los métodos se recuperan, pero la velocidad difiere mucho. QNA-TR recupera el 90 % del nivel previo en $14.2$ pasos de media (5/5 semillas) y QNG $\lambda=0.05$ en $14.4$ (5/5), mientras que QNG $\lambda=0.30$ necesita $18.8$ pasos y PG-Adam $44.2$ pasos. El $\mathrm{AUC}_{50}$ posterior al cambio es $0.4897$ para QNA-TR, $0.4890$ para QNG $\lambda=0.05$, $0.4587$ para QNG $\lambda=0.30$ y $0.3439$ para PG-Adam; todos terminan en $J\approx0.578$–$0.584$. La comparación justa de la Sección 5.7.4 muestra que **cualquier $\lambda$ fijo pequeño ($0.001$–$0.05$) recupera en 14.4–15.2 pasos**, prácticamente igual que QNA-TR (14.2) y QNA-v2 (14.0): la recuperación rápida se debe a la presencia de un gradiente grande tras el cambio, no a una ventaja específica de la regla adaptativa.

La traza interna de QNA-TR muestra el mecanismo de adaptación: la mediana de $\lambda_k$ pasa de $0.082$ antes del cambio a $0.023$ inmediatamente después y vuelve a $0.067$ al final, mientras que la SNR mediana pasa de $1.26$ a $5.75$ tras el cambio. Al reaparecer una señal grande, la regla (14) reduce la amortiguación y permite un paso natural rápido; cuando la política vuelve a converger y la SNR baja, la amortiguación sube de nuevo. PG-Adam, sin geometría, tarda tres veces más en recuperarse; QNG $\lambda=0.30$ paga su paso conservador; QNG $\lambda=0.05$ es igual de rápido que QNA-TR en este escenario, pero en el barrido de disparos bajos (Sección 5.6.1) es más agresivo y en el de profundidad $L=7$ queda por debajo de QNG $\lambda=0.30$. QNA-TR combina ambas conductas con una sola configuración.

#### 5.6.4. Síntesis de la suite inicial

Los seis escenarios de esta sección, comparados solo con las dos anclas de $\lambda$ fijo ($0.05$ y $0.30$), sugerían que QNA-TR era el método más equilibrado. Esa lectura debe corregirse a la luz de la Sección 5.7: la rejilla densa muestra que $\lambda$ fijo pequeño ($\approx0.001$–$0.02$) supera a QNA-TR en $\mathrm{AUC}_{25}$ en todos los escenarios principales y en la mayoría de los extendidos, que $\lambda$ fijo $0.02$ evita la meseta de paridad que atrapa a QNA-TR y que la recuperación tras el cambio de recompensa es igual de rápida con $\lambda$ fijo pequeño. Lo que sí se confirma es el distinto perfil cualitativo: el QNG agresivo es rápido al principio pero más sensible a mesetas; el conservador es estable pero lento; PG-Adam es lento pero robusto en paisajes pobres; y QNA-TR *legacy* se vuelve demasiado conservador con disparos debido al sesgo de su estimador de SNR.

### 5.7. Comparación justa: rejilla densa de $\lambda$, baselines, estimador de SNR y validación a 10 semillas

La revisión v0.4 añade 1.265 ejecuciones para corregir las debilidades de la comparación inicial: una rejilla densa de amortiguación fija con $\eta=1$ para todos los métodos, baselines de FIM clásica, QNG con región de confianza, *schedules* de paso, una variante QNA-v2 con SNR insesgado, validación pareada a 10 semillas (semillas 5–9 no usadas en la exploración), una comparación justa del cambio de recompensa y sondas para $K=8$ y $L=2$.

#### 5.7.1. El estimador de SNR por mitades está sesgado y saturado

El estimador (13), $\mathrm{SNR}^{\mathrm{ratio}}=\|\bar g\|/\sqrt{\hat\Sigma^2}$, usa $\|\bar g\|$ en el numerador en lugar de $\|g\|$. Cuando la señal verdadera es nula, $\|\bar g\|$ es del orden de $\sqrt{P}$ veces el ruido por coordenada, igual que el denominador; el cociente no tiende a cero. La Tabla de validación sintética con $P=18$ y ruido gaussiano (20.000 realizaciones; `test_snr_estimator.py`) lo confirma: con SNR verdadera $0$, el estimador *legacy* tiene media $1.03$ (intervalo 5–95 %: $[0.67,1.49]$); con SNR verdadera $0.5$, media $1.26$; con SNR verdadera $1$, media $1.80$; con SNR verdadera $2$, media $3.12$. El estimador insesgado (13b), $\mathrm{SNR}^{\mathrm{deb}}=\sqrt{\max(g^{(1)\top}g^{(2)},0)/\hat\Sigma^2}$, reduce el piso a una media de $0.33$ (mediana $0.08$) con SNR verdadera $0$, da $0.70$ con SNR $0.5$ y $1.47$ con SNR $1$; sigue teniendo sesgo positivo por el truncamiento en cero, pero elimina la mayor parte del piso.

La consecuencia práctica es doble. Primero, con $s_0=1$ y $\lambda_{\max}=0.5$, la regla (14) no puede acercarse a $\lambda_{\max}$ cuando la SNR verdadera es baja: se queda cerca del punto medio, con una amortiguación relativa $\lambda_{\mathrm{rel}}\approx0.2$–$0.22$ durante la meseta. En la traza de QNA-TR *legacy* en el escenario ruidoso con 64 disparos, la amortiguación absoluta mediana pasa de $\approx0.01$ al inicio a $\approx0.08$ al final (con $s_k\approx0.4$, equivale a $\lambda_{\mathrm{rel}}\approx0.2$). Segundo, el mismo $\bar g$ se usa para el paso y para decidir la amortiguación: un pico de ruido en $\|\bar g\|$ aumenta simultáneamente el paso y reduce la amortiguación, un sesgo de selección opuesto al comportamiento deseado. El estimador $\hat\Sigma^2$ en sí es insesgado para $\mathbb{E}\|\bar g-g\|^2$.

#### 5.7.2. Rejilla densa de amortiguación fija

La Figura 6 y las Tablas 11–12 muestran el $\mathrm{AUC}_{25}$ y el $J$ final de QNG con $\lambda$ fijo en $\{0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.3,0.5\}$ y $\eta=1$ para todos, con las mismas semillas y flujos de disparos que la suite inicial. El ancla $\lambda=0.05$ reproduce exactamente las cifras publicadas (p. ej., ideal 64 disparos: $\mathrm{AUC}_{25}=0.6032$, $J=0.7125$; ruidoso 64 disparos: $0.4928$ / $0.5550$), lo que valida la comparación.

[[fig:figures/fig_lambda_grid.png|**Figura 6.** Rejilla densa de amortiguación fija con $\eta=1$. (a) $\mathrm{AUC}_{25}$ frente a $\lambda$ (escala logarítmica) en los cuatro escenarios principales. (b) $\mathrm{AUC}_{25}$ frente a $\lambda$ en los escenarios extendidos: paridad, $S=4$, $p=0.12$, $L=7$ y estrés ($L=5$, $p=0.08$). El máximo de cada curva se sitúa en $\lambda\approx0.001$–$0.02$; QNA-TR *legacy* (no mostrado) queda por debajo de ese máximo en $\mathrm{AUC}_{25}$. Todos los puntos son medias de 4–5 semillas.]]

**Tabla 11.** $\mathrm{AUC}_{25}$ de QNG con $\lambda$ fijo ($\eta=1$) en los cuatro escenarios principales (5 semillas), comparado con QNA-TR *legacy* y QNA-v2 ($\lambda_{\max}=0.05$, $s_0=0.5$, SNR insesgado). En negrita no se marca nada: el mejor $\lambda$ fijo de cada columna se discute en el texto.

[[table:tabla11]]

**Tabla 12.** $\mathrm{AUC}_{25}$ / $J$ final de QNG con $\lambda$ fijo ($\eta=1$) en escenarios extendidos, comparado con QNA-TR *legacy* y QNA-v2. Paridad y estrés: 5 y 3 semillas; $S=4$, $p=0.12$ y $L=7$: 4 semillas.

[[table:tabla12]]

Los resultados de la rejilla son contundentes:

- **Núcleo (Tabla 11).** El mejor $\lambda$ fijo por $\mathrm{AUC}_{25}$ es $0.005$ en ideal exacto ($0.6291$), $0.001$ en ruidoso exacto ($0.5005$) y ruidoso con 64 disparos ($0.5027$) y $0.005$ en ideal con 64 disparos ($0.6253$). QNA-TR *legacy* obtiene $0.6279$, $0.4986$, $0.5978$ y $0.4953$: queda por debajo del mejor $\lambda$ fijo en los cuatro escenarios, con la mayor brecha en ideal con 64 disparos ($0.5978$ frente a $0.6253$). Un único $\lambda=0.005$ ya supera a QNA-TR en los cuatro $\mathrm{AUC}_{25}$ ($0.6291$, $0.4986$, $0.6253$, $0.4993$). QNA-v2 ($0.6291$, $0.4986$, $0.6239$, $0.4967$) corrige la mayor parte de la brecha, pero sigue por debajo de $\lambda=0.005$ en ideal 64 y ruidoso 64. En $J$ final, $\lambda$ fijo pequeño también iguala o supera a QNA-TR: $\lambda=0.001$ da $0.5714$ en ruidoso exacto y $0.5622$ en ruidoso 64, frente a $0.5642$ y $0.5550$ de QNA-TR; $\lambda=0.005$ da $0.5642$ y $0.5622$; $\lambda=0.002$ alcanza el límite de Helstrom $0.7286$ en ideal exacto en las 5 semillas.
- **Extendidos (Tabla 12).** En paridad, $\lambda=0.05$ logra el mejor $\mathrm{AUC}_{25}$ ($0.4250$) y $\lambda=0.02$ el mejor $J$ final ($0.5732$, con $\mathrm{AUC}_{25}=0.4168$), muy por encima de QNA-TR *legacy* ($0.4217$ / $0.5025$) y de PG-Adam ($0.5645$). Con $S=4$, $\lambda=0.001$–$0.005$ obtiene $\mathrm{AUC}_{25}=0.478$–$0.480$ y $J=0.565$–$0.567$, frente a $0.4525$ / $0.5532$ de QNA-TR *legacy*. Con $p=0.12$, $\lambda=0.001$ da $0.4075$ / $0.4241$, ligeramente por encima de QNA-TR ($0.4062$ / $0.4241$). Con $L=7$, $\lambda=0.01$ da el mejor $\mathrm{AUC}_{25}$ ($0.4304$) y $\lambda=0.002$ el mejor $J$ ($0.4517$), frente a $0.4280$ / $0.4493$ de QNA-TR. En estrés, $\lambda=0.02$ da el mejor $\mathrm{AUC}_{25}$ ($0.3838$) y $\lambda=0.1$ el mejor $J$ ($0.4228$), frente a $0.3809$ / $0.4236$ de QNA-TR; la diferencia en $J$ es menor que una desviación estándar ($n=3$).

En resumen, **no hay ningún escenario principal ni extendido en el que QNA-TR *legacy* tenga el mejor $\mathrm{AUC}_{25}$ de la rejilla**, y en la mayoría de los casos un único $\lambda$ fijo pequeño ($0.005$ o $0.02$) la iguala o supera en $J$ final. La conclusión de la Sección 5.1 («QNA-TR compite con el mejor QNG sin sintonización») no se sostiene: QNA-TR competía con dos anclas mal elegidas, no con una rejilla calibrada.

#### 5.7.3. FIM clásica, QNG con TR, *schedules* y QNA-v2

Las Tablas 13–14 comparan, en los mismos escenarios y flujos de datos, QNG fijo con $\lambda\in\{0.001,0.005,0.02,0.05\}$, QNA-TR *legacy*, tres variantes QNA-v2, QNG con región de confianza ($\lambda=0.02$), QNG con *schedule* coseno o exponencial ($\lambda=0.02$), FIM clásica pura (CFIM con $\lambda=0.20$ y $0.50$) y PG-Adam. Cada celda es $\mathrm{AUC}_{25}$ / $J$ final.

**Tabla 13.** Baselines justos en los escenarios principales y paridad (5 semillas; 4 en $S=4$). Celdas: $\mathrm{AUC}_{25}$ / $J$ final.

[[table:tabla13]]

**Tabla 14.** Baselines justos en $S=4$, $p=0.12$, $L=7$ y estrés ($L=5$, $p=0.08$; 3 semillas). Celdas: $\mathrm{AUC}_{25}$ / $J$ final.

[[table:tabla14]]

Observaciones:

- **QNA-v2 arregla el sesgo de QNA-TR *legacy*, pero no supera al $\lambda$ fijo.** Con SNR insesgado y $\lambda_{\max}=0.05$, $s_0=0.5$, QNA-v2 queda cerca de QNG fijo $\lambda=0.005$: en ideal 64 disparos $0.6239$ / $0.7275$ frente a $0.6253$ / $0.7124$; en ruidoso 64, $0.4967$ / $0.5622$ frente a $0.4993$ / $0.5622$; en $S=4$, $0.4741$ / $0.5655$ frente a $0.4779$ / $0.5671$; en paridad, $0.4127$ / $0.5370$ frente a $0.4135$ / $0.5277$ (aunque $\lambda=0.02$ sigue siendo mucho mejor en $J$ final: $0.5732$). La variante $\lambda_{\max}=0.02$ es casi indistinguible de QNG fijo $\lambda\approx0.005$–$0.02$, como era de esperar porque la regla apenas se separa del piso.
- **La región de confianza no aporta nada en este banco.** QNG+TR con $\lambda=0.02$ reproduce esencialmente a QNG fijo $\lambda=0.02$ ($0.6167$ / $0.7125$ frente a $0.6167$ / $0.7125$ en ideal 64; $0.4958$ / $0.5550$ en ruidoso 64; $0.4168$ / $0.5732$ en paridad). El $\eta$ medio es $1.0$: la restricción KL/Bures no se activa. La TR es una salvaguarda opcional, no un componente responsable de los resultados.
- **Los *schedules* de paso no mejoran de forma apreciable.** QNG coseno y exponencial con $\lambda=0.02$ dan valores casi idénticos a QNG fijo $\lambda=0.02$ en $\mathrm{AUC}_{25}$ y $J$ final, con $\eta$ medio $\approx0.55$ y $\approx0.46$–$0.52$ respectivamente; en $S=4$ el schedule exponencial mejora levemente el $J$ final ($0.5704$ frente a $0.5654$) pero no supera a $\lambda$ fijo $0.005$ ($0.5671$) en $\mathrm{AUC}_{25}$.
- **La FIM clásica es un baseline competitivo y barato.** CFIM $\lambda=0.20$ obtiene $J$ final $0.7201$ en ideal 64 (similar a QNG fijo), $0.5661$ en ruidoso 64 y $0.5682$ en ruidoso exacto, los mejores o segundos mejores $J$ finales de la tabla, aunque su $\mathrm{AUC}_{25}$ es mucho menor ($0.4939$, $0.4804$, $0.4830$) porque aprende más despacio al principio. En $S=4$, CFIM $\lambda=0.20$ logra $0.5672$ en $J$ final (cerca del mejor) con $\mathrm{AUC}_{25}=0.4211$. CFIM $\lambda=0.50$ es más lento aún. Esto respalda la advertencia de Sequeira et al. (2024a): la QFIM no domina a la FIM clásica, y la FIM clásica evita el coste de estimar la QFIM en hardware.
- **PG-Adam** sigue siendo el más lento en $\mathrm{AUC}_{25}$ en todos los escenarios, pero su $J$ final es competitivo en varios (p. ej., $0.7200$ en ideal 64, $0.5665$ en ruidoso 64, $0.5693$ en paridad $K=4$); su ventaja aparece en paisajes con mesetas que atrapan a los métodos geométricos (paridad, $L=2$, $K=8$).

#### 5.7.4. Validación pareada a 10 semillas y significación estadística

Para evitar la fuga de selección de las 5 semillas exploratorias, se ejecutaron 400 corridas adicionales con semillas 0–9 (las semillas 5–9 no se usaron antes) para ocho métodos en cinco escenarios: QNG fijo $\lambda\in\{0.001,0.005,0.02,0.05\}$, PG-Adam, CFIM $\lambda=0.20$, QNA-TR *legacy* y QNA-v2. La Tabla 15 resume $\mathrm{AUC}_{25}$ / $J$ final; el análisis pareado por semilla con intervalos *bootstrap* del 95 % (20.000 remuestreos) se guarda en `experiments/results/validation_10seeds_paired.txt`.

**Tabla 15.** Validación a 10 semillas (semillas 0–9; 5–9 nuevas). Celdas: $\mathrm{AUC}_{25}$ / $J$ final (media de 10 semillas).

[[table:tabla15]]

Los contrastes pareados frente a QNG fijo $\lambda=0.005$ son claros:

- **Ideal, 64 disparos:** QNA-TR *legacy* tiene $\mathrm{AUC}_{25}$ $0.0174$ menor (IC 95 % $[-0.0364,-0.0052]$; 0/10 semillas mejor); QNA-v2 queda $0.0025$ por debajo ($[-0.0043,-0.0009]$); $\lambda=0.001$ empata ($-0.0001$, $[-0.0033,+0.0020]$); PG-Adam y CFIM quedan muy por debajo ($-0.2227$ y $-0.1315$). En $J$ final, QNA-v2 y $\lambda=0.001$ están $+0.0076$–$0.0079$ por encima ($+0.0076$ con IC $[+0.0001,+0.0224]$ para $\lambda=0.001$), diferencia debida a escapar de una meseta en más semillas.
- **Ruidoso, 64 disparos:** QNA-TR *legacy* $-0.0030$ ($[-0.0047,-0.0016]$; 0/10 mejor); QNA-v2 $-0.0013$ ($[-0.0039,-0.0001]$); $\lambda=0.001$ $+0.0020$ ($[+0.0004,+0.0051]$; 10/10 mejor); CFIM $-0.0244$ ($[-0.0340,-0.0134]$). En $J$ final, CFIM $+0.0050$ ($[-0.0044,+0.0156]$), PG-Adam $+0.0042$ ($[-0.0028,+0.0141]$) y QNG fijo $\lambda=0.001$ $+0.0000$; las diferencias no son significativas salvo el empate exacto entre $\lambda=0.001$ y $\lambda=0.005$.
- **Ruidoso, gradiente exacto:** QNA-TR *legacy* y QNA-v2 coinciden con $\lambda=0.005$ (con SNR infinita la regla cae en $\lambda_{\min}$; diferencia $0.0000$); $\lambda=0.001$ tiene $+0.0012$ de $\mathrm{AUC}_{25}$ ($[+0.0003,+0.0028]$); PG-Adam y CFIM quedan $-0.1527$ y $-0.0237$ por debajo en $\mathrm{AUC}_{25}$. En $J$ final, CFIM $+0.0041$ ($[-0.0054,+0.0166]$) y PG-Adam $+0.0038$ ($[-0.0112,+0.0186]$) no son significativos.
- **Paridad:** QNA-TR *legacy* $+0.0025$ en $\mathrm{AUC}_{25}$ ($[-0.0043,+0.0144]$) y $-0.0126$ en $J$ final ($[-0.0378,+0.0000]$) frente a $\lambda=0.005$; $\lambda=0.02$ tiene $+0.0227$ en $J$ final ($[-0.0001,+0.0590]$); $\lambda=0.05$ $+0.0043$ en $\mathrm{AUC}_{25}$. Ninguna diferencia es concluyente con 10 semillas, pero QNA-TR *legacy* no muestra ventaja.
- **$S=4$:** QNA-TR *legacy* $-0.0304$ en $\mathrm{AUC}_{25}$ ($[-0.0433,-0.0161]$; 1/10 mejor) y $-0.0042$ en $J$ final ($[-0.0178,+0.0045]$); QNA-v2 $-0.0023$ ($[-0.0069,+0.0045]$); $\lambda=0.005$ es el mejor $\mathrm{AUC}_{25}$ ($0.4670$), con $\lambda=0.001$ y $0.02$ dentro de $0.0022$; CFIM $-0.0460$ ($[-0.0647,-0.0279]$).

La validación a 10 semillas confirma que la conclusión negativa no es un artefacto de las 5 semillas: **QNA-TR *legacy* es significativamente peor que QNG fijo $\lambda=0.005$ en $\mathrm{AUC}_{25}$ en ideal 64, ruidoso 64 y $S=4$**, y QNA-v2, aunque corrige el sesgo, no supera al $\lambda$ fijo. Las diferencias en $J$ final entre métodos de gradiente natural son en su mayoría menores que la variabilidad entre semillas y están dominadas por eventos de escape de mesetas.

#### 5.7.5. Verificación de la cota teórica en una cuadrática controlada

Para comprobar el Teorema 1 y el Corolario 1 con constantes conocidas se simula $J(\theta)=J^\star-\frac{\mu_{\mathrm{PL}}}{2}\|\theta-\theta^\star\|^2$ con $M=\mu I$, $\mu=\mu_{\mathrm{PL}}=L=1$ y $\eta=1/L=1$; el ruido de gradiente tiene varianza total $\sigma_M^2=\sigma^2/N_{\mathrm{sh}}$ y la desigualdad PL se cumple con igualdad. Con $\delta_0=1$, $K=300$ y 20.000 trayectorias Monte Carlo (`test_theory_quadratic.py`):

- Sin amortiguar ($\lambda=0$, $\tilde\mu=1$), la brecha empírica $\mathbb{E}[J^\star-J_K]$ es $0.1269$, $0.0311$, $0.00785$ y $0.00194$ para $N_{\mathrm{sh}}=4,16,64,256$, frente a la cota $0.125$, $0.03125$, $0.00781$ y $0.00195$ (cociente empírico/piso $1.015$, $0.995$, $1.005$, $0.994$): la cota es ajustada y se cumple.
- Con amortiguación ($\lambda=0.5$, $\tilde\mu=2/3$; $\lambda=2$, $\tilde\mu=1/3$), la brecha empírica es mucho menor que la cota ($0.0617$ frente a $0.1875$ y $0.0252$ frente a $0.375$ para $N_{\mathrm{sh}}=4$), y escala proporcionalmente a $1/N_{\mathrm{sh}}$ en todos los casos. La cota amortiguada es conservadora pero válida, y confirma el escalamiento del piso con $\tilde\mu$ y con $\sigma_M^2$.

#### 5.7.6. Sondas de seguimiento: $K=8$ y $L=2$

Dos sondas adicionales (`run_probes.py`, 17 ejecuciones) aclaran los puntos señalados en la revisión:

- **$K=8$:** el límite de Helstrom para tres copias de los 8 estados de fase es $P_{\mathrm{succ}}^\star\approx0.466506$ (autovalores de Gram $3,3,1,1,0,0,0,0$). Con la semilla 0 y 600 iteraciones, $L=3$ satura en $J\approx0.277$ para PG-Adam, QNG $\lambda=0.005$ y QNA-v2; $L=5$ alcanza $J\approx0.300$ para los tres. El estancamiento en $J\approx0.27$–$0.30$ no se debe al número de iteraciones (a las 160 ya estaba en $0.277$–$0.299$), sino al ansatz y a la dificultad de la tarea; las diferencias de $J$ final entre métodos en la Tabla 9 no son interpretables como una medida limpia del optimizador.
- **$L=2$:** con la semilla 0, PG-Adam alcanza $J=0.4258$ tras 800 iteraciones, mientras QNG $\lambda=0.005$ y QNA-TR *legacy* permanecen en $J=0.3890$ tras 500. En 8 reinicios aleatorios con PG-Adam (300 iteraciones), 6/8 alcanzan $J\approx0.426$ y 2/8 quedan en $J\approx0.389$. El circuito $L=2$ no es simplemente «poco expresivo»: tiene al menos dos mesetas, y el gradiente natural se atasca en la inferior mientras PG-Adam escapa en la mayoría de los reinicios. Es un problema de paisaje/optimización, no solo de expresividad.

#### 5.7.7. Cambio de recompensa con baselines justos

La Tabla 16 repite el entorno no estacionario de la Sección 5.6.3 (cambio en $k=80$) con QNG fijo $\lambda=0.001,0.005,0.02,0.05$, CFIM $\lambda=0.20$, PG-Adam, QNA-TR *legacy* y QNA-v2, todos con las mismas semillas y flujos de disparos.

**Tabla 16.** Cambio de recompensa en $k=80$: comparación justa (5 semillas). La recuperación se mide como pasos hasta alcanzar el 90 % del nivel previo.

[[table:tabla16]]

El resultado es claro: **todos los $\lambda$ fijos pequeños recuperan el 90 % del nivel previo en 14.4–15.2 pasos**, igual que QNA-TR *legacy* (14.2) y QNA-v2 (14.0); el $\mathrm{AUC}_{50}$ posterior es $0.4882$–$0.4913$ para los $\lambda$ fijos, $0.4897$ para QNA-TR *legacy* y $0.4929$ para QNA-v2. QNG $\lambda=0.30$ tarda 18.8 pasos, CFIM $\lambda=0.20$ 18.8 pasos y PG-Adam 44.2 pasos. La caída de la amortiguación de QNA-TR de 0.082 a 0.023 es real y coherente con la regla (14), pero **no produce una ventaja de recuperación frente a un $\lambda$ fijo pequeño**: la velocidad de recuperación depende de tener un paso pequeño y de la presencia de un gradiente grande tras el cambio, no de la adaptación.

#### 5.7.8. Qué queda de la tesis de QNA-TR

En conjunto, la comparación justa obliga a reformular la tesis del trabajo:

- La geometría de la información **sí** acelera el aprendizaje temprano frente a métodos de primer orden: el $\mathrm{AUC}_{25}$ de QNG fijo es $0.50$–$0.63$ frente a $0.32$–$0.41$ de PG-Adam en los escenarios principales, y la ventaja se mantiene en la validación a 10 semillas (p. ej., $0.6222$ frente a $0.3996$ en ideal 64; $0.5054$ frente a $0.3498$ en ruidoso 64). Esto es consistente con Stokes et al. (2020), Meyer et al. (2023) y Atif et al. (2022).
- La **amortiguación adaptativa por SNR** no demuestra ventaja en este banco: QNA-TR *legacy* es peor que un $\lambda$ fijo pequeño en $\mathrm{AUC}_{25}$ en todos los escenarios principales y en la mayoría de los extendidos, y QNA-v2 (con SNR insesgado) se acerca al $\lambda$ fijo pero no lo supera. El motivo principal es identificable: el estimador de SNR por mitades tiene un piso de ruido $\approx1$ que sesga la regla hacia una amortiguación excesiva, y una vez corregido el sesgo la regla apenas se aparta del piso $\lambda_{\min}$.
- La **región de confianza** no se activa en este banco y no mejora el rendimiento; su papel es el de salvaguarda opcional. El nombre QNA-TR se conserva por continuidad con las versiones previas, pero el trabajo no aporta evidencia de que la TR sea útil aquí.
- La **FIM clásica** es un baseline competitivo en $J$ final (y más barato de estimar), y PG-Adam es más robusto en paisajes con mesetas profundas ($L=2$, paridad, $K=8$), aunque mucho más lento al principio y tras un cambio de recompensa.

Por tanto, la contribución defendible de este trabajo es un **estudio crítico y reproducible** que muestra cuándo una regla adaptativa popular no aporta ventaja, un **diagnóstico del estimador de SNR**, una **cota teórica válida para amortiguación acotada** (no para el algoritmo adaptativo) y un **banco de pruebas abierto** con el que futuras reglas adaptativas —incluidas las de Atif et al. (2022) y Alwan et al. (2026)— puedan compararse de forma justa.

## 6. Discusión

### 6.1. Interpretación de los resultados

El estudio aporta evidencia sólida de que la geometría de la información acelera el aprendizaje temprano de políticas cuánticas con presupuesto finito de disparos. En el escenario ideal con 64 disparos y 10 semillas, QNG fijo con $\lambda=0.005$ obtiene $\mathrm{AUC}_{25}=0.6222$ frente a $0.3996$ de PG-Adam; en el escenario ruidoso con 64 disparos, $0.5034$ frente a $0.3498$; en $S=4$, $0.4670$ frente a $0.3420$. Esta ventaja es consistente con Stokes et al. (2020), Meyer et al. (2023) y Atif et al. (2022) y se mantiene en todos los escenarios principales.

La conclusión central es, sin embargo, **negativa respecto de la amortiguación adaptativa por SNR**. La comparación inicial de la Sección 5.1 solo usaba dos anclas de $\lambda$ fijo ($0.05$ y $0.30$), y frente a ellas QNA-TR parecía competitivo. La rejilla densa de la Sección 5.7.2 muestra que un $\lambda$ fijo pequeño ($\approx0.001$–$0.02$) con una sola configuración iguala o supera a QNA-TR en $\mathrm{AUC}_{25}$ en los cuatro escenarios principales y en la mayoría de los extendidos; en la validación a 10 semillas, QNA-TR *legacy* es significativamente peor que $\lambda=0.005$ en ideal 64 ($-0.0174$, IC $[-0.0364,-0.0052]$), ruidoso 64 ($-0.0030$, $[-0.0047,-0.0016]$) y $S=4$ ($-0.0304$, $[-0.0433,-0.0161]$). El diagnóstico es claro: el estimador de SNR por mitades (13) tiene un piso de ruido $\approx1$, de modo que con $s_0=1$ y $\lambda_{\max}=0.5$ la regla se queda en $\lambda_{\mathrm{rel}}\approx0.2$ durante la meseta; en la práctica QNA-TR se comporta como dos amortiguaciones casi fijas ($0.005$ con gradiente exacto, $\approx0.2$ con disparos), y la segunda es demasiado conservadora para este banco. La variante QNA-v2 con SNR insesgado (13b) reduce el sesgo y recupera el rendimiento del $\lambda$ fijo pequeño, pero no lo supera. La adaptación tampoco aporta ventaja en el cambio de recompensa: cualquier $\lambda$ fijo pequeño recupera en 14.4–15.2 pasos, igual que QNA-TR *legacy* (14.2) y QNA-v2 (14.0).

Los demás componentes del marco tampoco muestran una ventaja empírica en este banco. La región de confianza no se activa ($\eta$ medio $\approx1.0$) y QNG+TR reproduce a QNG fijo; los *schedules* coseno y exponencial no mejoran sustancialmente al $\lambda$ fijo; y la FIM clásica pura (CFIM $\lambda=0.20$) obtiene $J$ final competitivo ($0.7201$ en ideal 64, $0.5661$ en ruidoso 64, $0.5682$ en ruidoso exacto) aunque aprende más despacio, en línea con la advertencia de Sequeira et al. (2024a). El perfil cualitativo de los modelos sigue siendo informativo: el QNG con $\lambda$ pequeño es el especialista en velocidad temprana; el QNG conservador ($\lambda=0.30$) es más lento y no domina en $J$ final; PG-Adam es el más lento al principio y en la recuperación, pero el más robusto en paisajes con mesetas profundas ($L=2$, paridad, $K=8$); y QNA-TR *legacy* se vuelve demasiado prudente con disparos. Estas conclusiones son más útiles y defendibles que la tesis inicial de superioridad adaptativa.

El alcance de la teoría debe leerse con la misma honestidad. El Teorema 1 y el Corolario 1 son correctos, pero se aplican a **cualquier** amortiguación acotada $0\le\lambda_k\le\bar\lambda$ con paso $\eta=1/L$; no usan la regla (14) ni demuestran una ventaja adaptativa. La Proposición 1 es un ejercicio de multiplicadores de Lagrange y el Lema 2 es cálculo elemental. La verificación en la cuadrática controlada (Sección 5.7.5) confirma que la cota es ajustada sin amortiguar y conservadora con amortiguación, y que el piso escala como $\sigma_M^2/(2\tilde\mu)$; no estima las constantes en el problema PQC. Las correcciones de la revisión (resto $O(\|d\|^2)$ en el Lema 1 y sesgo $O(1/S)$ en la línea base de (28)) refuerzan la precisión formal sin cambiar las conclusiones.

Finalmente, el posicionamiento frente a la literatura debe ser modesto. Atif et al. (2022) ya propusieron QNG adaptativo con búsqueda de línea de Armijo y convergencia demostrada, y Alwan et al. (2026) una formulación de región de confianza del QNG amortiguado con regla de *gain ratio*; TRPO (Schulman et al., 2015), Levenberg–Marquardt (Levenberg, 1944; Marquardt, 1963) y K-FAC (Martens y Grosse, 2015) son los marcos clásicos de referencia, y Giwa et al. (2026) aplican precondicionamiento de Fisher a un *policy gradient* cuántico-inspirado. Nuestra contribución no es una nueva garantía adaptativa, sino un **estudio crítico y reproducible** que muestra que una regla adaptativa popular no supera a un $\lambda$ fijo calibrado en este banco, identifica el sesgo del estimador de SNR como causa principal y deja un marco de evaluación abierto para comparar futuras reglas adaptativas.

### 6.2. Limitaciones y amenazas a la validez

Este es un trabajo inicial y sus conclusiones deben interpretarse con cautela. Las principales limitaciones son:

1. **Tamaño y alcance del banco de pruebas.** Todos los escenarios, incluidos los extendidos, usan 3 qubits y entre 12 y 42 parámetros. Aunque el problema tiene estructura cuántica genuina y un límite de Helstrom conocido, no representa problemas de gran escala, MDPs de horizonte largo, observaciones parciales ni tareas continuas. Los resultados no demuestran ventaja cuántica ni escalabilidad.
2. **QFIM exacta en simulación.** Todos los métodos de gradiente natural reciben la QFIM exacta del estado ruidoso (calculada por descomposición espectral de la matriz de densidad de $8\times 8$). En hardware, la QFIM debe estimarse con un número finito de circuitos, con un coste que puede ser $O(P^2)$ preparaciones (o $O(P)$ con técnicas aleatorias o de Broyden). El coste de la QFIM no se incluye en las curvas de disparos; por tanto, las comparaciones miden la eficiencia de optimización *dado* el acceso a la métrica, no el coste total en hardware. Meyer et al. (2023) reportan una sobrecarga de solo $\approx4\%$ en su configuración de 12 qubits con *parameter-shift*, pero esto depende del ansatz y del esquema de estimación. Además, la FIM clásica pura (CFIM) es competitiva en $J$ final sin ese coste, lo que hace más relevante la comparación de coste total.
3. **Modelo de gradiente, ruido y coste no contabilizado.** El estimador REINFORCE usa la derivada analítica de la política del simulador; en hardware, la regla de desplazamiento de parámetros introduce circuitos adicionales y su propio ruido. La línea base por contexto se estima con las mismas muestras que el gradiente, lo que introduce un sesgo de orden $1/h$ ($\approx3\%$ con $S=64$); es pequeño y asintóticamente desaparece, pero conviene eliminarlo con *leave-one-out* en trabajos futuros. El modelo de ruido es depolarizante local aplicado después de cada capa; no incluye ruido de lectura, *crosstalk*, deriva temporal ni ruido correlacionado. No se usan técnicas de mitigación de errores (Temme et al., 2017) que podrían cambiar el piso de ruido. Además, las evaluaciones de política exactas usadas para el diagnóstico y para el retroceso de la línea de búsqueda no se contabilizan en el presupuesto de disparos; el retroceso se activó poco ($\eta_k$ medio $\approx0.92$–$1.0$), pero en hardware su coste debería incluirse.
4. **Supuestos teóricos fuertes y alcance limitado.** La Hipótesis 1(1) ($\mu>0$) y la condición PL (21) no se cumplen en paisajes con *barren plateaus* ni en presencia de múltiples mesetas subóptimas, como las observadas en una semilla. El teorema describe convergencia local y el piso de ruido, no la probabilidad de encontrar el óptimo global, y **no cubre la regla adaptativa (14)**: es una cota para gradiente natural con amortiguación acotada y paso $\eta=1/L$. Las constantes $L,\mu,\mu_{\mathrm{PL}},\sigma_M^2$ no se estiman en el problema PQC; solo se verifican en la cuadrática controlada. Además, la cota de ruido $\mathbb{E}\|\hat g-g\|^2\le\sigma^2/N_{\mathrm{sh}}$ es una idealización: la varianza real depende de la política, de la línea base y del contexto.
5. **Muestras y comparaciones múltiples.** La validación principal de la Sección 5.7.4 usa 10 semillas, pero la suite inicial y los barridos extendidos usan 4–5 semillas y la prueba de estrés 3. Aunque se reportan intervalos *bootstrap* pareados del 95 % para la validación, no se aplicó corrección por comparaciones múltiples ni se pre-registró una métrica primaria; los contrastes múltiples deben interpretarse como exploratorios. Las diferencias de $J$ final entre métodos de gradiente natural son a menudo menores que una desviación estándar y están dominadas por eventos de escape de mesetas.
6. **Diseño del ansatz y de la medición.** El observable 2-local y el tamaño reducido del circuito evitan las *barren plateaus* severas en este banco de pruebas; sin embargo, el ansatz hardware-efficient no está libre de ellas en general. Los resultados no deben extrapolarse a políticas con particiones no contiguas/de paridad o ansätze muy expresivos y profundos, donde la literatura predice dificultades de entrenamiento (Cerezo et al., 2021b; Sequeira et al., 2024b). La tarea $K=8$ y el caso $L=2$ muestran que el paisaje y el ansatz pueden dominar el resultado final más que el optimizador.
7. **Sin hardware real.** No se ejecutó en un procesador cuántico. Las conclusiones sobre ruido y disparos son válidas dentro del modelo simulado, pero la traslación a hardware requiere validación experimental.

### 6.3. Trabajo futuro

Las líneas naturales de continuación son:

- **Teoría para amortiguación adaptativa:** demostrar cotas que usen explícitamente $\lambda_k(\mathrm{SNR}_k)$ —por ejemplo, bajo sumabilidad de $\lambda_k$, análisis tipo AdaGrad/PL o condiciones de Kurdyka–Łojasiewicz—, o usar amortiguación por autovalores (James–Stein/*empirical Bayes*) en lugar de un escalar. También medir $L,\mu,\mu_{\mathrm{PL}},\sigma_M^2$ en problemas controlados de mayor dimensión y estudiar el efecto de la adaptación en la probabilidad de escapar de mesetas.
- **Estimación realista de la QFIM y coste total:** implementar y comparar estimación por bloques (Stokes et al., 2020; Meyer et al., 2023), *random natural gradient* (Kolotouros y Wallden, 2024), actualizaciones de Broyden/qBang (Fitzek et al., 2024) o *shadow tomography* con presupuesto de disparos explícito (iteraciones × circuitos × disparos), y contrastarlas con la FIM clásica pura. En este trabajo la QFIM es exacta y gratuita en las curvas, lo que favorece artificialmente a los métodos geométricos.
- **Circuitos y tareas más difíciles:** evaluar en 4–8 qubits, MDPs de horizonte $H\ge2$, políticas con memoria cuántica, control cuántico y tareas con recompensas dispersas; dilucidar si el estancamiento en $K=8$ y la meseta de $L=2$ se deben al ansatz, a la medición o al optimizador; incluir un análisis sistemático de la región de confianza cuando $\varepsilon_{\mathrm{TR}}$ y $\delta_{\mathrm{FS}}$ sean restrictivos.
- **Hardware y mitigación de errores:** validar en hardware NISQ con mitigación de errores (Temme et al., 2017), comparar la QFIM de SLD con aproximaciones de Hilbert–Schmidt (Koczor y Benjamin, 2022) y estudiar la interacción entre la amortiguación adaptativa y el ruido no depolarizante.
- **Extensiones del objetivo:** incorporar explícitamente el coste de recursos cuánticos y el riesgo en el objetivo (por ejemplo, penalizaciones de Lipschitz como en Meyer et al., 2024b, o métricas CVaR), y analizar cómo cambia la geometría natural bajo esos términos.
- **Agentes totalmente cuánticos:** conectar el marco con algoritmos de QRL que usan oráculos cuánticos del entorno (Xu y Aggarwal, 2025), donde la complejidad de muestra y el sesgo de truncamiento tienen otra estructura, y explorar si la amortiguación adaptativa basada en SNR puede combinar con estimadores cuánticos deterministas.

---

## 7. Conclusiones

Se ha estudiado, teórica y empíricamente, si la amortiguación adaptativa por SNR aporta una ventaja real en gradientes naturales de políticas cuánticas ruidosas. El marco combina la QFIM, la información de Fisher de la política, una regla de amortiguación adaptativa y una región de confianza KL/Bures opcional. Se demuestran propiedades de ascenso máximo, una ley de amortiguación óptima en el caso escalar y una cota de convergencia lineal hasta un piso de ruido $\sigma_M^2/(2\tilde\mu)$ para **cualquier amortiguación acotada** con paso $\eta=1/L$; esta cota no usa la regla adaptativa y se verifica en una cuadrática controlada.

La evidencia experimental es mixta y en buena parte negativa. En un *bandit* de discriminación de fases cuánticas con 3 qubits y 1.755 ejecuciones: (i) la geometría de la información acelera el aprendizaje temprano frente a métodos de primer orden (QNG fijo $\lambda=0.005$: $\mathrm{AUC}_{25}=0.6222$ frente a $0.3996$ de PG-Adam en ideal con 64 disparos, con 10 semillas); (ii) el estimador de SNR por mitades tiene un piso de ruido $\approx1$ que sesga la regla adaptativa hacia una amortiguación excesiva; (iii) un $\lambda$ fijo pequeño ($\approx0.001$–$0.02$) con una sola configuración iguala o supera a QNA-TR en $\mathrm{AUC}_{25}$ en todos los escenarios principales y en la mayoría de los extendidos, y QNA-TR *legacy* es significativamente peor que $\lambda=0.005$ en ideal 64, ruidoso 64 y $S=4$ con 10 semillas; (iv) una variante con SNR insesgado (QNA-v2) corrige la mayor parte de la brecha pero no supera al $\lambda$ fijo; (v) la región de confianza no se activa, los *schedules* no mejoran sustancialmente y la FIM clásica es competitiva en $J$ final; y (vi) la recuperación tras un cambio de recompensa es igual de rápida con $\lambda$ fijo pequeño que con QNA-TR.

La contribución defendible es, por tanto, un estudio crítico y reproducible que documenta cuándo una regla adaptativa popular no aporta ventaja, un diagnóstico del sesgo del estimador de SNR, una cota válida para amortiguación acotada y un banco de pruebas abierto para comparar futuras reglas adaptativas —incluidas las de Atif et al. (2022) y Alwan et al. (2026)— de forma justa. El coste de estimar la QFIM, el salto a más qubits y a MDPs de horizonte largo, el hardware real y una teoría que cubra explícitamente la adaptación quedan como trabajo futuro.

---

## Disponibilidad de código y datos

Todo el material reproducible se encuentra en el directorio del proyecto:

- `experiments/quantum_policy.py`: simulador de políticas cuánticas, QFIM de SLD, FIM de política, estimador REINFORCE y tareas extendidas ($K=8$ y recompensa desplazada).
- `experiments/optimizers.py`: PG-SGD, PG-Adam, QNG fijo, CFIM y QNA-TR/QNA-v2 (con soporte de cambios de recompensa, SNR *ratio*/insesgado y *schedules* de paso); los valores por defecto coinciden con la configuración del artículo.
- `experiments/run_experiments.py`, `run_supplementary.py`, `run_extended_experiments.py`: suites inicial, suplementaria y extendida.
- `experiments/run_lambda_grid.py`, `run_fair_baselines.py`, `run_validation_10seeds.py`, `run_shift_fair.py`, `run_probes.py`: rejilla densa de $\lambda$, baselines justos, validación a 10 semillas, cambio de recompensa justo y sondas de $K=8$/$L=2$.
- `experiments/test_simulator.py`, `test_theory.py`, `test_theory_quadratic.py`, `test_reward_events.py`, `test_snr_estimator.py`: verificaciones numéricas (gradientes, QFIM pura y mixta, Bures, Helstrom $K=4$ y $K=8$, cota en cuadrática, eventos de recompensa y estimador de SNR).
- `experiments/analyze_extended.py`, `analyze_validation.py`: análisis derivado y diferencias pareadas con intervalos *bootstrap*.
- `experiments/results/`: resultados crudos (`raw_results.json`, `supplementary_results.json`, `extended_results.json`, `lambda_grid_results.json`, `fair_baselines_results.json`, `validation_10seeds_results.json`, `shift_fair_results.json`, `probes_results.json`), resúmenes, análisis y registros de pruebas y auditoría.
- `paper/figures/` y `paper/tables/`: figuras y tablas generadas automáticamente; `research/literature_notes.md`: notas de verificación bibliográfica.

Para reproducir: `/usr/bin/python3 experiments/test_simulator.py`, `test_theory.py`, `test_theory_quadratic.py`, `test_reward_events.py`, `test_snr_estimator.py`; después `run_experiments.py`, `run_supplementary.py`, `run_extended_experiments.py`, `run_lambda_grid.py`, `run_fair_baselines.py`, `run_validation_10seeds.py`, `run_shift_fair.py`, `run_probes.py`; y finalmente `analyze_extended.py`, `analyze_validation.py`, `make_tables.py`, `make_fair_tables.py`, `make_figures.py`, `audit_paper.py` y `build_paper.py`. El entorno utilizado es Python 3.9 con NumPy 2.0.2; no se requieren bibliotecas cuánticas externas. Las figuras y el PDF se generan con `rsvg-convert` y Chrome headless usando MathJax local.
---

## Referencias

Alwan, N. A., Obaiys, S. J., Al-Saidi, N. M. G., & Chadli, R. (2026). A trust optimization region of the quantum natural gradient for the large damping domain. In *Computational Science and Its Applications – ICCSA 2026 Workshops* (pp. 284–300). Springer. https://doi.org/10.1007/978-3-032-30497-1_18

Amari, S. (1998). Natural gradient works efficiently in learning. *Neural Computation*, 10(2), 251–276. https://doi.org/10.1162/089976698300017746

Atif, T. A., Chukwu, U., Berwald, J., & Dridi, R. (2022). Quantum natural gradient with efficient backtracking line search. *arXiv preprint* arXiv:2211.00615. https://arxiv.org/abs/2211.00615

Bharti, K., Cervera-Lierta, A., Kyaw, T. H., Haug, T., Alperin-Lea, S., Anand, A., Degroote, M., Heimonen, H., Kottmann, J. S., Menke, T., Mok, W.-K., Sim, S., Kwek, L.-C., & Aspuru-Guzik, A. (2022). Noisy intermediate-scale quantum (NISQ) algorithms. *Reviews of Modern Physics*, 94, 015004. https://doi.org/10.1103/RevModPhys.94.015004

Cerezo, M., Arrasmith, A., Babbush, R., Benjamin, S. C., Endo, S., Fujii, K., McClean, J. R., Mitarai, K., Yuan, X., Cincio, L., & Coles, P. J. (2021a). Variational quantum algorithms. *Nature Reviews Physics*, 3, 625–644. https://doi.org/10.1038/s42254-021-00348-9

Cerezo, M., Sone, A., Volkoff, T., Cincio, L., & Coles, P. J. (2021b). Cost function dependent barren plateaus in shallow parametrized quantum circuits. *Nature Communications*, 12, 1791. https://doi.org/10.1038/s41467-021-21728-w

Dunjko, V., Taylor, J. M., & Briegel, H. J. (2016). Quantum-enhanced machine learning. *Physical Review Letters*, 117, 130501. https://doi.org/10.1103/PhysRevLett.117.130501

Fitzek, D., Jonsson, R. S., Dobrautz, W., & Schäfer, C. (2024). Optimizing variational quantum algorithms with qBang: Efficiently interweaving metric and momentum to navigate flat energy landscapes. *Quantum*, 8, 1313. https://doi.org/10.22331/q-2024-04-09-1313

Giwa, O., Mohsin, M. A., Adesola, F. J., & Jamshed, M. A. (2026). QPPG: Quantum-preconditioned policy gradient for link adaptation in Rayleigh fading channels. *IEEE Wireless Communications Letters*. https://doi.org/10.1109/LWC.2026.3694465

Haug, T., & Kim, M. S. (2021). Optimal training of variational quantum algorithms without barren plateaus. *arXiv preprint* arXiv:2104.14543. https://arxiv.org/abs/2104.14543

Jerbi, S., Gyurik, C., Marshall, S. C., Briegel, H. J., & Dunjko, V. (2021). Parametrized quantum policies for reinforcement learning. *Advances in Neural Information Processing Systems*, 34, 28362–28375. https://arxiv.org/abs/2103.05577

Kakade, S. M. (2001). A natural policy gradient. *Advances in Neural Information Processing Systems*, 14.

Kaldari, J., Tariq, S., Al-Kuwari, S., Chen, S. Y.-C., Chatzinotas, S., & Shin, H. (2025). Quantum reinforcement learning: Recent advances and future directions. *arXiv preprint* arXiv:2510.14595. https://arxiv.org/abs/2510.14595

Koczor, B., & Benjamin, S. C. (2022). Quantum natural gradient generalized to noisy and nonunitary circuits. *Physical Review A*, 106, 062416. https://doi.org/10.1103/PhysRevA.106.062416

Kolotouros, I., & Wallden, P. (2024). Random natural gradient. *Quantum*, 8, 1503. https://doi.org/10.22331/q-2024-10-22-1503

Levenberg, K. (1944). A method for the solution of certain non-linear problems in least squares. *Quarterly of Applied Mathematics*, 2(2), 164–168. https://doi.org/10.1090/qam/10666

Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear parameters. *Journal of the Society for Industrial and Applied Mathematics*, 11(2), 431–441. https://doi.org/10.1137/0111030

Martens, J., & Grosse, R. (2015). Optimizing neural networks with Kronecker-factored approximate curvature. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)* (PMLR 37, pp. 2408–2417). https://proceedings.mlr.press/v37/martens15.html

McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications*, 9, 4812. https://doi.org/10.1038/s41467-018-07090-4

Meyer, N., Scherer, D. D., Plinge, A., Mutschler, C., & Hartmann, M. J. (2023). Quantum natural policy gradients: Towards sample-efficient reinforcement learning. In *2023 IEEE International Conference on Quantum Computing and Engineering (QCE)* (Vol. 2, pp. 36–41). https://doi.org/10.1109/QCE57702.2023.10181

Meyer, N., Ufrecht, C., Periyasamy, M., Scherer, D. D., Plinge, A., & Mutschler, C. (2024a). A survey on quantum reinforcement learning. *arXiv preprint* arXiv:2211.03464v2. https://arxiv.org/abs/2211.03464

Meyer, N., Berberich, J., Mutschler, C., & Scherer, D. D. (2024b). Robustness and generalization in quantum reinforcement learning via Lipschitz regularization. *arXiv preprint* arXiv:2410.21117. https://arxiv.org/abs/2410.21117

Preskill, J. (2018). Quantum computing in the NISQ era and beyond. *Quantum*, 2, 79. https://doi.org/10.22331/q-2018-08-06-79

Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., & Killoran, N. (2019). Evaluating analytic gradients on quantum hardware. *Physical Review A*, 99, 032331. https://doi.org/10.1103/PhysRevA.99.032331

Schulman, J., Levine, S., Abbeel, P., Jordan, M., & Moritz, P. (2015). Trust region policy optimization. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)* (PMLR 37, pp. 1889–1897). https://proceedings.mlr.press/v37/schulman15.html

Sequeira, A., Santos, L. P., & Barbosa, L. S. (2023). Policy gradients using variational quantum circuits. *Quantum Machine Intelligence*, 5, 18. https://doi.org/10.1007/s42484-023-00101-8

Sequeira, A., Santos, L. P., & Barbosa, L. S. (2024a). On quantum natural policy gradients. *IEEE Transactions on Quantum Engineering*, 5, 1–11. https://doi.org/10.1109/TQE.2024.3418094

Sequeira, A., Santos, L. P., & Barbosa, L. S. (2024b). Trainability issues in quantum policy gradients. *Machine Learning: Science and Technology*, 5, 035037. https://doi.org/10.1088/2632-2153/ad6830

Stokes, J., Izaac, J., Killoran, N., & Carleo, G. (2020). Quantum natural gradient. *Quantum*, 4, 269. https://doi.org/10.22331/q-2020-05-25-269

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.

Temme, K., Bravyi, S., & Gambetta, J. M. (2017). Error mitigation for short-depth quantum circuits. *Physical Review Letters*, 119, 180509. https://doi.org/10.1103/PhysRevLett.119.180509

Wang, S., Fontana, E., Cerezo, M., Sharma, K., Sone, A., Cincio, L., & Coles, P. J. (2021). Noise-induced barren plateaus in variational quantum algorithms. *Nature Communications*, 12, 6961. https://doi.org/10.1038/s41467-021-27045-6

Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3), 229–256. https://doi.org/10.1007/BF00992696

Xu, Y., & Aggarwal, V. (2025). Accelerating quantum reinforcement learning with a quantum natural policy gradient based approach. In *Proceedings of the 42nd International Conference on Machine Learning (ICML)* (PMLR 267, pp. 69059–69077). https://arxiv.org/abs/2501.16243
