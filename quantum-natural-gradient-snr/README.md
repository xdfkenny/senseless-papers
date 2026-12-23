# Amortiguación adaptativa por SNR en gradientes naturales de políticas cuánticas ruidosas

**Borrador de investigación v0.4 — 22 de diciembre de 2026**

Este repositorio contiene un estudio teórico y empírico sobre optimización de políticas cuánticas parametrizadas (PQC) en entornos ruidosos con presupuesto finito de disparos. La pregunta central es si una regla de amortiguación adaptativa basada en la relación señal–ruido (SNR) aporta una ventaja real frente a una amortiguación fija bien calibrada en el gradiente natural cuántico.

## Resultado principal (v0.4)

- **La geometría sí acelera el aprendizaje temprano.** En la validación a 10 semillas, QNG fijo con $\lambda=0.005$ obtiene $\mathrm{AUC}_{25}=0.6222$ frente a $0.3996$ de PG-Adam en ideal con 64 disparos, y $0.5034$ frente a $0.3498$ en ruidoso con 64 disparos.
- **La amortiguación adaptativa por SNR no demuestra ventaja en este banco.** Con una rejilla densa de $\lambda$ fijo ($0.001$–$0.5$, $\eta=1$), un $\lambda$ fijo pequeño ($\approx0.001$–$0.02$) iguala o supera a QNA-TR en $\mathrm{AUC}_{25}$ en **todos** los escenarios principales y extendidos. En la validación a 10 semillas, QNA-TR *legacy* es significativamente peor que $\lambda=0.005$ en ideal 64 ($-0.0174$, IC 95 % $[-0.0364,-0.0052]$), ruidoso 64 ($-0.0030$, $[-0.0047,-0.0016]$) y $S=4$ ($-0.0304$, $[-0.0433,-0.0161]$).
- **Causa identificada:** el estimador de SNR por mitades $\|\bar g\|/\sqrt{\hat\Sigma^2}$ tiene un piso de ruido $\approx1$ (media 1.03 con señal nula en `test_snr_estimator.py`), por lo que con $s_0=1,\lambda_{\max}=0.5$ la regla queda en $\lambda_{\mathrm{rel}}\approx0.2$ durante la meseta. La variante QNA-v2 con SNR insesgado ($\sqrt{\max(g^{(1)\top}g^{(2)},0)/\hat\Sigma^2}$) corrige la brecha pero no supera al $\lambda$ fijo.
- **Otros componentes:** la región de confianza no se activa ($\eta$ medio $\approx1$); QNG+TR y los *schedules* coseno/exponencial no mejoran sustancialmente al QNG fijo; la FIM clásica pura (CFIM $\lambda=0.20$) es competitiva en $J$ final ($0.7201$ en ideal 64, $0.5661$ en ruidoso 64) aunque más lenta al inicio; PG-Adam es el más lento pero el más robusto en paisajes con mesetas ($L=2$, paridad, $K=8$).
- **Teoría:** el Teorema 1 y el Corolario 1 son correctos, pero son una cota para **cualquier amortiguación acotada** $0\le\lambda_k\le\bar\lambda$ con paso $\eta=1/L$ (piso $\sigma_M^2/(2\tilde\mu)$, $\tilde\mu=\mu_{\mathrm{PL}}/(1+\bar\lambda/\mu)$); **no usan ni demuestran ventaja de la regla adaptativa**. Se verifican en una cuadrática controlada.

## Entregables

| Archivo | Descripción |
|---|---|
| **`paper/main.pdf`** | **Manuscrito v0.4 (34 páginas, en español), listo para lectura.** |
| `paper/main.md` | Fuente Markdown con matemáticas LaTeX. |
| `paper/main.html` | HTML con MathJax local; el PDF se imprime tras terminar MathJax vía CDP (`print_pdf.mjs`). |
| `paper/refs.bib` | Bibliografía verificada en BibTeX (34 entradas). |
| `paper/figures/` | 6 figuras en SVG, PDF y PNG (marco, curvas, diagnóstico, estrés, escenarios extendidos y rejilla de $\lambda$). |
| `paper/tables/` | 16 tablas generadas desde los JSON de resultados. |
| `REVISION.md` | Registro de revisiones v0.2, v0.3 y v0.4 (errores encontrados, correcciones y evidencia). |
| `research/literature_notes.md` | Notas de verificación bibliográfica con fuentes primarias. |

## Evidencia experimental (1.755 ejecuciones + 17 sondas)

- **Suite inicial (490 ejecuciones):** 132 principales + 90 suplementarias + 268 extendidas en 3 qubits, 4 acciones (más $K=8$, paridad y cambio de recompensa). Resultados en `raw_results.json`, `supplementary_results.json`, `extended_results.json`.
- **Comparación justa (1.265 ejecuciones adicionales):**
  - `lambda_grid_results.json` (440 ejecuciones): rejilla densa $\lambda\in\{0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.3,0.5\}$ con $\eta=1$; reproducen exactamente el ancla publicada $\lambda=0.05$.
  - `fair_baselines_results.json` (385): QNG+TR, *schedules* coseno/exponencial, CFIM $\lambda=0.20/0.50$, QNA-v2 y QNA *legacy*.
  - `validation_10seeds_results.json` (400): 8 métodos × 5 escenarios × 10 semillas (semillas 5–9 nuevas); análisis pareado con *bootstrap* en `validation_10seeds_paired.txt`.
  - `shift_fair_results.json` (40): cambio de recompensa con $\lambda$ fijo, CFIM, PG-Adam, QNA *legacy* y QNA-v2; todos los $\lambda$ fijos pequeños recuperan en 14.4–15.2 pasos, igual que QNA-TR (14.2).
  - `probes_results.json` (17): $K=8$ con 600 iteraciones ($L=3$ satura en $\approx0.277$; $L=5$ en $\approx0.300$; cota de Helstrom 0.466506) y $L=2$ (PG-Adam 800 iteraciones: $J=0.4258$; QNG $\lambda=0.005$: $0.3890$; 6/8 reinicios de PG-Adam alcanzan $\approx0.426$).
- **Cota teórica en cuadrática controlada** (`test_theory_quadratic.py`): para $\lambda=0$, brecha empírica $0.1269, 0.0311, 0.00785, 0.00194$ para $N_{\mathrm{sh}}=4,16,64,256$, prácticamente igual a la cota $0.125, 0.03125, 0.00781, 0.00195$; con $\lambda=0.5$ y $2$ la cota es conservadora pero válida.

## Errores corregidos en la revisión v0.4

- **Lema 1, ec. (8):** el resto de $D_B$ es $O(\|d\|^2)$, no $O(\|d\|^3)$; verificado numéricamente.
- **Ec. (28):** el estimador REINFORCE con línea base por contexto no es exactamente insesgado: factor $1-1/h$ por mitad ($\approx3\%$ con $S=64$); corregido el texto.
- **Estimador de SNR:** sesgo y piso $\approx1$ documentados; añadido estimador insesgado (13b) y QNA-v2; validación sintética en `test_snr_estimator.py`.
- **`cfim`:** corregido el bug que ponía `need_policy_fim=False` y lo degeneraba en gradiente euclídeo; añadido como baseline justo.
- **Defaults de `train`:** alineados con la configuración del artículo ($\lambda_{\min}=0.005$, $\lambda_{\max}=0.5$, $\varepsilon_{\mathrm{TR}}=0.2$, $\delta_{\mathrm{FS}}=0.5$).
- **README:** eliminados caracteres de control (`\x07`) que rompían el LaTeX.
- **Tabla 5:** encabezado corregido de `M=64` a `S=64`.
- **Teoría:** alcance del Teorema 1/Corolario 1 reescrito (cota para amortiguación acotada, no para la regla adaptativa); añadida verificación en cuadrática controlada.
- **Posicionamiento:** añadidos Atif et al. (2022), Alwan et al. (2026), TRPO, Levenberg, Marquardt, Martens & Grosse y Giwa et al. (2026), con títulos y metadatos verificados; corregido el título de QPPG (no es «Quantum Fisher-Preconditioned RL»).
- **Terminología:** la partición de paridad es post-procesado de una medición en base computacional (observables 2-locales $Z_iZ_j$), no una medición global física; aclarado en texto y Tabla 9.
- **$K=8$ y $L=2$:** añadidas cota de Helstrom (0.466506) y sondas de seguimiento; corregida la explicación de $L=2$ (paisaje/optimización, no solo expresividad).

## Verificación

```text
test_simulator.py        -> ALL SIMULATOR CHECKS PASSED
test_theory.py           -> ALL THEORY CHECKS PASSED
test_theory_quadratic.py -> QUADRATIC THEOREM CHECK PASSED
test_reward_events.py    -> REWARD-EVENT CHECK PASSED
test_snr_estimator.py    -> SNR ESTIMATOR CHECK PASSED
test_baselines.py        -> BASELINES REGRESSION CHECK PASSED
audit_paper.py           -> 149/149 checks passed; ALL PAPER AUDIT CHECKS PASSED
paper/main.pdf           -> 34 páginas
```

## Reproducción

Entorno: `/usr/bin/python3` (Python 3.9.6) con NumPy 2.0.2; Node 26 para `print_pdf.mjs`; `rsvg-convert` y Chrome headless.

```bash
# 1. Pruebas
/usr/bin/python3 experiments/test_simulator.py
/usr/bin/python3 experiments/test_theory.py
/usr/bin/python3 experiments/test_theory_quadratic.py
/usr/bin/python3 experiments/test_reward_events.py
/usr/bin/python3 experiments/test_snr_estimator.py
/usr/bin/python3 experiments/test_baselines.py

# 2. Experimentos (paralelizan con ProcessPoolExecutor)
/usr/bin/python3 experiments/run_experiments.py
/usr/bin/python3 experiments/run_supplementary.py
/usr/bin/python3 experiments/run_extended_experiments.py
/usr/bin/python3 experiments/run_lambda_grid.py
/usr/bin/python3 experiments/run_fair_baselines.py
/usr/bin/python3 experiments/run_validation_10seeds.py
/usr/bin/python3 experiments/run_shift_fair.py
/usr/bin/python3 experiments/run_probes.py

# 3. Análisis, tablas, figuras, auditoría y manuscrito
/usr/bin/python3 experiments/analyze_extended.py
/usr/bin/python3 experiments/analyze_validation.py
/usr/bin/python3 experiments/make_tables.py
/usr/bin/python3 experiments/make_fair_tables.py
/usr/bin/python3 experiments/make_figures.py
/usr/bin/python3 experiments/audit_paper.py
/usr/bin/python3 experiments/build_paper.py
```

## Mapa de archivos

```text
paper/            main.pdf, main.html, main.md, refs.bib, figures/, tables/
research/         literature_notes.md
experiments/
  quantum_policy.py, optimizers.py
  run_experiments.py, run_supplementary.py, run_extended_experiments.py
  run_lambda_grid.py, run_fair_baselines.py, run_validation_10seeds.py,
  run_shift_fair.py, run_probes.py
  test_simulator.py, test_theory.py, test_theory_quadratic.py,
  test_reward_events.py, test_snr_estimator.py
  analyze_extended.py, analyze_validation.py
  make_tables.py, make_fair_tables.py, make_figures.py, audit_paper.py,
  build_paper.py, print_pdf.mjs
  results/        JSON crudos, resúmenes, análisis y logs
REVISION.md       registro de revisiones
```

## Limitaciones

- Todos los escenarios usan 3 qubits y 12–42 parámetros; no hay MDP de horizonte, QFIM estimada con coste real, *parameter-shift* ruidoso, ruido de lectura ni hardware.
- La QFIM se suministra exacta; el coste de estimarla no se contabiliza en las curvas.
- La validación principal usa 10 semillas; los barridos extendidos usan 4–5 y el estrés 3. Sin corrección por comparaciones múltiples.
- La teoría requiere $\mu>0$, cota uniforme de amortiguación y PL local, y no cubre la regla adaptativa.
- La autoría y la afiliación del manuscrito están pendientes de completar.
