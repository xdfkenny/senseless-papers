# MOSS real: arquitectura, modelos matemáticos y banco de pruebas reproducible

**Borrador de investigación v1.0 — 23 de diciembre de 2026**

Este directorio contiene un artículo y un banco de pruebas ejecutable que traduce MOSS (*The Wandering Earth*) a una arquitectura construible: una pila híbrida clásico-cuántica, gobernada y verificable, con el LLM como interfaz, un gemelo digital con filtro de Kalman, un MPC con gobernador predictivo de seguridad, políticas aprendidas, un surrogate residual con ensemble, un juguete de alineación y una capa cuántica con contabilidad de disparos.

## Entregables

| Archivo | Descripción |
|---|---|
| **`paper/main.pdf`** | **Manuscrito v1.0 listo para lectura (incluye figuras y tablas).** |
| `paper/main.md` | Fuente Markdown con matemáticas LaTeX. |
| `paper/main.html` | HTML con MathJax local; el PDF se imprime con Chrome headless vía CDP. |
| `paper/refs.bib` | Bibliografía BibTeX. |
| `paper/figures/` | 6 figuras en SVG, PDF y PNG. |
| `paper/tables/` | 10 tablas generadas desde los JSON de resultados. |
| `experiments/` | Código, pruebas, scripts de experimentos, análisis, figuras, tablas, auditoría y construcción. |
| `experiments/results/` | Resultados crudos y análisis (`main_suite.json`, `surrogate_results.json`, `quantum_results.json`, `llm_results.json`, `alignment_results.json`, `analysis.json`). |
| `experiments/logs/` | Logs de ejecución de las suites y de las pruebas. |

## Resultados principales (v1.0)

- **Control seguro (10 semillas base):** MPC + gobernador logra **43.53 ± 0.56** de progreso con **0.00 pasos violados (0/10 semillas)**, frente a 55.82 ± 0.26 y 2.60 ± 2.59 pasos violados (7/10 semillas) del MPC sin gobernador. La base constante 0.40 es segura pero solo alcanza 32.00; el control máximo alcanza 80.00 con 78.90 pasos violados.
- **Aprendizaje + seguridad:** la política ES agresiva ($\lambda_{\rm ES}=0.4$) viola 45.90 ± 4.20 pasos; con gobernador pasa a **0.00 violaciones** y 41.55 ± 0.76 de progreso con 0.90 ms/paso. La política cauta ($\lambda_{\rm ES}=0.8$) reduce las violaciones a 0.40 ± 0.70 (3/10 semillas) pero no las elimina.
- **Estimación:** el filtro de Kalman reduce el RMSE de velocidad de 0.239 a 0.051 y el de temperatura de 0.248 a 0.080; sin KF, el MPC + gobernador todavía viola 5.90 ± 3.70 pasos (10/10 semillas).
- **Estrés (10 semillas):** con una planta verdadera más dura y márgenes del gobernador $m_e=0.018$, $m_T=1.4$, el MPC + gobernador logra 36.82 ± 4.37 de progreso con **0.00 violaciones (0/10)**; sin gobernador viola 4.40 ± 2.80 pasos (9/10).
- **Surrogate residual (ensemble de 5 MLPs):** reduce el RMSE de deformación a un paso de $2.58\times10^{-4}$ a $3.3\times10^{-5}$ (7.8×) y el de rollout a 25 pasos de 0.0172 a 0.00813; AUROC OOD 1.000, correlación incertidumbre–error 0.833, cobertura nominal del 90 % de 0.824 (ID) y 0.727 (OOD).
- **Alineación (juguete):** un MOSS que maximiza solo la supervivencia de la misión elige mentir (siempre calma: $S=0.8864$, $C=28.05$); el engaño deja de ser óptimo cuando el peso del coste humano supera $\lambda^\star=0.00560$; para $\lambda>0.0100$ lo óptimo es siempre alarma.
- **Capa cuántica (3 qubits, 64 disparos, 5 semillas):** en el régimen ruidoso, QNG con QFIM oráculo obtiene AUC$_{25}=0.5009$ frente a 0.3579 de PG-Adam; el QNG con QFIM estimada por tomografía obtiene 0.4716 (cada paso; 1 290 240 disparos) y 0.4611 (cada 5 pasos; 294 912 disparos), pero a igual presupuesto de 25 000 disparos cae a 0.3561/0.5062 frente a 0.5600 de PG-Adam. La ventaja geométrica es real por iteración; la QFIM no es gratis.
- **Interfaz LLM local (`qwen3.5:4b`, 40 consultas):** el protocolo ingenuo obtiene 75.20 ± 0.26 de progreso con 77.50 ± 0.71 pasos violados (2/2 semillas); el protocolo verificado obtiene 41.57 ± 0.21 con **0.00 violaciones (0/2 semillas)** y repara 18/20 bloques. El proponente scripted (20 semillas) reduce de 80.80 ± 3.05 a 0.10 ± 0.45 pasos violados, con **1/20 semillas que falla (2 pasos, semilla 13)** por un estado sin respaldo factible: el gobernador da seguridad empírica, no una garantía formal (ver Tabla 8 y `results/llm_results.json`).

## Reproducción

Entorno: `/usr/bin/python3` (Python 3.9.6) con NumPy 2.0.2 y pandas 2.3.3; Node 26 para `print_pdf.mjs`; `rsvg-convert` y Google Chrome para figuras y PDF; Ollama con el modelo local `qwen3.5:4b` para el experimento de interfaz.

```bash
cd moss-real-hybrid-agent

# 1. Pruebas
/usr/bin/python3 experiments/test_core.py
/usr/bin/python3 experiments/test_quantum.py

# 2. Experimentos (los tiempos son orientativos en Apple M4, 16 GB)
/usr/bin/python3 experiments/run_suite.py            # ~6 min (10 semillas, 10 métodos + estrés + ES)
/usr/bin/python3 experiments/run_surrogate.py        # ~10 s
/usr/bin/python3 experiments/run_alignment.py        # < 1 s
/usr/bin/python3 experiments/run_quantum_suite.py    # ~6 min
ollama serve &                                       # modelo local qwen3.5:4b
/usr/bin/python3 experiments/run_llm.py --llm-seeds 0 1 --scripted-seeds 20 --temperature 0.7  # ~9 min

# 3. Análisis, tablas, figuras, auditoría y manuscrito
/usr/bin/python3 experiments/analyze_results.py
/usr/bin/python3 experiments/make_tables.py
/usr/bin/python3 experiments/make_figures.py
/usr/bin/python3 experiments/audit_paper.py
/usr/bin/python3 experiments/build_paper.py
```

## Mapa de archivos

```text
moss-real-hybrid-agent/
  README.md
  paper/                 main.pdf, main.html, main.md, refs.bib, figures/, tables/, vendor/mathjax
  experiments/
    moss_core.py         configuración, gemelo nominal, planta no lineal, seguridad, Kalman
    moss_control.py      ADMMQP, MPC, ReferenceGovernor, LinearPolicy, ES, run_episode
    surrogate.py         MLP NumPy, datos, ensemble residual, AUROC
    quantum_layer.py     tomografía, QFIM estimada, QNG estimado, coste de disparos
    run_suite.py         suite principal (base, políticas, estimador, estrés, historias)
    run_surrogate.py     surrogate residual
    run_alignment.py     juguete de alineación
    run_quantum_suite.py capa cuántica
    run_llm.py           interfaz LLM local + scripted + verificador
    analyze_results.py   estadística bootstrap y comparaciones pareadas
    make_tables.py       genera paper/tables/tabla1..10.md
    make_figures.py      genera paper/figures/fig_*.{svg,pdf,png}
    audit_paper.py       auditoría automática (tablas, texto, figuras, pruebas, referencias)
    build_paper.py       construye main.html y main.pdf
    print_pdf.mjs        impresión PDF vía Chrome DevTools Protocol
    test_core.py, test_quantum.py
    results/             JSON crudos y análisis
    logs/                logs de suites y pruebas
```

## Limitaciones

- MOSS-mini es un análogo sintético de 24 nodos y 8 motores; no es un modelo de la Tierra ni de un motor de fusión real.
- El LLM es local y pequeño (`qwen3.5:4b`), con 2 semillas por protocolo (40 consultas); es un piloto de protocolo, no una evaluación de modelos de frontera.
- La capa cuántica es una simulación de 3 qubits con derivadas exactas de la QFIM y tomografía sin tiempo de pared ni error de lectura real; los costes reportados son optimistas.
- El gobernador ofrece seguridad empírica en las semillas y parámetros probados, no una garantía formal para toda perturbación acotada; en estrés aparecen eventos sin respaldo factible y, en el experimento scripted, 1/20 semillas falla con 2 pasos violados.
- La cobertura de los intervalos del surrogate (0.824 ID / 0.727 OOD) está por debajo del 90 % nominal.
- No hay un episodio end-to-end con LLM, surrogate y QPU simultáneamente.
- Las pruebas de lazo cerrado usan 10 semillas; los intervalos bootstrap del 95 % se reportan en `results/analysis.json`.
