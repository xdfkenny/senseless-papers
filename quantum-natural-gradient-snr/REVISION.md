# Registro de revisión v0.2 — errores encontrados y corregidos

**Fecha:** 22 de diciembre de 2026. **Alcance:** revisión completa del manuscrito (`paper/main.md`), tablas, figuras, bibliografía (`paper/refs.bib`), código (`experiments/`) y resultados crudos (`experiments/results/`). Los datos experimentales no se regeneraron; todas las cifras de las tablas se recalcularon desde los JSON y se verificaron contra el texto.

## Resumen de errores corregidos

| # | Dónde estaba | Error encontrado | Corrección aplicada | Evidencia |
|---|---|---|---|---|
| 1 | Teorema 1, Corolario 1, demostraciones | **Error matemático sustancial.** La prueba original usaba `(M+λI)^{-1} ≽ M^{-1}` para concluir una cota en `‖g‖²_{M^{-1}}`, pero la desigualdad de operadores es al revés: `(M+λI)^{-1} ≼ M^{-1}` (la dirección `g` está amortiguada). | Se define `A_k = (M_k+λ_k I)^{-1}`. Se demuestra la desigualdad correcta `(1+λ̄/μ)^{-1} M_k^{-1} ≼ A_k ≼ M_k^{-1}` (ec. 18b). El Teorema 1 se reescribe en la norma `A_k` y se añade la cota en norma `M_k^{-1}` con el factor `1+λ̄/μ` (ec. 20b). El Corolario 1 usa `μ̃ = μ_PL/(1+λ̄/μ)` y actualiza el piso de ruido, `K` y `N_sh` (ecs. 21b–25). Resumen, contribución 3, observaciones y README actualizados. | `test_theory.py`: `Ineq. (18b): min eig(A - low) = 7.613e-02, min eig(M^-1 - A) = 1.188e-02`; recursión amortiguada converge a `σ_M²/(2μ̃)`. |
| 2 | Teorema 1 / Corolario 1 vs. experimentos | No se aclaraba que la garantía es para paso fijo `η_k = 1/L`, mientras los experimentos usan la regla práctica (15) con `η_max = 1`. | Se añadió la condición `η_k = 1/L` en el abstract, el corolario y una observación explícita: las cotas no certifican cuantitativamente los experimentos. También se añadió `μ̃ ≤ L`, `0 ≤ λ_k ≤ λ̄` y la cota uniforme de amortiguación en las hipótesis. | Sección 3.4, observaciones; `audit_paper.py`. |
| 3 | Sección 4.1 y `test_simulator.py` | La matriz de Gram se definía como `G_cd = |⟨ψ_c|ψ_d⟩|²` con autovalores `2,1,1,0`. Esa matriz de módulos al cuadrado no es la matriz de Gram cuyos autovalores dan la probabilidad de Helstrom; la definición correcta para estados puros es `G_cd = ⟨ψ_c|ψ_d⟩` (compleja). El script usaba `cos²` y acertaba el valor numérico por una coincidencia de este caso. | Texto corregido a «matriz de Gram compleja `G_cd = ⟨ψ_c|ψ_d⟩`». `test_simulator.py` construye ahora los estados de dos copias y calcula `G_cd = vdot(ψ_c, ψ_d)`; imprime los autovalores `[0, 1, 1, 2]` y `P_succ = 0.728553` (el valor 0.7286 era correcto). | `experiments/results/test_simulator.log`: `Gram eigenvalues (two-copy states): [-0. 1. 1. 2.]`, `Helstrom limit ... = 0.728553`. |
| 4 | Referencias | Faltaba **Wang et al. (2021)** en la lista de referencias del manuscrito aunque se cita cuatro veces en el texto. Faltaban **Sutton & Barto (2018)** y **Williams (1992)** en `paper/refs.bib`. | Añadidas las tres entradas. La lista de referencias y `refs.bib` tienen ahora 27 entradas cada una; todas las entradas de BibTeX tienen `author`, `title` y `year`. | `audit_paper.py`: 27 = 27; comprobaciones de Wang (2021), Sutton (2018), Williams (1992), etc. |
| 5 | Secciones 2.2, 3.5 y 4.3 | Referencias cruzadas incorrectas: «Sección 5.6» (dos veces; la ablación es la 5.5) y «Sección 5.5» para el barrido de disparos (es la 5.3). | Corregidas a 5.5 y 5.3; el auditor comprueba que toda referencia «Sección X» existe. | `audit_paper.py`: `all 'Sección X' references exist (missing: [])`. |
| 6 | Sección 4.5 | Decía «132 ejecuciones principales y 60 suplementarias». Las suplementarias son 90 (80 del barrido de disparos + 10 de la ablación de κ). | Corregido a 90 y desglosado. | `audit_paper.py`: 80 y 10 ejecuciones; 132 principales. |
| 7 | Todo el manuscrito y tablas/figuras | **Colisiones de notación.** `p` era a la vez número de parámetros y probabilidad de ruido; `M` era la métrica y el número de disparos por contexto; `μ` era la distribución de contextos y la constante de curvatura; `ρ` era el estado cuántico y una variable escalar en la prueba del Lema 2; `μ` era también el multiplicador de Lagrange de la Proposición 1. | `P` = número de parámetros (`θ∈R^P`, `Tr(M_k)/P`, `O(P^3)`, `O(P)`, `I_P`, `2P`); `S` = disparos por contexto (texto, Tablas 3–4 y eje de la Figura 3b); `ν` = distribución de contextos; `u = λ/μ` en la prueba del Lema 2; `α` = multiplicador de Lagrange. | `audit_paper.py`: 5 comprobaciones de notación pasan; PDF reconstruido. |
| 8 | Sección 5.2 | Cifras de la trayectoria de amortiguación y SNR imprecisas: decía λ inicial ≈0.02–0.03 (real: ≈0.005–0.015), λ final ruidoso ≈0.07–0.09 (real: ≈0.07–0.10), λ ideal ≈0.15–0.18 con picos que «alcanzan λ_max» (real: mediana 0.15–0.20, picos 0.35–0.38, no 0.5), SNR inicial 5–6 (real: 4–9; log₁₀ 0.6–1.0), KL máxima 0.037/0.002 (real: 0.0378/0.0025). | Todas las cifras se recalcularon desde `raw_results.json` y se sustituyeron por rangos verificados. | Cálculo reproducible sobre `raw_results.json`; texto actualizado. |
| 9 | Secciones 5.1, 5.3–5.5 | Imprecisiones numéricas o de redacción: «AUC25 entre 0.03 y 0.06 menor» (un caso es 0.0614), «del orden de 100 iteraciones» (son 50–100), «≈0.42» (QNA-TR en la iteración 25 es 0.4156), «el máximo alcanzable se reduce» (es la mejor recompensa observada), «κ=0.5 escapa en 4/5» sin umbral, «QNA exacto escapa con más frecuencia» con n=5. | Corregido a 0.034–0.061, 50–100, ≈0.41–0.42, «mejor recompensa observada J≈0.5733», «alcanza J>0.56 en 4/5 frente a 3/5» y «obtiene el mayor J final medio». | `audit_paper.py` y revisión de texto. |
| 10 | Secciones 4.4–4.5 | Se afirmaba que los flujos de disparos usaban «semillas independientes por método y semilla» y que el ajuste preliminar usó «semillas distintas de las reportadas». El código usa la misma semilla de disparos por escenario y semilla entre métodos (comparación emparejada); la variante κ usa un flujo independiente. La semilla de inicialización 0–2 sí coincidía con la exploración preliminar. | Descripción corregida: semilla de disparos determinista por escenario y semilla, compartida entre métodos; en la ablación κ la variante híbrida usa un flujo independiente. Se eliminó la afirmación sobre semillas distintas. | `run_experiments.py` y `run_supplementary.py`. |
| 11 | Secciones 3.2, 6.1–6.2, abstract | Afirmaciones demasiado fuertes: «sin coste cuántico adicional» para `F^π`; «no se observa ventaja cuántica»; el ansatz hardware-efficient «evita» barren plateaus; no se mencionaba el coste de las evaluaciones de política para retroceso/diagnóstico. | `F^π` se estima clásicamente a partir de las mismas probabilidades/derivadas (o circuitos desplazados) «en el caso ideal»; «no se establece ventaja cuántica alguna»; se aclara que el observable 2-local y el tamaño pequeño evitan BP severas en este banco, pero el ansatz no está libre de ellas en general; se añade que las evaluaciones de política para diagnóstico y retroceso no se contabilizan (retroceso poco activo: η medio 0.92–1.0); «cuello de botella» se suaviza a interpretación. | Texto revisado. |
| 12 | Código y documentación | El docstring de `quantum_policy.py` decía «row-major vectorisation» aunque el código usa column-major; `local_depol_superop` (no usada) decía «row-major» y tenía una firma obsoleta. El docstring de `optimizers.py` listaba como métodos separados variantes que en realidad son banderas de configuración (`qng_adapt`, `qnpg_tr`) y `qna` (equivalente a `kappa=0`). | Docstring corregido a column-major; eliminada la función no usada; docstring de `optimizers.py` describe los métodos y banderas reales. | `test_simulator.py` pasa tras los cambios. |
| 13 | Verificación | Faltaban comprobaciones de la QFIM mixta, de la desigualdad de operadores (18b) y de la recursión amortiguada. | Añadidas a `test_simulator.py` y `test_theory.py`: QFIM mixta frente a Bures (error relativo 3.2×10⁻⁵), desigualdad (18b) y recursión con μ̃. | `experiments/results/test_simulator.log` y `test_theory.log`. |
| 14 | README | Desactualizado tras la revisión (versión, páginas, fórmulas, número de referencias, comandos). | Actualizado a v0.2, 20 páginas, 27 referencias, fórmula amortiguada, comandos de auditoría, `REVISION.md`. | `README.md`. |

## Verificación final

Comandos ejecutados y resultado:

```text
/usr/bin/python3 experiments/test_simulator.py   -> ALL SIMULATOR CHECKS PASSED
/usr/bin/python3 experiments/test_theory.py      -> ALL THEORY CHECKS PASSED
/usr/bin/python3 experiments/audit_paper.py      -> checks passed: 63 / 63; ALL PAPER AUDIT CHECKS PASSED
/usr/bin/python3 experiments/build_paper.py      -> paper/main.pdf (20 páginas, Chrome headless + MathJax)
```

Salidas guardadas en `experiments/results/test_simulator.log`, `test_theory.log` y `audit.log`.

## Observaciones que quedan como limitaciones (no son errores corregibles con los datos actuales)

- El banco de pruebas es de 3 qubits y 5 semillas (3 en estrés); las diferencias finas de `J` final no son estadísticamente concluyentes.
- La QFIM se calcula exactamente en simulación y su coste de estimación en hardware no se contabiliza en las curvas de disparos.
- La región de confianza no se activa en los escenarios benignos; su utilidad no está demostrada empíricamente en este banco.
- La teoría es local (PL, μ>0, cota uniforme de amortiguación, paso 1/L) y no cubre *barren plateaus* ni optimalidad global.
- La autoría y la afiliación del manuscrito siguen pendientes de completar.

---

# v0.3 — Nuevos experimentos: escenarios extendidos

**Fecha:** 22 de diciembre de 2026. **Alcance:** 268 ejecuciones adicionales (4 métodos × 4–5 semillas) en seis escenarios; los datos crudos están en `experiments/results/extended_results.json`, el resumen en `extended_summary.txt` y el análisis derivado en `extended_analysis.txt` y en la Sección 5.6 del manuscrito (Figura 5, Tablas 6–10). Total acumulado: **490 ejecuciones** (132 principales + 90 suplementarias + 268 extendidas).

## Escenarios y hallazgos

| Escenario | Diseño | Resultado principal |
|---|---|---|
| Barrido de ruido | $p\in\{0,0.02,0.05,0.08,0.12\}$, $S=64$, $L=3$, 4 semillas | $J$ final cae de $\approx0.709$ a $\approx0.424$; QNA-TR tiene el mayor $\mathrm{AUC}_{25}$ en los 5 niveles (0.6387→0.4062 frente a 0.4437→0.3201 de PG-Adam); el $J$ final es casi idéntico entre métodos. |
| Barrido de profundidad | $L\in\{2,3,5,7\}$ ($P=12,18,30,42$), $p=0.05$, $S=64$, 4 semillas | Óptimo en $L=3$ ($J\approx0.562$); con $L=2$ PG-Adam gana en $J$ final (0.4085 vs. 0.389); con $L=5$ gana QNA-TR (0.5062); con $L=7$ gana QNG $\lambda=0.30$ (0.4509). |
| Disparos bajos | $S\in\{4,8,16,64\}$, $p=0.05$, $L=3$, 4 semillas | $J$ final casi plano (0.553–0.562); con $S=4$ QNG $\lambda=0.05$ tiene mejor $\mathrm{AUC}_{25}$ (0.4692 vs. 0.4525 de QNA-TR); con $S=64$ QNA-TR es el mejor (0.5209). La $\lambda$ inicial de QNA-TR sube de 0.005 ($S=64$) a 0.055 ($S=4$). |
| Partición de paridad | $K=4$ con acción global por paridad, $p=0.05$, $S=64$, 5 semillas | PG-Adam: $J$ final 0.5645; QNG $\lambda=0.05$/0.30: 0.5387/0.5385; QNA-TR: 0.5025. Meseta subóptima en $J\approx0.394$: 1/5 semillas para cada QNG y 2/5 para QNA-TR. |
| Tarea $K=8$ | 8 contextos/acciones, 3 copias, $p=0.05$, $S=64$, 5 semillas | Todos en $J\approx0.269$–$0.276$; QNG $\lambda=0.05$ (0.1942) y QNA-TR (0.1927) lideran $\mathrm{AUC}_{25}$; PG-Adam obtiene el mejor $J$ final (0.2762 vs. 0.2690). |
| Cambio de recompensa | $R$ cambia en $k=80$ a la permutación $(2,0,3,1)$, $p=0.05$, $S=64$, 5 semillas | $J$ cae de $\approx0.56$ a $\approx0.14$; recuperación del 90 % en 14.2 pasos (QNA-TR), 14.4 (QNG 0.05), 18.8 (QNG 0.30) y 44.2 (PG-Adam); QNA-TR baja $\lambda$ de 0.082 a 0.023 y la SNR sube de 1.26 a 5.75. |

## Cambios de código y verificación

- `experiments/optimizers.py`: `train()` acepta `reward_events` para entornos no estacionarios; se añadió `experiments/test_reward_events.py` (verifica que el cambio de recompensa ocurre en el paso exacto).
- `experiments/quantum_policy.py`: helpers `make_contexts_k8`, `make_rewards_k8` y `make_shifted_rewards`.
- `experiments/run_extended_experiments.py`, `experiments/analyze_extended.py`, `extended_results.json`, `extended_summary.txt`, `extended_analysis.txt`.
- `experiments/make_tables.py` y `experiments/make_figures.py`: Tablas 6–10 y Figura 5.
- **Errores corregidos durante la extensión:** (i) `analyze_extended.py` llamaba a `arr()` con la clave equivocada y devolvía `NaN` en el bloque de diagnóstico; corregido; (ii) la generación de la Tabla 9 buscaba `task=="parity"` en lugar de `value=="parity"` y dejaba celdas «—»; corregido; (iii) el panel (c) de la Figura 5 se cambió a $\mathrm{AUC}_{25}$ porque el $J$ final era casi plano y no mostraba las diferencias de comportamiento temprano.
- `experiments/audit_paper.py`: ampliado a 94 comprobaciones; recalcula las Tablas 6–10 desde `extended_results.json`, valida las cifras clave de la Sección 5.6 (mejor método por escenario, recuperación, $\lambda$/SNR) y verifica los 268 runs extendidos.

Resultado final: `test_simulator.py`, `test_theory.py` y `test_reward_events.py` pasan; `audit_paper.py` da **94/94**; `paper/main.pdf` tiene **25 páginas** y está sincronizado con `paper/main.md`.

---

# v0.4 — Revisión profesional externa: correcciones y comparación justa

**Fecha:** 22 de diciembre de 2026. **Alcance:** corrección de los errores señalados en la revisión profesional externa (estimador de SNR, Lema 1, sesgo de (28), `cfim`, defaults, README, Tabla 5, terminología de paridad, $K=8$, $L=2$, posicionamiento) y ejecución de **1.265 ejecuciones adicionales** (440 rejilla densa de $\lambda$, 385 baselines justos, 400 validación a 10 semillas, 40 cambio de recompensa justo) más 17 sondas. Total acumulado: **1.755 ejecuciones + 17 sondas**.

## Hallazgos que obligaron a reformular la tesis

1. **Rejilla densa de $\lambda$ fijo (`lambda_grid_results.json`, 440 runs).** Con $\eta=1$ para todos, el mejor $\lambda$ fijo por $\mathrm{AUC}_{25}$ es $0.001$–$0.005$ en el núcleo y $0.001$–$0.05$ en los extendidos. QNA-TR *legacy* queda por debajo del mejor $\lambda$ fijo en los 9 escenarios de la rejilla; un único $\lambda=0.005$ supera su $\mathrm{AUC}_{25}$ en los 4 escenarios principales. El ancla $\lambda=0.05$ reproduce exactamente las cifras publicadas.
2. **Estimador de SNR sesgado (`test_snr_estimator.py`).** Con $P=18$ y señal nula, el estimador *ratio* tiene media $1.03$ (piso $\approx1$); el insesgado baja a $0.33$ (mediana $0.08$). Con $s_0=1,\lambda_{\max}=0.5$, la regla *legacy* queda en $\lambda_{\mathrm{rel}}\approx0.2$ durante la meseta; QNA-v2 usa (13b) y $\lambda_{\max}=0.05,s_0=0.5$.
3. **Baselines justos (`fair_baselines_results.json`, 385 runs).** QNA-v2 se acerca al $\lambda$ fijo $0.005$ pero no lo supera; QNG+TR y los *schedules* coseno/exponencial reproducen esencialmente al QNG fijo; CFIM $\lambda=0.20$ es competitiva en $J$ final ($0.7201$ ideal 64, $0.5661$ ruidoso 64, $0.5682$ ruidoso exacto) y más lenta al inicio; PG-Adam es el más lento pero robusto en $L=2$, paridad y $K=8$.
4. **Validación pareada a 10 semillas (`validation_10seeds_results.json`, 400 runs; semillas 5–9 nuevas).** QNA-TR *legacy* es peor que QNG $\lambda=0.005$ en $\mathrm{AUC}_{25}$: ideal 64 $-0.0174$ $[-0.0364,-0.0052]$, ruidoso 64 $-0.0030$ $[-0.0047,-0.0016]$, $S=4$ $-0.0304$ $[-0.0433,-0.0161]$. QNA-v2: $-0.0025$ $[-0.0043,-0.0009]$ en ideal 64 y $-0.0013$ $[-0.0039,-0.0001]$ en ruidoso 64. En $J$ final las diferencias entre métodos geométricos no son significativas en su mayoría.
5. **Cambio de recompensa justo (`shift_fair_results.json`, 40 runs).** Todos los $\lambda$ fijos pequeños ($0.001$–$0.05$) recuperan el 90 % del nivel previo en $14.4$–$15.2$ pasos, igual que QNA-TR *legacy* ($14.2$) y QNA-v2 ($14.0$); QNG $0.30$ y CFIM $0.20$ tardan $18.8$ y PG-Adam $44.2$. La adaptación no aporta ventaja de recuperación.
6. **Sondas (`probes_results.json`, 17 runs).** $K=8$: cota de Helstrom $0.466506$ (autovalores $3,3,1,1,0,0,0,0$); con 600 iteraciones $L=3$ satura en $\approx0.277$ y $L=5$ en $\approx0.300$ para PG-Adam, QNG y QNA-v2. $L=2$: PG-Adam alcanza $0.4258$ en 800 iteraciones y 6/8 reinicios llegan a $\approx0.426$; QNG $\lambda=0.005$ y QNA-TR *legacy* quedan en $0.3890$ tras 500 iteraciones.
7. **Cota teórica en cuadrática controlada (`test_theory_quadratic.py`).** Para $\lambda=0$, la brecha empírica $0.1269, 0.0311, 0.00785, 0.00194$ ($N_{\mathrm{sh}}=4,16,64,256$) coincide con la cota $0.125, 0.03125, 0.00781, 0.00195$; con amortiguación la cota es conservadora pero válida.

## Correcciones de errores y erratas

- **Lema 1, ec. (8):** resto $O(\|d\|^2)$ (verificado en `test_simulator.py`: residuo/$\|d\|^2\approx-4.0\times10^{-3}$ estable).
- **Ec. (28):** línea base con las mismas muestras introduce factor $(1-1/h)$ por mitad ($h=32$ con $S=64$; $\approx3\%$ de sesgo); corregida la afirmación de insesgadez.
- **`optimizers.py`:** corregido `cfim` (`need_policy_fim` ahora es `True`); defaults de `train` alineados con el paper; añadidos `snr_mode` (`ratio`/`debiased`) y *schedules* `eta_schedule` (`cosine`/`exp`).
- **README:** eliminados caracteres de control (`\x07`) que producían `$pprox...`; actualizado a v0.4.
- **Tabla 5:** encabezado `M=64` → `S=64` (regresión de notación corregida).
- **Teoría:** renombrada como cota para gradiente natural con amortiguación acotada; añadidas observaciones explícitas de que no usa la regla adaptativa; control cuadrático añadido.
- **Terminología:** la partición de paridad es post-procesado de una medición en base computacional (observables 2-locales $Z_iZ_j$), no una medición global física; corregido en texto y Tabla 9.
- **$K=8$ y $L=2$:** añadidas cota de Helstrom y sondas; corregida la explicación de $L=2$ (paisaje/optimización, no solo expresividad).
- **Posicionamiento:** añadidos Atif et al. (2022), Alwan et al. (2026), TRPO (Schulman et al., 2015), Levenberg (1944), Marquardt (1963), Martens y Grosse (2015) y Giwa et al. (2026); el trabajo de arXiv:2506.15753 se cita con su título real (*QPPG: Quantum-Preconditioned Policy Gradient for Link Adaptation in Rayleigh Fading Channels*) y no como «Quantum Fisher-Preconditioned RL».
- **Manuscrito:** título, resumen, contribuciones, Sección 5.7 (nueva), discusión, limitaciones y conclusiones reescritos para reflejar el resultado negativo/mixto; figuras 1–6 y tablas 1–16; auditoría ampliada a **149 comprobaciones**.

## Verificación final v0.4

```text
test_simulator.py         -> ALL SIMULATOR CHECKS PASSED (incluye Helstrom K=8 y resto O(d^2))
test_theory.py            -> ALL THEORY CHECKS PASSED
test_theory_quadratic.py  -> QUADRATIC THEOREM CHECK PASSED
test_reward_events.py     -> REWARD-EVENT CHECK PASSED
test_snr_estimator.py     -> SNR ESTIMATOR CHECK PASSED
audit_paper.py            -> 149/149 checks passed; ALL PAPER AUDIT CHECKS PASSED
paper/main.pdf            -> 34 páginas
```

Pendiente: autoría/afiliación, estimación de QFIM con coste real, MDP de horizonte, hardware y una teoría que cubra explícitamente la amortiguación adaptativa.
