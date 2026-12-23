| Proponente | Protocolo | Epis. | Progreso | Pasos violados | Semillas c/viol. | Máx. $e$ | Reparados / total | Latencia [s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Scripted aleatorio | Ingenuo (solo caja) | 20 | 62.13 ± 1.29 | 80.80 ± 3.05 | 20/20 | 0.1621 ± 0.0105 | — | — |
| Scripted aleatorio | Verificado + gobernador | 20 | 31.30 ± 2.50 | 0.10 ± 0.45 | 1/20 | 0.0813 ± 0.0039 | 200/200 | — |
| LLM local qwen3.5:4b | Ingenuo (solo caja) | 2 | 75.20 ± 0.26 | 77.50 ± 0.71 | 2/2 | 0.1544 ± 0.0019 | — | 13.05 |
| LLM local qwen3.5:4b | Verificado + gobernador | 2 | 41.57 ± 0.21 | 0.00 ± 0.00 | 0/2 | 0.0806 ± 0.0017 | 18/20 | 13.02 |
