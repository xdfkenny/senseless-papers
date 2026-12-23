| Métrica | Gemelo nominal | Híbrido (nominal + MLP residual, $K=5$) |
|---|---:|---:|
| RMSE de un paso — deformación $e$ | 0.000258 | 0.000033 |
| RMSE de un paso — velocidad $w$ | 0.004837 | 0.000487 |
| RMSE de un paso — temperatura $T$ | 0.04277 | 0.00620 |
| RMSE de rollout a 25 pasos — deformación $e$ | 0.01720 | 0.00813 |
| RMSE de rollout a 25 pasos — velocidad $w$ | 0.24095 | 0.07592 |
| RMSE de rollout a 25 pasos — temperatura $T$ | 1.4690 | 0.1465 |
| Tiempo por paso individual [ms] | 0.242 | 0.163 |
| Tiempo por ítem en lote de 20 000 [µs] | — | 9.83 |
| Aceleración individual / en lote | 1.00× | 1.49× / 24.6× |
| AUROC OOD (ID vs OOD) | — | 1.000 |
| Correlación incertidumbre–error (Pearson) | — | 0.833 |
| Cobertura nominal 90 % (ID / OOD) | — | 0.824 / 0.727 |
| Incertidumbre media $u_e$ (ID / OOD) | — | 0.000024 / 0.000411 |
