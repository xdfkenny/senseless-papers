| Pieza | Rol en la ficción o enfoque ingenuo | Rol construible en MOSS-mini | Evidencia en este trabajo |
|---|---|---|---|
| AGI | Cerebro único omnisciente | Pila cognitiva con dominio acotado, memoria, planificación y verificación | El banco descompone la agencia en 5 capas con contratos matemáticos separados (Secciones 2–3) |
| LLM | El cerebro que decide | Interfaz y proponente de planes; nunca cierra el lazo sin verificador | 40 consultas a un LLM local: propuestas inseguras aceptadas por filtro ingenuo, reparadas por verificador predictivo (Sección 5.5) |
| Gemelo digital | Datos de entrenamiento | Modelo nominal + asimilación (KF) + surrogate residual aprendido | KF reduce el RMSE de deformación y el observador sin memoria falla incluso con gobernador (Secciones 5.2 y 5.4) |
| Cuántico | Sustrato del pensamiento | Coprocesador de nicho y dominio nativo de control; coste de disparos contabilizado | QNG exacto acelera por iteración, pero la QFIM estimada por tomografía cuesta $27\times$ disparos (Sección 5.6) |
| Aprendizaje | Preentrenamiento offline gigante | ES/RL en simulación + gemelo + verificación; el castigo por violaciones no garantiza seguridad | Política ES agresiva: 45.9 pasos violados sin gobernador, 0 con gobernador (Sección 5.2) |
| Seguridad | Filtro final | Arquitectura: gobernador predictivo, márgenes, verificador, auditoría | 0 violaciones del gobernador en 10 semillas base y 10 de estrés; sin él, MPC viola 2.6 pasos de media (Sección 5.2) |
| Escala | Ley única | Presupuesto de cómputo, latencia y disparos por decisión | Tiempos por paso y presupuesto de disparos reportados en las Tablas 3, 6 y 7 |
