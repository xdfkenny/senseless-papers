| Escenario | Método | $J$ final | AUC$_{25}$ (por iter.) | Disparos totales | Iteraciones | $J$ @ 25k disparos | $J$ @ 200k disparos |
|---|---|---:|---:|---:|---:|---:|---:|
| Ideal, 64 disp. | PG-Adam | 0.7124 ± 0.0331 | 0.4121 ± 0.0504 | 46336 | 180 | 0.6999 | 0.7124 |
| Ideal, 64 disp. | QNG exacto (QFIM oráculo) | 0.7114 ± 0.0322 | 0.6280 ± 0.0353 | 46336 | 180 | 0.7122 | 0.7114 |
| Ideal, 64 disp. | QNA-TR exacto | 0.7140 ± 0.0297 | 0.5985 ± 0.0589 | 46336 | 180 | 0.7123 | 0.7140 |
| Ideal, 64 disp. | QNG estimado, QFIM cada paso | 0.7273 ± 0.0014 | 0.5601 ± 0.0749 | 1290240 | 180 | 0.3759 | 0.7029 |
| Ideal, 64 disp. | QNG estimado, QFIM cada 5 pasos | 0.7128 ± 0.0340 | 0.5595 ± 0.0658 | 294912 | 180 | 0.6398 | 0.7125 |
| Ruidoso $p=0.05$, 64 disp. | PG-Adam | 0.5618 ± 0.0190 | 0.3579 ± 0.0354 | 46336 | 180 | 0.5600 | 0.5618 |
| Ruidoso $p=0.05$, 64 disp. | QNG exacto (QFIM oráculo) | 0.5547 ± 0.0241 | 0.5009 ± 0.0273 | 46336 | 180 | 0.5546 | 0.5547 |
| Ruidoso $p=0.05$, 64 disp. | QNA-TR exacto | 0.5532 ± 0.0230 | 0.4915 ± 0.0360 | 46336 | 180 | 0.5532 | 0.5532 |
| Ruidoso $p=0.05$, 64 disp. | QNG estimado, QFIM cada paso | 0.5551 ± 0.0246 | 0.4716 ± 0.0452 | 1290240 | 180 | 0.3561 | 0.5525 |
| Ruidoso $p=0.05$, 64 disp. | QNG estimado, QFIM cada 5 pasos | 0.5589 ± 0.0174 | 0.4611 ± 0.0508 | 294912 | 180 | 0.5062 | 0.5587 |
