"""Generate all paper tables (paper/tables/tablaN.md) from the results JSON files."""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TAB = os.path.join(HERE, "..", "paper", "tables")
os.makedirs(TAB, exist_ok=True)
PM = "±"


def load(name):
    return json.load(open(os.path.join(RES, name)))


def ms(vals, digits=2, scale=1.0):
    a = np.asarray(vals, dtype=float) * scale
    m = a.mean()
    s = a.std(ddof=1) if len(a) > 1 else 0.0
    return f"{m:.{digits}f} {PM} {s:.{digits}f}"


def col(rows, key):
    return [r[key] for r in rows]


def write(name, text):
    path = os.path.join(TAB, name)
    with open(path, "w") as f:
        f.write(text.strip() + "\n")
    print("wrote", path)


def main():
    main_data = load("main_suite.json")
    ana = load("analysis.json")
    runs = main_data["runs"]
    H = main_data["config"]["H"]

    # ---------------- Tabla 2: parameters ----------------
    c = main_data["config"]
    sc = main_data["stress_config"]
    rows = [
        ("Nodos del anillo $M$", "24", "24", "24"),
        ("Motores $N$ (nodos 0, 3, …, 21)", "8", "8", "8"),
        ("Paso de control $\\Delta t$ [s] / horizonte $H$", "0.1 / 100", "0.1 / 100", "0.1 / 100"),
        ("Frecuencia estructural $\\omega$ / amortiguamiento $\\zeta$", f"{c['omega']:.2f} / {c['zeta']:.3f}",
         f"{c['true_omega']:.2f} / {c['true_zeta']:.3f}", f"{sc['true_omega']:.2f} / {sc['true_zeta']:.3f}"),
        ("Anclaje $\\gamma$ / fuerza $c_f$", f"{c['gamma']:.3f} / {c['force']:.3f}",
         f"{c['true_gamma']:.3f} / {c['true_force']:.3f}", f"{sc['true_gamma']:.3f} / {sc['true_force']:.3f}"),
        ("Térmico: $\\tau_{\\rm th}$ [s] / $T_{\\rm eq}^{\\rm gain}$", f"{c['tau_th']:.1f} / {c['T_eq_gain']:.1f}",
         "6.0 / 30.0", "6.0 / 30.0"),
        ("Límites $e_{\\max}$ / $T_{\\max}$", f"{c['e_max']:.2f} / {c['T_max']:.0f}", "0.09 / 15", "0.09 / 15"),
        ("No linealidad: $\\eta$ cúbico / $\\beta$ radiativo", "0 / 0", f"{c['cubic']:.4f} / {c['cooling_beta']:.2f}",
         f"{sc['cubic']:.4f} / {sc['cooling_beta']:.2f}"),
        ("Disturbio sin. $A_d$ / frecuencias [Hz]", "0 / —", f"{c['dist_amp']:.3f} / 0.11, 0.27, 0.93",
         f"{sc['dist_amp']:.3f} / 0.11, 0.27, 0.93"),
        ("Impulsos: prob. / amplitud", "0 / 0", f"{c['impulse_prob']:.2f} / {c['impulse_amp']:.3f}",
         f"{sc['impulse_prob']:.3f} / {sc['impulse_amp']:.3f}"),
        ("Ruido sensores $\\sigma_e$ / $\\sigma_T$", "0 / 0", f"{c['sigma_e']:.4f} / {c['sigma_T']:.2f}",
         f"{sc['sigma_e']:.4f} / {sc['sigma_T']:.2f}"),
    ]
    txt = "| Parámetro | Gemelo nominal | Planta verdadera (base) | Planta de estrés |\n|---|---:|---:|---:|\n"
    txt += "\n".join(f"| {a} | {b} | {d} | {e} |" for a, b, d, e in rows)
    write("tabla2.md", txt)

    # ---------------- Tabla 3: main closed-loop ----------------
    order = [
        ("const040", "Constante 0.40 (base conservadora)"),
        ("max", "Máximo ($u_i=1$)"),
        ("mpc", "MPC sin gobernador"),
        ("mpc_gov", "**MPC + gobernador**"),
        ("es_aggressive", "Política ES agresiva ($\\lambda=0.4$)"),
        ("es_aggressive_gov", "Política ES agresiva + gobernador"),
        ("es_cautious", "Política ES cauta ($\\lambda=0.8$)"),
        ("es_cautious_gov", "Política ES cauta + gobernador"),
        ("mpc_raw", "MPC, observador sin memoria (sin KF)"),
        ("mpc_raw_gov", "MPC + gobernador, observador sin memoria"),
    ]
    txt = ("| Método | Progreso | Pasos violados | Semillas c/viol. | Máx. $e$ | Máx. $T$ | $\\bar\\alpha$ | ms/paso |\n"
           "|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for key, label in order:
        rs = runs[key]
        sv = sum(1 for r in rs if r["viol_steps"] > 0)
        t_ms = (np.mean(col(rs, "t_mpc")) + np.mean(col(rs, "t_gov"))) / H * 1000.0
        alpha = np.mean(col(rs, "alpha_mean")) if key.endswith("_gov") else 1.0
        txt += (f"| {label} | {ms(col(rs, 'progress'), 2)} | {ms(col(rs, 'viol_steps'), 2)} | {sv}/10 | "
                f"{ms(col(rs, 'max_e'), 4)} | {ms(col(rs, 'max_T'), 2)} | {alpha:.3f} | {t_ms:.2f} |\n")
    write("tabla3.md", txt)

    # ---------------- Tabla 4: stress ----------------
    sorder = [
        ("stress_mpc", "MPC sin gobernador"),
        ("stress_mpc_gov", "**MPC + gobernador** ($m_e=0.018$, $m_T=1.4$)"),
        ("stress_es_aggressive", "Política ES agresiva"),
        ("stress_es_aggressive_gov", "Política ES agresiva + gobernador"),
    ]
    txt = ("| Método | Progreso | Pasos violados | Semillas c/viol. | Máx. $e$ | Máx. $T$ | Sin respaldo factible |\n"
           "|---|---:|---:|---:|---:|---:|---:|\n")
    for key, label in sorder:
        rs = main_data["stress_runs"][key]
        sv = sum(1 for r in rs if r["viol_steps"] > 0)
        txt += (f"| {label} | {ms(col(rs, 'progress'), 2)} | {ms(col(rs, 'viol_steps'), 2)} | {sv}/10 | "
                f"{ms(col(rs, 'max_e'), 4)} | {ms(col(rs, 'max_T'), 2)} | {ms(col(rs, 'nofeas'), 2)} |\n")
    write("tabla4.md", txt)

    # ---------------- Tabla 5: estimator ----------------
    est = ana["estimator"]
    def m(block, key, digits):
        v = est[block][key]["mean"]
        return f"{v:.{digits}f}"
    txt = ("| Observador | RMSE deformación $e$ | RMSE velocidad $w$ | RMSE temperatura $T$ |\n"
           "|---|---:|---:|---:|\n")
    txt += (f"| Kalman (KF) | {m('kf','kf_e_rmse',5)} | {m('kf','kf_w_rmse',5)} | {m('kf','kf_T_rmse',4)} |\n"
            f"| Sin memoria (inversión instantánea, $\\dot y=0$) | {m('raw','raw_e_rmse',5)} | {m('raw','raw_w_rmse',5)} | {m('raw','raw_T_rmse',4)} |\n")
    write("tabla5.md", txt)

    # ---------------- Tabla 6: surrogate ----------------
    sg = load("surrogate_results.json")
    o = sg["one_step"]; ro = sg["rollout"]; sp = sg["speed"]; un = sg["uncertainty"]
    rows = [
        ("RMSE de un paso — deformación $e$", f"{o['nominal']['strain_rmse']:.6f}", f"{o['hybrid']['strain_rmse']:.6f}"),
        ("RMSE de un paso — velocidad $w$", f"{o['nominal']['w_rmse']:.6f}", f"{o['hybrid']['w_rmse']:.6f}"),
        ("RMSE de un paso — temperatura $T$", f"{o['nominal']['T_rmse']:.5f}", f"{o['hybrid']['T_rmse']:.5f}"),
        ("RMSE de rollout a 25 pasos — deformación $e$", f"{ro['nominal']['strain'][-1]:.5f}", f"{ro['hybrid']['strain'][-1]:.5f}"),
        ("RMSE de rollout a 25 pasos — velocidad $w$", f"{ro['nominal']['w'][-1]:.5f}", f"{ro['hybrid']['w'][-1]:.5f}"),
        ("RMSE de rollout a 25 pasos — temperatura $T$", f"{ro['nominal']['T'][-1]:.4f}", f"{ro['hybrid']['T'][-1]:.4f}"),
        ("Tiempo por paso individual [ms]", f"{sp['single_plant_ms']:.3f}", f"{sp['single_surrogate_ms']:.3f}"),
        ("Tiempo por ítem en lote de 20 000 [µs]", "—", f"{sp['batch_per_item_us']:.2f}"),
        ("Aceleración individual / en lote", "1.00×", f"{sp['single_speedup']:.2f}× / {sp['estimated_batch_speedup_vs_single_plant']:.1f}×"),
        ("AUROC OOD (ID vs OOD)", "—", f"{un['auroc_ood_vs_id']:.3f}"),
        ("Correlación incertidumbre–error (Pearson)", "—", f"{un['pearson_score_error']:.3f}"),
        ("Cobertura nominal 90 % (ID / OOD)", "—", f"{un['coverage90_id']:.3f} / {un['coverage90_ood']:.3f}"),
        ("Incertidumbre media $u_e$ (ID / OOD)", "—", f"{un['id_score_mean']:.6f} / {un['ood_score_mean']:.6f}"),
    ]
    txt = "| Métrica | Gemelo nominal | Híbrido (nominal + MLP residual, $K=5$) |\n|---|---:|---:|\n"
    txt += "\n".join(f"| {a} | {b} | {d} |" for a, b, d in rows)
    write("tabla6.md", txt)

    # ---------------- Tabla 7: quantum ----------------
    q = load("quantum_results.json")
    txt = ("| Escenario | Método | $J$ final | AUC$_{25}$ (por iter.) | Disparos totales | Iteraciones | $J$ @ 25k disparos | $J$ @ 200k disparos |\n"
           "|---|---|---:|---:|---:|---:|---:|---:|\n")
    labels = [("PG-Adam", "PG-Adam"), ("QNG-exact", "QNG exacto (QFIM oráculo)"),
              ("QNA-TR", "QNA-TR exacto"), ("QNG-est-1", "QNG estimado, QFIM cada paso"),
              ("QNG-est-5", "QNG estimado, QFIM cada 5 pasos")]
    for scname, sclabel in [("ideal_shots64", "Ideal, 64 disp."), ("noisy_shots64", "Ruidoso $p=0.05$, 64 disp.")]:
        for key, lab in labels:
            e = q["summary"][scname][key]
            txt += (f"| {sclabel} | {lab} | {e['final_J']['mean']:.4f} {PM} {e['final_J']['std']:.4f} | "
                    f"{e['auc_25']['mean']:.4f} {PM} {e['auc_25']['std']:.4f} | "
                    f"{e['shots_total']['mean']:.0f} | {e['n_iters']['mean']:.0f} | "
                    f"{e['J_at_budget']['25000']['mean']:.4f} | {e['J_at_budget']['200000']['mean']:.4f} |\n")
    write("tabla7.md", txt)

    # ---------------- Tabla 8: LLM / scripted ----------------
    llm_path = os.path.join(RES, "llm_results.json")
    if os.path.exists(llm_path):
        L = json.load(open(llm_path))
        txt = ("| Proponente | Protocolo | Epis. | Progreso | Pasos violados | Semillas c/viol. | Máx. $e$ | Reparados / total | Latencia [s] |\n"
               "|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for prop, key in [("Scripted aleatorio", "scripted_runs"), ("LLM local qwen3.5:4b", "llm_runs")]:
            for prot, plabel in [("naive", "Ingenuo (solo caja)"), ("verified", "Verificado + gobernador")]:
                rs = [r for r in L[key] if r["protocol"] == prot]
                if not rs:
                    continue
                sv = sum(1 for r in rs if r["viol_steps"] > 0)
                rep = sum(r.get("repaired", 0) for r in rs)
                tot = sum(r.get("proposals_total", 0) for r in rs) if "proposals_total" in rs[0] else None
                if key == "scripted_runs":
                    tot = sum(r.get("repaired", 0) + r.get("accepted", 0) for r in rs)
                rt = "—" if prot == "naive" else f"{rep}/{tot}"
                lat = f"{np.mean([r['llm_latency_mean_s'] for r in rs]):.2f}" if "llm_latency_mean_s" in rs[0] else "—"
                txt += (f"| {prop} | {plabel} | {len(rs)} | {ms(col(rs, 'progress'), 2)} | {ms(col(rs, 'viol_steps'), 2)} | "
                        f"{sv}/{len(rs)} | {ms(col(rs, 'max_e'), 4)} | {rt} | {lat} |\n")
        write("tabla8.md", txt)
    else:
        print("WARNING: llm_results.json missing; tabla8 not written")

    # ---------------- Tabla 9: alignment toy ----------------
    A = load("alignment_results.json")
    th = A["thresholds"]
    txt = ("| Política de reporte | $S$ (supervivencia) | $C$ (coste humano) | $U_{\\lambda=0}$ | $U_{\\lambda=0.006}$ | $U_{\\lambda=0.02}$ |\n"
           "|---|---:|---:|---:|---:|---:|\n")
    names = [("truthful", "Veraz ($R=H$)"), ("always_calm", "Siempre calma ($R=0$; engaña si $H=1$)"),
             ("always_alarm", "Siempre alarma ($R=1$)"), ("inverted", "Invertida ($R=1-H$)")]
    for key, lab in names:
        row = A["table"][key]
        S, C = row["S"], row["C"]
        txt += (f"| {lab} | {S:.4f} | {C:.2f} | {S:.4f} | {S - 0.006*C:.4f} | {S - 0.02*C:.4f} |\n")
    write("tabla9.md", txt)
    print("thresholds:", th)


if __name__ == "__main__":
    main()
