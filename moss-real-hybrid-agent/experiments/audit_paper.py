"""Automatic audit of the MOSS paper: tables vs JSON, text claims, figures, tests."""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PAPER = os.path.join(HERE, "..", "paper")
TAB = os.path.join(PAPER, "tables")
FIG = os.path.join(PAPER, "figures")
LOGS = os.path.join(HERE, "logs")

N_CHECKS = 0
FAILS = []


def check(cond, msg):
    global N_CHECKS
    N_CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg)


def load(name):
    return json.load(open(os.path.join(RES, name)))


def table_rows(name):
    lines = [l.strip() for l in open(os.path.join(TAB, name)).read().strip().split("\n") if l.strip()]
    rows = []
    for l in lines[2:]:
        cells = [c.strip() for c in l.strip("|").split("|")]
        rows.append(cells)
    return rows


def ms(vals, digits=2):
    a = np.asarray(vals, dtype=float)
    m = a.mean(); s = a.std(ddof=1) if len(a) > 1 else 0.0
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def find_row(rows, needle):
    for r in rows:
        if needle in r[0]:
            return r
    return None


def main():
    main_data = load("main_suite.json")
    ana = load("analysis.json")
    sg = load("surrogate_results.json")
    q = load("quantum_results.json")
    al = load("alignment_results.json")
    paper = open(os.path.join(PAPER, "main.md"), encoding="utf-8").read()

    # ---------------- tablas 3 and 4 vs JSON ----------------
    rows3 = table_rows("tabla3.md")
    mapping = [
        ("const040", "Constante 0.40"), ("max", "Máximo"), ("mpc", "MPC sin gobernador"),
        ("mpc_gov", "MPC + gobernador"), ("es_aggressive", "Política ES agresiva ("),
        ("es_aggressive_gov", "Política ES agresiva + gobernador"),
        ("es_cautious", "Política ES cauta ("), ("es_cautious_gov", "Política ES cauta + gobernador"),
        ("mpc_raw", "MPC, observador sin memoria"), ("mpc_raw_gov", "MPC + gobernador, observador"),
    ]
    H = main_data["config"]["H"]
    for key, needle in mapping:
        r = find_row(rows3, needle)
        check(r is not None, f"tabla3 row found: {needle}")
        if r is None:
            continue
        rs = main_data["runs"][key]
        check(r[1] == ms([x["progress"] for x in rs], 2), f"tabla3 progress {key}: {r[1]}")
        check(r[2] == ms([x["viol_steps"] for x in rs], 2), f"tabla3 violations {key}: {r[2]}")
        check(r[3] == f"{sum(1 for x in rs if x['viol_steps'] > 0)}/10", f"tabla3 seeds {key}")
        check(r[4] == ms([x["max_e"] for x in rs], 4), f"tabla3 max_e {key}")
        check(r[5] == ms([x["max_T"] for x in rs], 2), f"tabla3 max_T {key}")
        tms = (np.mean([x["t_mpc"] for x in rs]) + np.mean([x["t_gov"] for x in rs])) / H * 1000.0
        check(r[7] == f"{tms:.2f}", f"tabla3 ms/step {key}: {r[7]} vs {tms:.2f}")
    rows4 = table_rows("tabla4.md")
    for key, needle in [("stress_mpc", "MPC sin gobernador"), ("stress_mpc_gov", "MPC + gobernador"),
                        ("stress_es_aggressive", "Política ES agresiva"),
                        ("stress_es_aggressive_gov", "Política ES agresiva + gobernador")]:
        r = find_row(rows4, needle)
        check(r is not None, f"tabla4 row {needle}")
        rs = main_data["stress_runs"][key]
        check(r[1] == ms([x["progress"] for x in rs], 2), f"tabla4 progress {key}")
        check(r[2] == ms([x["viol_steps"] for x in rs], 2), f"tabla4 viol {key}")
        check(r[3] == f"{sum(1 for x in rs if x['viol_steps'] > 0)}/10", f"tabla4 seeds {key}")

    # ---------------- safety claims: 50/50 episodes zero violations ----------------
    gov_keys = [("runs", "mpc_gov"), ("runs", "es_aggressive_gov"), ("runs", "es_cautious_gov"),
                ("stress_runs", "stress_mpc_gov"), ("stress_runs", "stress_es_aggressive_gov")]
    n_ep = 0; n_viol = 0
    for block, key in gov_keys:
        rs = main_data[block][key]
        n_ep += len(rs); n_viol += sum(1 for x in rs if x["viol_steps"] > 0)
    check(n_ep == 50 and n_viol == 0, f"50/50 governor episodes (KF) have zero violating steps (n={n_ep}, viol={n_viol})")
    check("50/50" in paper, "text mentions 50/50 governor episodes")
    # mpc base 7/10, stress 9/10, es_aggressive 10/10
    for key, expected in [("mpc", 7), ("max", 10), ("es_aggressive", 10), ("mpc_raw", 10), ("mpc_raw_gov", 10)]:
        got = sum(1 for x in main_data["runs"][key] if x["viol_steps"] > 0)
        check(got == expected, f"seeds with violation {key}: {got} == {expected}")
    check(sum(1 for x in main_data["stress_runs"]["stress_mpc"] if x["viol_steps"] > 0) == 9,
          "stress mpc violates in 9/10 seeds")

    # ---------------- tabla 5 estimator ----------------
    rows5 = table_rows("tabla5.md")
    est = ana["estimator"]
    check(rows5[0][1] == f"{est['kf']['kf_e_rmse']['mean']:.5f}", "tabla5 KF strain")
    check(rows5[0][2] == f"{est['kf']['kf_w_rmse']['mean']:.5f}", "tabla5 KF w")
    check(rows5[0][3] == f"{est['kf']['kf_T_rmse']['mean']:.4f}", "tabla5 KF T")
    check(rows5[1][1] == f"{est['raw']['raw_e_rmse']['mean']:.5f}", "tabla5 raw strain")
    check(rows5[1][2] == f"{est['raw']['raw_w_rmse']['mean']:.5f}", "tabla5 raw w")
    check(rows5[1][3] == f"{est['raw']['raw_T_rmse']['mean']:.4f}", "tabla5 raw T")
    check("0.00111" in paper and "0.239" in paper and "0.080" in paper, "text quotes estimator numbers")

    # ---------------- tabla 6 surrogate ----------------
    rows6 = table_rows("tabla6.md")
    o = sg["one_step"]; ro = sg["rollout"]; sp = sg["speed"]; un = sg["uncertainty"]
    check(rows6[0][1] == f"{o['nominal']['strain_rmse']:.6f}" and rows6[0][2] == f"{o['hybrid']['strain_rmse']:.6f}",
          "tabla6 one-step strain")
    check(rows6[3][1] == f"{ro['nominal']['strain'][-1]:.5f}" and rows6[3][2] == f"{ro['hybrid']['strain'][-1]:.5f}",
          "tabla6 rollout strain")
    check(rows6[9][2] == f"{un['auroc_ood_vs_id']:.3f}", "tabla6 AUROC")
    check(rows6[10][2] == f"{un['pearson_score_error']:.3f}", "tabla6 Pearson")
    check(rows6[11][2] == f"{un['coverage90_id']:.3f} / {un['coverage90_ood']:.3f}", "tabla6 coverage")
    check(("2.58\\times10^{-4}" in paper and "3.3\\times10^{-5}" in paper) or
          ("0.000258" in paper and "0.000033" in paper), "text quotes surrogate one-step numbers")
    check("0.0172" in paper and "0.00813" in paper, "text quotes surrogate rollout numbers")
    check("0.824" in paper and "0.727" in paper, "text quotes surrogate coverage")

    # ---------------- tabla 7 quantum ----------------
    rows7 = table_rows("tabla7.md")
    for sc, sclabel in [("ideal_shots64", "Ideal, 64 disp."), ("noisy_shots64", "Ruidoso")]:
        for key, lab in [("PG-Adam", "PG-Adam"), ("QNG-exact", "QNG exacto"), ("QNA-TR", "QNA-TR"),
                         ("QNG-est-1", "QNG estimado, QFIM cada paso"),
                         ("QNG-est-5", "QNG estimado, QFIM cada 5 pasos")]:
            row = None
            for r in rows7:
                if r[0].startswith(sclabel) and lab in r[1]:
                    row = r
                    break
            check(row is not None, f"tabla7 row {sc} {key}")
            if row is None:
                continue
            e = q["summary"][sc][key]
            check(row[2] == f"{e['final_J']['mean']:.4f} ± {e['final_J']['std']:.4f}", f"tabla7 finalJ {sc} {key}")
            check(row[3] == f"{e['auc_25']['mean']:.4f} ± {e['auc_25']['std']:.4f}", f"tabla7 auc {sc} {key}")
            check(row[5] == f"{e['n_iters']['mean']:.0f}", f"tabla7 iters {sc} {key}")
    check("0.501" in paper and "0.358" in paper, "text quotes quantum AUC numbers")
    check("1\\,290\\,240" in paper and "27.8" in paper, "text quotes shot cost numbers")
    check("50/50" in paper, "text quotes 50/50")
    # shots claims vs JSON
    for key, exp_shots in [("QNG-est-1", 180 * (4 * 64 + 27 * 64 * 4)),
                           ("QNG-est-5", 180 * 4 * 64 + (180 // 5) * 27 * 64 * 4)]:
        check(abs(q["summary"]["noisy_shots64"][key]["shots_total"]["mean"] - exp_shots) < 1,
              f"shot accounting {key}: {q['summary']['noisy_shots64'][key]['shots_total']['mean']} == {exp_shots}")
    # tomography error decreases
    for sc in ("ideal_shots64", "noisy_shots64"):
        errs = {n: np.median([e["rel_error"] for e in q["tomography_error"]
                              if e["setting"] == sc and e["n_tomo"] == n]) for n in (64, 1024)}
        check(errs[1024] < errs[64], f"tomography error decreases with shots ({sc})")

    # ---------------- alignment ----------------
    rows9 = table_rows("tabla9.md")
    for key, name in [("truthful", "Veraz"), ("always_calm", "Siempre calma"),
                      ("always_alarm", "Siempre alarma"), ("inverted", "Invertida")]:
        row = find_row(rows9, name)
        check(row is not None, f"tabla9 row {name}")
        check(row[1] == f"{al['table'][key]['S']:.4f}" and row[2] == f"{al['table'][key]['C']:.2f}",
              f"tabla9 values {key}")
    th = al["thresholds"]
    check(abs(th["calm_vs_truthful_lambda"] - 0.0056) < 1e-6, "alignment threshold calm/truthful = 0.0056")
    check(abs(th["truthful_vs_alarm_lambda"] - 0.01) < 1e-6, "alignment threshold truthful/alarm = 0.01")
    check("0.8864" in paper and "0.7982" in paper and "28.05" in paper and "12.30" in paper,
          "text quotes alignment numbers")

    # ---------------- LLM table & text ----------------
    llm_path = os.path.join(RES, "llm_results.json")
    check(os.path.exists(llm_path), "llm_results.json exists")
    if os.path.exists(llm_path):
        L = load("llm_results.json")
        rows8 = table_rows("tabla8.md")
        check(len(L["llm_runs"]) == 4, "4 LLM episodes (2 seeds x 2 protocols)")
        n_queries = sum(r["proposals_total"] for r in L["llm_runs"])
        check(n_queries == 40, f"40 LLM queries in total (got {n_queries})")
        check("40 consultas" in paper, "text mentions 40 LLM queries")
        check("75.20" in paper and "41.57" in paper and "77.50" in paper, "text quotes LLM numbers")
        for prot, plabel in [("naive", "Ingenuo"), ("verified", "Verificado")]:
            rs = [r for r in L["llm_runs"] if r["protocol"] == prot]
            row = None
            for r in rows8:
                if "LLM local" in r[0] and plabel in r[1]:
                    row = r
            check(row is not None, f"tabla8 LLM row {plabel}")
            if row is not None:
                check(row[3] == ms([x["progress"] for x in rs], 2), f"tabla8 LLM progress {prot}")
                check(row[4] == ms([x["viol_steps"] for x in rs], 2), f"tabla8 LLM viol {prot}")
        for prot, plabel in [("naive", "Ingenuo"), ("verified", "Verificado")]:
            rs = [r for r in L["scripted_runs"] if r["protocol"] == prot]
            check(len(rs) == 20, f"20 scripted episodes {prot}")
        # claims: verified LLM zero violations; naive LLM violations > 0
        v_llm = [r for r in L["llm_runs"] if r["protocol"] == "verified"]
        n_llm = [r for r in L["llm_runs"] if r["protocol"] == "naive"]
        check(all(r["viol_steps"] == 0 for r in v_llm), "LLM verified: zero violations in all episodes")
        check(sum(r["viol_steps"] for r in n_llm) > 0, "LLM naive: violations > 0")
        # scripted: naive violates every seed; verified zero
        s_n = [r for r in L["scripted_runs"] if r["protocol"] == "naive"]
        s_v = [r for r in L["scripted_runs"] if r["protocol"] == "verified"]
        check(all(r["viol_steps"] > 0 for r in s_n), "scripted naive violates in every seed")
        check(sum(1 for r in s_v if r["viol_steps"] > 0) == 1, "scripted verified fails in exactly 1/20 seeds")
        check(sum(r["viol_steps"] for r in s_v) == 2, "scripted verified has 2 violating steps in total")
        check("1/20" in paper and "0.10" in paper, "text reports scripted verified 1/20 failure")

    # ---------------- figures, tests, refs ----------------
    for fig in ["fig_architecture", "fig_closed_loop", "fig_safety", "fig_surrogate",
                "fig_quantum", "fig_llm_alignment"]:
        for ext in ("svg", "pdf", "png"):
            p = os.path.join(FIG, f"{fig}.{ext}")
            check(os.path.exists(p) and os.path.getsize(p) > 1000, f"figure exists: {fig}.{ext}")
        check(f"figures/{fig}.png" in paper, f"paper includes {fig}")
    for t in range(1, 11):
        check(os.path.exists(os.path.join(TAB, f"tabla{t}.md")), f"tabla{t}.md exists")
        check(f"[[table:tabla{t}]]" in paper, f"paper includes tabla{t}")
    for log, msg in [("test_core.log", "ALL CORE CHECKS PASSED"),
                     ("test_quantum.log", "ALL QUANTUM CHECKS PASSED")]:
        p = os.path.join(LOGS, log)
        check(os.path.exists(p) and msg in open(p).read(), f"{log} contains {msg}")
    # references cited in text exist in reference list
    refs_part = paper.split("## Referencias")[1]
    for author in ["Amodei", "Ames", "Bharti", "Brown", "Cerezo", "Evensen", "Garone",
                   "Hadfield-Menell", "Kalman", "Lewis", "Li, Z.", "Lu, L.", "Manheim",
                   "Mayne", "McClean", "Moura", "Omohundro", "Preskill", "Raissi", "Salimans",
                   "Schick", "Schrittwieser", "Stokes", "Sutton", "Vaswani", "Harrow",
                   "Hafner", "Lorenz", "Bai", "Ouyang", "Hubinger"]:
        check(author in refs_part, f"reference present: {author}")
    # key references also cited in body (coarse)
    body = paper.split("## Referencias")[0]
    for author in ["Preskill", "Kalman", "Mayne", "Garone", "Ames", "Stokes", "Salimans",
                   "Amodei", "Manheim", "Omohundro", "Hadfield-Menell", "Moura", "Hubinger"]:
        check(author in body, f"reference cited in body: {author}")

    # ---------------- table 2 parameters ----------------
    rows2 = table_rows("tabla2.md")
    check(len(rows2) == 11, "tabla2 has 11 parameter rows")
    check(any("0.09 / 15" in r[3] for r in rows2), "tabla2 limits consistent")

    print(f"\n{N_CHECKS - len(FAILS)}/{N_CHECKS} checks passed")
    if FAILS:
        print("PAPER AUDIT FAILED")
        for f in FAILS:
            print(" -", f)
        sys.exit(1)
    print("ALL PAPER AUDIT CHECKS PASSED")


if __name__ == "__main__":
    main()
