"""Automated consistency audit of tables, counts, cross-references and references."""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PAPER = os.path.join(ROOT, "paper")
RES = os.path.join(HERE, "results")
errors = []
checks = []


def check(cond, msg):
    checks.append(msg)
    if not cond:
        errors.append(msg)
    print(("PASS: " if cond else "FAIL: ") + msg)


raw = json.load(open(os.path.join(RES, "raw_results.json")))
R = raw["results"]
supp = json.load(open(os.path.join(RES, "supplementary_results.json")))
text = open(os.path.join(PAPER, "main.md"), encoding="utf-8").read()
body = text.split("## Referencias")[0]
refs_part = text.split("## Referencias")[1]
readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
bib = open(os.path.join(PAPER, "refs.bib"), encoding="utf-8").read()

# 1. Run counts and structure
check(len(R) == 132, f"raw_results has 132 runs (got {len(R)})")
check(len(supp) == 90, f"supplementary_results has 90 runs (got {len(supp)})")
expected_main = {"ideal_exact": 30, "noisy_exact": 30, "ideal_shots64": 30,
                 "noisy_shots64": 30, "deep_noisy_shots64": 12}
for s, n in expected_main.items():
    got = len([r for r in R if r["setting"] == s])
    check(got == n, f"setting {s}: {n} runs (got {got})")
check(len([r for r in supp if r["exp"] == "shot_sweep"]) == 80, "shot sweep: 80 runs")
check(len([r for r in supp if r["exp"] == "kappa_ablation"]) == 10, "kappa ablation: 10 runs")
check(len({r["seed"] for r in R if r["setting"] == "ideal_exact"}) == 5, "5 seeds in main settings")
check(len({r["seed"] for r in R if r["setting"] == "deep_noisy_shots64"}) == 3, "3 seeds in stress setting")


def mean_std(mean, std):
    return f"{mean:.4f}\u00a0±\u00a0{std:.4f}"


def compute(setting, method, key):
    rs = [r for r in R if r["setting"] == setting and r["method"] == method]
    vals = np.array([r["summaries"][key] for r in rs])
    return mean_std(vals.mean(), vals.std(ddof=1))


def parse_table(path):
    rows = []
    for ln in open(os.path.join(PAPER, "tables", path), encoding="utf-8"):
        ln = ln.strip()
        if ln.startswith("|") and not set(ln.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            cells = [c.strip() for c in ln.strip("|").split("|")]
            rows.append(cells)
    return rows[1:]  # skip header


label_to_method = {
    "PG-SGD": "PG-SGD",
    "PG-Adam": "PG-Adam",
    "QNG fijo, λ = 0.05": "QNG (lambda=0.05)",
    "QNG fijo, λ = 0.30": "QNG (lambda=0.30)",
    "**QNA-TR (propuesto)**": "QNA (proposed)",
}
# Tables 1 and 2
for fname, key, ncols in [("tabla1.md", "final_J", 5), ("tabla2.md", "final_J", 5)]:
    key = "final_J" if fname == "tabla1.md" else "auc_25"
    rows = parse_table(fname)
    check(len(rows) == 5, f"{fname}: 5 method rows")
    settings_order = ["ideal_exact", "noisy_exact", "ideal_shots64", "noisy_shots64", "deep_noisy_shots64"]
    for row in rows:
        method = label_to_method[row[0]]
        for j, s in enumerate(settings_order):
            if row[0] == "PG-SGD" and s == "deep_noisy_shots64":
                ok = row[1 + j] == "—"
            else:
                exp = compute(s, method, key)
                ok = row[1 + j] == exp
            if not ok:
                check(False, f"{fname} {row[0]} / {s}: table='{row[1+j]}' expected='{exp}'")
    check(all(not e.startswith(f"{fname} ") for e in errors), f"{fname}: all cells match raw_results.json")

# Tables 3 and 4 (shot sweep)
for fname, key in [("tabla3.md", "auc_25"), ("tabla4.md", "final_J")]:
    rows = parse_table(fname)
    check(len(rows) == 4, f"{fname}: 4 method rows")
    sw_methods = ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]
    for row, m in zip(rows, sw_methods):
        for j, sh in enumerate([16, 64, 256, 0]):
            rs = [r for r in supp if r["exp"] == "shot_sweep" and r["shots"] == sh and r["method"] == m]
            vals = np.array([r[key] for r in rs])
            exp = mean_std(vals.mean(), vals.std(ddof=1))
            if row[1 + j] != exp:
                check(False, f"{fname} {m} shots={sh}: table='{row[1+j]}' expected='{exp}'")
    check(all(not e.startswith(f"{fname} ") for e in errors), f"{fname}: all cells match supplementary_results.json")

# Table 5 (kappa ablation)
rows = parse_table("tabla5.md")
for row, m in zip(rows, ["QNA (proposed)", "QNA kappa=0.5"]):
    for j, key in enumerate(["final_J", "auc_25"]):
        rs = [r for r in supp if r["exp"] == "kappa_ablation" and r["method"] == m]
        vals = np.array([r[key] for r in rs])
        exp = mean_std(vals.mean(), vals.std(ddof=1))
        if row[1 + j] != exp:
            check(False, f"tabla5 {m} {key}: table='{row[1+j]}' expected='{exp}'")
check(all(not e.startswith("tabla5 ") for e in errors), "tabla5: all cells match supplementary_results.json")

# 2. Key numerical claims in the text
def mean_of(setting, method, key):
    return np.mean([r["summaries"][key] for r in R if r["setting"] == setting and r["method"] == method])


core = ["ideal_exact", "noisy_exact", "ideal_shots64", "noisy_shots64"]
qna_auc = [mean_of(s, "QNA (proposed)", "auc_25") for s in core]
first_auc = [mean_of(s, m, "auc_25") for s in core for m in ["PG-SGD", "PG-Adam"]]
check(f"{min(qna_auc):.4f}–{max(qna_auc):.4f}" == "0.4953–0.6279",
      "legacy suite QNA AUC25 range (0.4953–0.6279) matches raw_results")
check(f"{min(first_auc):.4f}–{max(first_auc):.4f}" == "0.3190–0.4133",
      "legacy suite first-order AUC range (0.3190–0.4133) matches raw_results")
# QNA highest AUC25 in 3/4 settings
wins25 = 0
wins50 = 0
wins100 = 0
for s in core:
    best25 = max(mean_of(s, m, "auc_25") for m in ["QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"])
    best50 = max(mean_of(s, m, "auc_50") for m in ["QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"])
    best100 = max(mean_of(s, m, "auc_100") for m in ["QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"])
    wins25 += mean_of(s, "QNA (proposed)", "auc_25") == best25
    wins50 += mean_of(s, "QNA (proposed)", "auc_50") == best50
    wins100 += mean_of(s, "QNA (proposed)", "auc_100") == best100
check((wins25, wins50, wins100) == (3, 3, 3), f"QNA wins AUC25/50/100 in 3/4 settings (got {wins25},{wins50},{wins100})")
# stress final means
stress = {m: mean_of("deep_noisy_shots64", m, "final_J") for m in
          ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]}
check(max(stress, key=stress.get) == "QNA (proposed)" and abs(stress["QNA (proposed)"] - 0.4236) < 5e-5,
      f"stress best mean J final is QNA-TR ({stress['QNA (proposed)']:.4f})")
check(abs(stress["QNA (proposed)"] - stress["QNG (lambda=0.05)"]) < 0.002,
      "stress QNA-TR vs QNG(0.05) difference is small (<0.002)")
# shot sweep monotonicity and values
auc_sw = {}
for sh in [16, 64, 256, 0]:
    vals = [r["auc_25"] for r in supp if r["exp"] == "shot_sweep" and r["shots"] == sh and r["method"] == "QNA (proposed)"]
    auc_sw[sh] = float(np.mean(vals))
check(all(auc_sw[a] < auc_sw[b] for a, b in [(16, 64), (64, 256), (256, 0)]),
      f"QNA-TR AUC25 increases monotonically with shots: {[round(auc_sw[s], 4) for s in [16, 64, 256, 0]]}")
# final means QNA shots sweep
fin_sw = {}
for sh in [16, 64, 256, 0]:
    vals = [r["final_J"] for r in supp if r["exp"] == "shot_sweep" and r["shots"] == sh and r["method"] == "QNA (proposed)"]
    fin_sw[sh] = float(np.mean(vals))
check(all(abs(fin_sw[s] - v) < 5e-5 for s, v in zip([16, 64, 256, 0], [0.5545, 0.5534, 0.5554, 0.5642])),
      f"QNA-TR final J in shot sweep matches text: {[round(fin_sw[s], 4) for s in [16, 64, 256, 0]]}")
# kappa ablation
for m, vals in [("QNA (proposed)", (0.5534, 0.4953)), ("QNA kappa=0.5", (0.5625, 0.4565))]:
    rs = [r for r in supp if r["exp"] == "kappa_ablation" and r["method"] == m]
    fj = np.mean([r["final_J"] for r in rs]); au = np.mean([r["auc_25"] for r in rs])
    check(abs(fj - vals[0]) < 5e-5 and abs(au - vals[1]) < 5e-5, f"kappa ablation numbers for {m} match text")
# TR ablation identical in noisy_shots64
for key in ["final_J", "auc_25"]:
    a = [r["summaries"][key] for r in R if r["setting"] == "noisy_shots64" and r["method"] == "QNA (proposed)"]
    b = [r["summaries"][key] for r in R if r["setting"] == "noisy_shots64" and r["method"] == "QNA w/o TR"]
    check(np.allclose(a, b), f"QNA vs QNA w/o TR identical in noisy_shots64 for {key}")
# Helstrom
check("0.728553" in open(os.path.join(RES, "test_simulator.log")).read(), "test_simulator.log reports Helstrom 0.728553")
check("Mixed-state QFIM check" in open(os.path.join(RES, "test_simulator.log")).read(), "test_simulator.log has mixed-state QFIM check")

# 2b. Extended experiments (v0.3)
ext = json.load(open(os.path.join(RES, "extended_results.json")))["results"]
check(len(ext) == 268, f"extended_results has 268 runs (got {len(ext)})")
for sc, n in [("noise_sweep", 80), ("depth_sweep", 64), ("low_shot_sweep", 64),
              ("parity_task", 20), ("k8_task", 20), ("reward_shift", 20)]:
    got = len([r for r in ext if r["scenario"] == sc])
    check(got == n, f"extended scenario {sc}: {n} runs (got {got})")


def ext_ms(a, b):
    return f"{a:.4f}\u00a0±\u00a0{b:.4f}"


def ext_cell(sc, axis, val, method, key):
    rs = [r for r in ext if r["scenario"] == sc and r[axis] == val and r["method"] == method]
    vals = np.array([r[key] for r in rs])
    return ext_ms(vals.mean(), vals.std(ddof=1))


ext_label_to_method = {
    "PG-Adam": "PG-Adam",
    "QNG fijo, λ = 0.05": "QNG (lambda=0.05)",
    "QNG fijo, λ = 0.30": "QNG (lambda=0.30)",
    "**QNA-TR (propuesto)**": "QNA (proposed)",
}
for fname, sc, axis, vals, key in [
    ("tabla6.md", "noise_sweep", "p_noise", [0.0, 0.02, 0.05, 0.08, 0.12], "final_J"),
    ("tabla7.md", "depth_sweep", "layers", [2, 3, 5, 7], "final_J"),
    ("tabla8.md", "low_shot_sweep", "shots", [4, 8, 16, 64], "final_J"),
]:
    rows = parse_table(fname)
    for row in rows:
        m = ext_label_to_method[row[0]]
        for j, v in enumerate(vals):
            exp = ext_cell(sc, axis, v, m, key)
            if row[1 + j] != exp:
                check(False, f"{fname} {m} {axis}={v}: table='{row[1+j]}' expected='{exp}'")
    check(all(not e.startswith(f"{fname} ") for e in errors), f"{fname}: all cells match extended_results.json")

# tabla9
rows = parse_table("tabla9.md")
for row in rows:
    m = ext_label_to_method[row[0]]
    exp_cells = [ext_cell("parity_task", "value", "parity", m, "final_J"),
                 ext_cell("parity_task", "value", "parity", m, "auc_25"),
                 ext_cell("k8_task", "value", "k8", m, "final_J"),
                 ext_cell("k8_task", "value", "k8", m, "auc_25")]
    for j, exp in enumerate(exp_cells):
        if row[1 + j] != exp:
            check(False, f"tabla9 {m} col {j+1}: table='{row[1+j]}' expected='{exp}'")
check(all(not e.startswith("tabla9 ") for e in errors), "tabla9: all cells match extended_results.json")

# tabla10
rows = parse_table("tabla10.md")
for row in rows:
    m = ext_label_to_method[row[0]]
    rs = [r for r in ext if r["scenario"] == "reward_shift" and r["method"] == m]
    for j, key in enumerate(["pre_shift_level", "post_initial_J", "final_J", "post_auc_50"]):
        vals = np.array([r[key] for r in rs])
        exp = ext_ms(vals.mean(), vals.std(ddof=1))
        if row[1 + j] != exp:
            check(False, f"tabla10 {m} {key}: table='{row[1+j]}' expected='{exp}'")
    rec = [r["recovery_steps"] for r in rs if r["recovery_steps"] >= 0]
    exp_rec = f"{np.mean(rec):.1f} ({len(rec)}/{len(rs)})"
    if row[5] != exp_rec:
        check(False, f"tabla10 {m} recovery: table='{row[5]}' expected='{exp_rec}'")
check(all(not e.startswith("tabla10 ") for e in errors), "tabla10: all cells match extended_results.json")

# Key extended claims in text
def emean(sc, m, key, **conds):
    rs = [r for r in ext if r["scenario"] == sc and r["method"] == m and all(r[k] == v for k, v in conds.items())]
    return float(np.mean([r[key] for r in rs]))

# noise: QNA highest AUC25 at all p and final collapse
win_noise = 0
for pv in [0.0, 0.02, 0.05, 0.08, 0.12]:
    best = max(emean("noise_sweep", m, "auc_25", p_noise=pv)
               for m in ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"])
    win_noise += emean("noise_sweep", "QNA (proposed)", "auc_25", p_noise=pv) == best
check(win_noise == 5, f"QNA has highest AUC25 at all 5 noise levels (got {win_noise}/5)")
check(abs(emean("noise_sweep", "QNA (proposed)", "final_J", p_noise=0.0) - 0.7088) < 5e-5 and
      abs(emean("noise_sweep", "QNA (proposed)", "final_J", p_noise=0.12) - 0.4241) < 5e-5,
      "noise sweep QNA final J endpoints 0.7088 -> 0.4241 match text")
# depth
check(emean("depth_sweep", "PG-Adam", "final_J", layers=2) == max(emean("depth_sweep", m, "final_J", layers=2)
      for m in ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]),
      "depth L=2: PG-Adam has highest final J")
check(emean("depth_sweep", "QNA (proposed)", "final_J", layers=5) == max(emean("depth_sweep", m, "final_J", layers=5)
      for m in ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]),
      "depth L=5: QNA has highest final J")
check(emean("depth_sweep", "QNG (lambda=0.30)", "final_J", layers=7) == max(emean("depth_sweep", m, "final_J", layers=7)
      for m in ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]),
      "depth L=7: QNG(0.30) has highest final J")
# low shots
check(emean("low_shot_sweep", "QNG (lambda=0.05)", "auc_25", shots=4) == max(emean("low_shot_sweep", m, "auc_25", shots=4)
      for m in ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]),
      "shots S=4: QNG(0.05) has highest AUC25")
check(emean("low_shot_sweep", "QNA (proposed)", "auc_25", shots=64) == max(emean("low_shot_sweep", m, "auc_25", shots=64)
      for m in ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]),
      "shots S=64: QNA has highest AUC25")
# parity / K8
check(emean("parity_task", "PG-Adam", "final_J", value="parity") == max(emean("parity_task", m, "final_J", value="parity")
      for m in ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]),
      "parity task: PG-Adam has highest final J")
check(emean("k8_task", "PG-Adam", "final_J", value="k8") == max(emean("k8_task", m, "final_J", value="k8")
      for m in ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]),
      "K=8 task: PG-Adam has highest final J")
# reward shift numbers
for m, rec_exp, pre_exp, post_exp in [("PG-Adam", 44.2, 0.5573, 0.1448), ("QNG (lambda=0.05)", 14.4, 0.5620, 0.1415),
                                      ("QNG (lambda=0.30)", 18.8, 0.5531, 0.1480), ("QNA (proposed)", 14.2, 0.5620, 0.1417)]:
    rs = [r for r in ext if r["scenario"] == "reward_shift" and r["method"] == m]
    rec = np.mean([r["recovery_steps"] for r in rs])
    pre = np.mean([r["pre_shift_level"] for r in rs]); post = np.mean([r["post_initial_J"] for r in rs])
    check(abs(rec - rec_exp) < 0.06 and abs(pre - pre_exp) < 5e-5 and abs(post - post_exp) < 5e-5,
          f"reward shift {m}: recovery {rec:.1f}, pre {pre:.4f}, post {post:.4f} match text")
# QNA lambda and SNR around shift
rs = [r for r in ext if r["scenario"] == "reward_shift" and r["method"] == "QNA (proposed)"]
lam_pre = np.mean([np.median(r["history"]["lam"][65:80]) for r in rs])
lam_post = np.mean([np.median(r["history"]["lam"][80:86]) for r in rs])
lam_end = np.mean([np.median(r["history"]["lam"][-20:]) for r in rs])
snr_pre = np.mean([np.median(r["history"]["snr"][65:80]) for r in rs])
snr_post = np.mean([np.median(r["history"]["snr"][80:86]) for r in rs])
print(f"QNA reward shift diagnostics: lam pre/post/end={lam_pre:.3f}/{lam_post:.3f}/{lam_end:.3f}; snr={snr_pre:.2f}/{snr_post:.2f}")
check(abs(lam_pre - 0.082) < 5e-4 and abs(lam_post - 0.023) < 1e-3 and abs(lam_end - 0.067) < 2e-3,
      "QNA lambda trajectory 0.082 -> 0.023 -> 0.067 matches text")
check(abs(snr_pre - 1.26) < 0.02 and abs(snr_post - 5.75) < 0.05,
      "QNA SNR 1.26 -> 5.75 around reward shift matches text")
check("268 ejecuciones" in body and "490 en total" in body, "text reports 268 extended runs and 490 total runs")

# 2c. Fair-comparison suite (v0.4)
grid = json.load(open(os.path.join(RES, "lambda_grid_results.json")))["results"]
fair = json.load(open(os.path.join(RES, "fair_baselines_results.json")))["results"]
valr = json.load(open(os.path.join(RES, "validation_10seeds_results.json")))["results"]
shiftr = json.load(open(os.path.join(RES, "shift_fair_results.json")))
probes = json.load(open(os.path.join(RES, "probes_results.json")))
check(len(grid) == 440, f"lambda grid has 440 runs (got {len(grid)})")
check(len(fair) == 385, f"fair baselines have 385 runs (got {len(fair)})")
check(len(valr) == 400, f"10-seed validation has 400 runs (got {len(valr)})")
check(len(shiftr) == 40, f"fair reward-shift suite has 40 runs (got {len(shiftr)})")
check(len(probes) == 17, f"follow-up probes have 17 runs (got {len(probes)})")
for sc, n in [("ideal_exact", 50), ("noisy_exact", 50), ("ideal_shots64", 50), ("noisy_shots64", 50),
              ("parity_task", 50), ("low_shot_s4", 40), ("noise_p012", 40), ("depth_l7", 40),
              ("depth_l2", 40), ("stress_l5_p008", 30)]:
    got = len([r for r in grid if r["scenario"] == sc])
    check(got == n, f"grid scenario {sc}: {n} runs (got {got})")
# no missing values in new tables
for fn in ["tabla11.md", "tabla12.md", "tabla13.md", "tabla14.md", "tabla15.md", "tabla16.md"]:
    content = open(os.path.join(PAPER, "tables", fn), encoding="utf-8").read()
    check("nan" not in content.lower() and "—" not in content, f"{fn}: no missing/NaN cells")


def gv(sc, lam, key):
    rs = [r[key] for r in grid if r["scenario"] == sc and r["lam"] == lam]
    return float(np.mean(rs))


def lv(sc, key):
    # QNA legacy in core from raw_results, in extended from extended_results
    if sc in ("ideal_exact", "noisy_exact", "ideal_shots64", "noisy_shots64"):
        return mean_of(sc, "QNA (proposed)", key)
    task, ax, v = {"parity_task": ("parity_task", "value", "parity"),
                   "low_shot_s4": ("low_shot_sweep", "shots", 4),
                   "noise_p012": ("noise_sweep", "p_noise", 0.12),
                   "depth_l7": ("depth_sweep", "layers", 7)}[sc]
    rs = [r for r in ext if r["scenario"] == task and r[ax] == v and r["method"] == "QNA (proposed)"]
    return float(np.mean([r[key] for r in rs]))


# Best fixed lambda beats QNA legacy AUC25 in all 9 grid scenarios
core4 = ["ideal_exact", "noisy_exact", "ideal_shots64", "noisy_shots64"]
ext5 = ["parity_task", "low_shot_s4", "noise_p012", "depth_l7", "stress_l5_p008"]
beats = 0
for sc in core4 + ext5:
    best = max(gv(sc, lam, "auc_25") for lam in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
    qna_auc = lv(sc, "auc_25") if sc != "stress_l5_p008" else mean_of("deep_noisy_shots64", "QNA (proposed)", "auc_25")
    beats += best > qna_auc
check(beats == 9, f"best fixed lambda beats QNA legacy AUC25 in 9/9 grid scenarios (got {beats}/9)")
single05 = all(gv(sc, 0.005, "auc_25") >= lv(sc, "auc_25") - 1e-12 for sc in core4)
check(single05, "single fixed lambda=0.005 AUC25 >= QNA legacy in all 4 core scenarios")
v2_ideal = float(np.mean([r["auc_25"] for r in fair if r["scenario"] == "ideal_shots64" and r["method"] == "QNA-v2 lam_max=0.05 s0=0.5"]))
v2_noisy = float(np.mean([r["auc_25"] for r in fair if r["scenario"] == "noisy_shots64" and r["method"] == "QNA-v2 lam_max=0.05 s0=0.5"]))
check(v2_ideal < gv("ideal_shots64", 0.005, "auc_25") and v2_noisy < gv("noisy_shots64", 0.005, "auc_25"),
      "QNA-v2 AUC25 below fixed lambda=0.005 in ideal64 and noisy64")
# key numbers in text
for needle in ["0.6291", "0.6253", "0.5027", "0.5732", "0.4779", "0.6239", "0.4967", "0.4741"]:
    check(needle in body, f"new fair-comparison number present in text: {needle}")


def vv(sc, m, key):
    return np.array([r[key] for r in sorted([r for r in valr if r["scenario"] == sc and r["method"] == m], key=lambda r: r["seed"])])


for sc, exp_diff, exp_better in [("ideal_shots64", -0.0174, 0), ("noisy_shots64", -0.0030, 0), ("low_shot_s4", -0.0304, 1)]:
    d = vv(sc, "QNA-TR legacy", "auc_25") - vv(sc, "QNG lam=0.005", "auc_25")
    check(abs(d.mean() - exp_diff) < 5e-5 and int(np.sum(d > 0)) == exp_better,
          f"10-seed paired diff QNA legacy vs QNG .005 in {sc}: {d.mean():+.4f}, seeds better {int(np.sum(d>0))}/10")
d_v2 = vv("ideal_shots64", "QNA-v2 debiased", "auc_25") - vv("ideal_shots64", "QNG lam=0.005", "auc_25")
check(abs(d_v2.mean() + 0.0025) < 5e-5, f"10-seed paired diff QNA-v2 vs QNG .005 ideal64: {d_v2.mean():+.4f}")
# logs
snr_log = open(os.path.join(RES, "test_snr_estimator.log")).read()
check("1.03" in snr_log and "0.33" in snr_log and "SNR ESTIMATOR CHECK PASSED" in snr_log,
      "SNR synthetic log reports old floor 1.03 and debiased mean 0.33")
quad_log = open(os.path.join(RES, "test_theory_quadratic.log")).read()
check("0.126886" in quad_log and "0.031091" in quad_log and "QUADRATIC THEOREM CHECK PASSED" in quad_log,
      "quadratic controlled log reports empirical gaps 0.126886 and 0.031091")
sim_log = open(os.path.join(RES, "test_simulator.log")).read()
check("0.466506" in sim_log and "Lemma 1 Bures remainder" in sim_log, "simulator log has K=8 Helstrom limit and Lemma 1 remainder check")
# probes
k8l5 = [r["final_J"] for r in probes if r["kind"] == "k8" and r["L"] == 5]
check(len(k8l5) == 3 and all(abs(x - 0.300) < 0.001 for x in k8l5), "K=8 L=5 probes final J ~0.300")
l2pg = [r for r in probes if r["kind"] == "l2" and r["label"].startswith("L2 PG-Adam 800")][0]["final_J"]
l2qng = [r for r in probes if r["kind"] == "l2" and r["label"].startswith("L2 QNG")][0]["final_J"]
check(abs(l2pg - 0.4258) < 5e-4 and abs(l2qng - 0.3890) < 5e-4, "L=2 probes: PG-Adam 0.4258, QNG 0.3890")
restarts = [r["best_J"] for r in probes if r["kind"] == "l2" and "restart" in r["label"] and r["best_J"] > 0.42]
check(len(restarts) == 6, f"L=2 restarts reach ~0.426 in 6/8 (got {len(restarts)}/8)")
# reward shift fair numbers
for m, exp_rec in [("QNG lam=0.005", 14.6), ("QNA-TR legacy", 14.2), ("PG-Adam", 44.2), ("QNA-v2 debiased", 14.0)]:
    rs = [r for r in shiftr if r["method"] == m]
    rec = np.mean([r["recovery_steps"] for r in rs])
    check(abs(rec - exp_rec) < 0.06, f"fair reward shift {m}: recovery {rec:.1f} matches {exp_rec}")

# 3. Cross-references, figures, tables
headings = re.findall(r"^#{2,3}\s+(\d+(?:\.\d+)?)\.", text, flags=re.M)
sec_refs = re.findall(r"Sección\s+(\d+(?:\.\d+)?)", body)
missing_secs = [s for s in sec_refs if s not in headings]
check(not missing_secs, f"all 'Sección X' references exist (missing: {missing_secs})")
fig_refs = sorted(set(int(x) for x in re.findall(r"Figura\s+(\d+)", body)))
tab_refs = sorted(set(int(x) for x in re.findall(r"Tabla\s+(\d+)", body)))
check(set(range(1, 7)).issubset(fig_refs) and all(f"figures/fig_" in m for m in re.findall(r"\[\[fig:([^\]]+)\]\]", text)),
      f"figures 1-6 referenced/embedded (referenced: {fig_refs})")
check(set(range(1, 17)).issubset(tab_refs), f"tables 1-16 referenced (referenced: {tab_refs})")
for rel in ["figures/fig_framework.png", "figures/fig_learning_curves.png", "figures/fig_diagnostics.png",
            "figures/fig_stress.png", "figures/fig_extended.png", "tables/tabla1.md", "tables/tabla5.md",
            "tables/tabla6.md", "tables/tabla10.md", "figures/fig_lambda_grid.png",
            "tables/tabla11.md", "tables/tabla16.md"]:
    check(os.path.exists(os.path.join(PAPER, rel)), f"asset exists: paper/{rel}")

# 4. References and bibliography
bib_entries = re.findall(r"@\w+\{([^,]+),", bib)
ref_paras = [p.strip() for p in refs_part.strip().split("\n\n") if p.strip()]
check(len(bib_entries) == 34, f"refs.bib has 34 entries (got {len(bib_entries)})")
check(len(ref_paras) == len(bib_entries), f"reference list count ({len(ref_paras)}) equals refs.bib ({len(bib_entries)})")
# every bib entry has author, title, year
for key in re.findall(r"@\w+\{([^,]+),([^@]*)", bib):
    name, content = key
    fields = set(re.findall(r"(\w+)\s*=", content))
    required = {"author", "title", "year"} & fields
    if required != {"author", "title", "year"}:
        check(False, f"bib entry {name} missing author/title/year (has {sorted(fields)})")
check(all(not e.startswith("bib entry") for e in errors), "every refs.bib entry has author, title and year")
# check cited surnames appear in reference list
surnames = set(re.findall(r"([A-ZÁÉÍÓÚ][a-záéíóúñ]+)(?:\s+(?:et al\.|y\s+[A-ZÁÉÍÓÚ][a-záéíóúñ]+))?,?\s*\(?(\d{4}[ab]?)\)?", body))
for surname, year in [("Wang", "2021"), ("Temme", "2017"), ("Kakade", "2001"), ("Amari", "1998"),
                      ("Williams", "1992"), ("Sutton", "2018"), ("Atif", "2022"), ("Alwan", "2026"),
                      ("Schulman", "2015"), ("Martens", "2015"), ("Levenberg", "1944"),
                      ("Marquardt", "1963"), ("Giwa", "2026")]:
    pat = re.compile(surname + r"[^\n]{0,160}" + year)
    check(bool(pat.search(refs_part)), f"reference list contains {surname} ({year})")
# stale strings
for stale in ["60 suplementarias", "row-major", "0.02–0.03 al inicio", "semillas independientes por método"]:
    check(stale not in text, f"stale text removed from main.md: '{stale}'")
# notation-collision regressions (P = parameter count, S = shots/context, p = depolarizing probability)
for symbol, msg in [(r"\mathbb{R}^p", "parameter dimension use P, not p"),
                    ("\\operatorname{Tr}(M_k)/p", "metric scale uses /P, not /p"),
                    ("$M=64$", "shots per context use S, not M"),
                    ("I_p", "identity uses I_P, not I_p"),
                    ("$2p$", "parameter-shift cost uses 2P, not 2p")]:
    check(symbol not in text, f"notation: {msg}")
for stale in ["26 entradas", "60 suplementarias"]:
    check(stale not in readme, f"stale text removed from README: '{stale}'")

print("\n==== AUDIT SUMMARY ====")
print(f"checks passed: {len(checks) - len(errors)} / {len(checks)}")
if errors:
    print("ERRORS:")
    for e in errors:
        print(" -", e)
    sys.exit(1)
print("ALL PAPER AUDIT CHECKS PASSED")
