"""Generate Tables 11-16 for the fair-comparison / negative-result revision (v0.4)."""
from __future__ import annotations
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "paper", "tables")
NB = "\u00a0"

grid = json.load(open(os.path.join(RES, "lambda_grid_results.json")))["results"]
fair = json.load(open(os.path.join(RES, "fair_baselines_results.json")))["results"]
val = json.load(open(os.path.join(RES, "validation_10seeds_results.json")))["results"]
shift = json.load(open(os.path.join(RES, "shift_fair_results.json")))
ext = json.load(open(os.path.join(RES, "extended_results.json")))["results"]
raw = json.load(open(os.path.join(RES, "raw_results.json")))["results"]

SCEN_MAP_GRID = {"ideal_exact": "ideal_exact", "noisy_exact": "noisy_exact", "ideal_64": "ideal_shots64",
                 "noisy_64": "noisy_shots64", "parity": "parity_task", "S4": "low_shot_s4",
                 "p12": "noise_p012", "L7": "depth_l7", "stress": "stress_l5_p008"}
SCEN_MAP_FAIR = {"ideal_64": "ideal_shots64", "noisy_64": "noisy_shots64", "noisy_exact": "noisy_exact",
                 "parity": "parity_task", "S4": "low_shot_s4", "p12": "noise_p012", "L7": "depth_l7",
                 "stress": "stress_l5_p008"}


def gmean(scen, lam, key):
    sc = SCEN_MAP_GRID[scen]
    rs = [r for r in grid if r["scenario"] == sc and r["lam"] == lam]
    return float(np.mean([r[key] for r in rs]))


def fmean(scen, method, key):
    if scen == "ideal_exact":
        # exact-gradient run: adaptive rule gives lambda_min=0.005, identical to fixed lambda=0.005
        return gmean("ideal_exact", 0.005, key)
    sc = SCEN_MAP_FAIR[scen]
    rs = [r for r in fair if r["scenario"] == sc and r["method"] == method]
    return float(np.mean([r[key] for r in rs]))


def legacy_mean(scen, key):
    # core scenarios from raw_results (same 5 seeds/streams); extended from extended_results
    if scen in ("ideal_exact", "noisy_exact", "ideal_64", "noisy_64"):
        k = {"ideal_exact": "ideal_exact", "noisy_exact": "noisy_exact", "ideal_64": "ideal_shots64",
             "noisy_64": "noisy_shots64"}[scen]
        rs = [r for r in raw if r["setting"] == k and r["method"] == "QNA (proposed)"]
        skey = {"final_J": "final_J", "auc_25": "auc_25"}[key]
        return float(np.mean([r["summaries"][skey] for r in rs]))
    task, ax, v = {"parity": ("parity_task", "value", "parity"), "S4": ("low_shot_sweep", "shots", 4),
                   "p12": ("noise_sweep", "p_noise", 0.12), "L7": ("depth_sweep", "layers", 7),
                   "stress": ("deep_noisy_shots64", None, None)}[scen]
    if task == "deep_noisy_shots64":
        rs = [r for r in raw if r["setting"] == "deep_noisy_shots64" and r["method"] == "QNA (proposed)"]
        return float(np.mean([r["summaries"][key] for r in rs]))
    rs = [r for r in ext if r["scenario"] == task and r[ax] == v and r["method"] == "QNA (proposed)"]
    return float(np.mean([r[key] for r in rs]))


def vmean(scen, method, key):
    sc = {"ideal_64": "ideal_shots64", "noisy_64": "noisy_shots64", "noisy_exact": "noisy_exact",
          "parity": "parity_task", "S4": "low_shot_s4"}[scen]
    rs = [r for r in val if r["scenario"] == sc and r["method"] == method]
    return float(np.mean([r[key] for r in rs]))


# ---------------- Table 11: AUC25 dense lambda grid (core) ----------------
LAMS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
cols = ["ideal_exact", "noisy_exact", "ideal_64", "noisy_64"]
lines = ["| $\\lambda$ fijo (η=1) | Ideal exacto | Ruidoso exacto | Ideal, 64 disp. | Ruidoso, 64 disp. |", "|---|---:|---:|---:|---:|"]
for lam in LAMS:
    lines.append(f"| {lam:g} | " + " | ".join(f"{gmean(c, lam, 'auc_25'):.4f}" for c in cols) + " |")
v2m = "QNA-v2 lam_max=0.05 s0=0.5"
lines.append("| QNA-TR legacy (ratio) | " + " | ".join(f"{legacy_mean(c, 'auc_25'):.4f}" for c in cols) + " |")
lines.append(f"| QNA-v2 (debiased, $\\lambda_{{\\max}}=0.05$) | " + " | ".join(f"{fmean(c, v2m, 'auc_25'):.4f}" for c in cols) + " |")
open(os.path.join(OUT, "tabla11.md"), "w").write("\n".join(lines) + "\n")

# ---------------- Table 12: AUC25 / Jfinal for extended scenarios ----------------
LAMS2 = [0.001, 0.005, 0.02, 0.05, 0.2, 0.5]
cols2 = ["parity", "S4", "p12", "L7", "stress"]
lines = ["| $\\lambda$ fijo (η=1) | Paridad (AUC / $J$) | $S=4$ (AUC / $J$) | $p=0.12$ (AUC / $J$) | $L=7$ (AUC / $J$) | Estrés (AUC / $J$) |",
         "|---|---:|---:|---:|---:|---:|"]
for lam in LAMS2:
    cells = []
    for c in cols2:
        cells.append(f"{gmean(c, lam, 'auc_25'):.4f}{NB}/{NB}{gmean(c, lam, 'final_J'):.4f}")
    lines.append(f"| {lam:g} | " + " | ".join(cells) + " |")
for lab in ["QNA-TR legacy", "QNA-v2"]:
    cells = []
    for c in cols2:
        if lab == "QNA-v2":
            au, fj = fmean(c, v2m, "auc_25"), fmean(c, v2m, "final_J")
        else:
            au, fj = legacy_mean(c, "auc_25"), legacy_mean(c, "final_J")
        cells.append(f"{au:.4f}{NB}/{NB}{fj:.4f}")
    lines.append(f"| {lab} | " + " | ".join(cells) + " |")
open(os.path.join(OUT, "tabla12.md"), "w").write("\n".join(lines) + "\n")

# ---------------- Tables 13 and 14: fair baselines (AUC25 / Jfinal) ----------------
FAIR_ROWS = [
    ("QNG fijo $\\lambda=0.001$", "grid", 0.001),
    ("QNG fijo $\\lambda=0.005$", "grid", 0.005),
    ("QNG fijo $\\lambda=0.02$", "grid", 0.02),
    ("QNG fijo $\\lambda=0.05$", "grid", 0.05),
    ("QNA-TR legacy (ratio)", "legacy", None),
    ("QNA-v2 ($\\lambda_{\\max}=0.05,s_0=0.5$)", "fair", "QNA-v2 lam_max=0.05 s0=0.5"),
    ("QNA-v2 ($\\lambda_{\\max}=0.02,s_0=0.5$)", "fair", "QNA-v2 lam_max=0.02 s0=0.5"),
    ("QNA-v2 ($\\lambda_{\\max}=0.10,s_0=1.0$)", "fair", "QNA-v2 lam_max=0.10 s0=1.0"),
    ("QNG+TR $\\lambda=0.02$", "fair", "QNG+TR lam=0.02"),
    ("QNG coseno $\\lambda=0.02$", "fair", "QNG cos lam=0.02"),
    ("QNG exp $\\lambda=0.02$", "fair", "QNG exp lam=0.02"),
    ("CFIM $\\lambda=0.20$", "fair", "CFIM lam=0.20"),
    ("CFIM $\\lambda=0.50$", "fair", "CFIM lam=0.50"),
    ("PG-Adam", "fair", "PG-Adam"),
]


def pg_mean(scen, key):
    if scen in ("ideal_exact", "noisy_exact", "ideal_64", "noisy_64", "stress"):
        k = {"ideal_exact": "ideal_exact", "noisy_exact": "noisy_exact", "ideal_64": "ideal_shots64",
             "noisy_64": "noisy_shots64", "stress": "deep_noisy_shots64"}[scen]
        rs = [r for r in raw if r["setting"] == k and r["method"] == "PG-Adam"]
        return float(np.mean([r["summaries"][key] for r in rs]))
    task, ax, v = {"parity": ("parity_task", "value", "parity"), "S4": ("low_shot_sweep", "shots", 4),
                   "p12": ("noise_sweep", "p_noise", 0.12), "L7": ("depth_sweep", "layers", 7)}[scen]
    rs = [r for r in ext if r["scenario"] == task and r[ax] == v and r["method"] == "PG-Adam"]
    return float(np.mean([r[key] for r in rs]))


def cell_for(kind, ref, scen, key):
    if kind == "grid":
        return gmean(scen, ref, key)
    if kind == "legacy":
        return legacy_mean(scen, key)
    if kind == "fair" and ref == "PG-Adam":
        return pg_mean(scen, key)
    return fmean(scen, ref, key)


def fair_table(cols, fname):
    hdr = " | ".join(f"{c} (AUC / $J$)" for c in cols)
    lines = [f"| Método | {hdr} |", "|---|" + "---:|" * len(cols)]
    for label, kind, ref in FAIR_ROWS:
        cells = []
        for c in cols:
            au = cell_for(kind, ref, c, "auc_25"); fj = cell_for(kind, ref, c, "final_J")
            cells.append(f"{au:.4f}{NB}/{NB}{fj:.4f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    open(os.path.join(OUT, fname), "w").write("\n".join(lines) + "\n")


fair_table(["ideal_64", "noisy_64", "noisy_exact", "parity"], "tabla13.md")
fair_table(["S4", "p12", "L7", "stress"], "tabla14.md")

# ---------------- Table 15: 10-seed validation (AUC25 / Jfinal) ----------------
val_methods = ["PG-Adam", "QNG lam=0.001", "QNG lam=0.005", "QNG lam=0.02", "QNG lam=0.05",
               "CFIM lam=0.20", "QNA-TR legacy", "QNA-v2 debiased"]
val_cols = ["ideal_64", "noisy_64", "noisy_exact", "parity", "S4"]
hdr = " | ".join(f"{c} (AUC / $J$)" for c in val_cols)
lines = [f"| Método | {hdr} |", "|---|" + "---:|" * len(val_cols)]
for m in val_methods:
    cells = [f"{vmean(c, m, 'auc_25'):.4f}{NB}/{NB}{vmean(c, m, 'final_J'):.4f}" for c in val_cols]
    lines.append(f"| {m} | " + " | ".join(cells) + " |")
open(os.path.join(OUT, "tabla15.md"), "w").write("\n".join(lines) + "\n")

# ---------------- Table 16: reward-shift fair comparison ----------------
shift_methods = ["PG-Adam", "QNG lam=0.001", "QNG lam=0.005", "QNG lam=0.02", "QNG lam=0.05",
                 "CFIM lam=0.20", "QNA-TR legacy", "QNA-v2 debiased"]
lines = ["| Método | $J$ pre | $J$ post-inicial | $J$ final | AUC$_{50}$ post | Pasos rec. | $\\lambda$ pre/post/final | SNR pre/post |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
for m in shift_methods:
    rs = [r for r in shift if r["method"] == m]
    rec = [r["recovery_steps"] for r in rs if r["recovery_steps"] >= 0]
    cells = [f"{np.mean([r['pre_shift_level'] for r in rs]):.4f}",
             f"{np.mean([r['post_initial_J'] for r in rs]):.4f}",
             f"{np.mean([r['final_J'] for r in rs]):.4f}",
             f"{np.mean([r['post_auc_50'] for r in rs]):.4f}",
             f"{np.mean(rec):.1f} ({len(rec)}/{len(rs)})",
             f"{np.mean([r['lam_pre'] for r in rs]):.3f}/{np.mean([r['lam_post'] for r in rs]):.3f}/{np.mean([r['lam_end'] for r in rs]):.3f}",
             f"{np.mean([r['snr_pre'] for r in rs]):.2f}/{np.mean([r['snr_post'] for r in rs]):.2f}"]
    lines.append(f"| {m} | " + " | ".join(cells) + " |")
open(os.path.join(OUT, "tabla16.md"), "w").write("\n".join(lines) + "\n")
print("fair tables 11-16 written")
