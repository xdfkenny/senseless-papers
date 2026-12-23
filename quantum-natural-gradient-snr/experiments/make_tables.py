"""Generate Markdown tables for the paper from raw experiment results."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "paper", "tables")
os.makedirs(OUT, exist_ok=True)
raw = json.load(open(os.path.join(RES, "raw_results.json")))
R = raw["results"]
supp = json.load(open(os.path.join(RES, "supplementary_results.json")))

METHOD_LABEL = {
    "PG-SGD": "PG-SGD",
    "PG-Adam": "PG-Adam",
    "QNG (lambda=0.05)": "QNG fijo, λ = 0.05",
    "QNG (lambda=0.30)": "QNG fijo, λ = 0.30",
    "QNA (proposed)": "**QNA-TR (propuesto)**",
    "QNA w/o TR": "QNA-TR sin región de confianza",
}
SETTING_METHODS = {
    "ideal_exact": ["PG-SGD", "PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"],
    "noisy_exact": ["PG-SGD", "PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"],
    "ideal_shots64": ["PG-SGD", "PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"],
    "noisy_shots64": ["PG-SGD", "PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"],
    "deep_noisy_shots64": ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"],
}


def cell(setting, method, key):
    rs = [r for r in R if r["setting"] == setting and r["method"] == method]
    vals = np.array([r["summaries"][key] for r in rs])
    return f"{vals.mean():.4f}\u00a0±\u00a0{vals.std(ddof=1):.4f}"


def table_metric(key, title_note):
    methods = ["PG-SGD", "PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]
    lines = ["| Método | Ideal exacto | Ruidoso exacto (p=0.05) | Ideal, 64 disp. | Ruidoso, 64 disp. (p=0.05) | Estrés L=5† |",
             "|---|---:|---:|---:|---:|---:|"]
    for m in methods:
        if m == "PG-SGD":
            stress = "—"
        else:
            stress = cell("deep_noisy_shots64", m, key)
        lines.append(f"| {METHOD_LABEL[m]} | {cell('ideal_exact', m, key)} | {cell('noisy_exact', m, key)} | "
                     f"{cell('ideal_shots64', m, key)} | {cell('noisy_shots64', m, key)} | {stress} |")
    return "\n".join(lines) + "\n"


open(os.path.join(OUT, "tabla1.md"), "w").write(table_metric("final_J", "final"))
open(os.path.join(OUT, "tabla2.md"), "w").write(table_metric("auc_25", "auc25"))

# shot sweep tables
methods_sw = ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]
for fname, key, header in [("tabla3.md", "auc_25", "AUC$_{25}$"), ("tabla4.md", "final_J", "$J$ final")]:
    lines = [f"| Método | S = 16 | S = 64 | S = 256 | S = ∞ (gradiente exacto) |", "|---|---:|---:|---:|---:|"]
    for m in methods_sw:
        cells = []
        for sh in [16, 64, 256, 0]:
            rs = [r for r in supp if r["exp"] == "shot_sweep" and r["shots"] == sh and r["method"] == m]
            vals = np.array([r[key] for r in rs])
            cells.append(f"{vals.mean():.4f}\u00a0±\u00a0{vals.std(ddof=1):.4f}")
        lines.append(f"| {METHOD_LABEL[m]} | " + " | ".join(cells) + " |")
    open(os.path.join(OUT, fname), "w").write("\n".join(lines) + "\n")

# kappa ablation
lines = ["| Variante (p=0.05, S=64) | $J$ final | AUC$_{25}$ |", "|---|---:|---:|"]
for m, lab in [("QNA (proposed)", "QNA-TR, κ = 0 (propuesto)"), ("QNA kappa=0.5", "QNA-TR, κ = 0.5 (métrica híbrida)")]:
    rs = [r for r in supp if r["exp"] == "kappa_ablation" and r["method"] == m]
    fj = np.array([r["final_J"] for r in rs]); au = np.array([r["auc_25"] for r in rs])
    lines.append(f"| {lab} | {fj.mean():.4f}\u00a0±\u00a0{fj.std(ddof=1):.4f} | {au.mean():.4f}\u00a0±\u00a0{au.std(ddof=1):.4f} |")
open(os.path.join(OUT, "tabla5.md"), "w").write("\n".join(lines) + "\n")
print("tables written")

# ---------------------------------------------------------------------------
# Extended experiments (v0.3)
# ---------------------------------------------------------------------------
ext_path = os.path.join(RES, "extended_results.json")
if os.path.exists(ext_path):
    ext = json.load(open(ext_path))["results"]

    def ext_ms(a, b):
        return f"{a:.4f}\u00a0±\u00a0{b:.4f}"

    ext_methods = ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]
    ext_label = {
        "PG-Adam": "PG-Adam",
        "QNG (lambda=0.05)": "QNG fijo, λ = 0.05",
        "QNG (lambda=0.30)": "QNG fijo, λ = 0.30",
        "QNA (proposed)": "**QNA-TR (propuesto)**",
    }

    def ext_cell(sc, axis, val, m, key, digits=4):
        rs = [r for r in ext if r["scenario"] == sc and r[axis] == val and r["method"] == m]
        if not rs:
            return "—"
        vals = np.array([r[key] for r in rs])
        return f"{vals.mean():.{digits}f}\u00a0±\u00a0{vals.std(ddof=1):.{digits}f}"

    def axis_table(sc, axis, vals, header_fmt, key="final_J", digits=4):
        hdr = " | ".join(header_fmt(v) for v in vals)
        sep = "---:|" * len(vals)
        lines = [f"| Método | {hdr} |", f"|---|{sep}"]
        for m in ext_methods:
            cells = [ext_cell(sc, axis, v, m, key, digits) for v in vals]
            lines.append(f"| {ext_label[m]} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"

    open(os.path.join(OUT, "tabla6.md"), "w").write(
        axis_table("noise_sweep", "p_noise", [0.0, 0.02, 0.05, 0.08, 0.12],
                   lambda v: f"p = {v:.2f}"))
    open(os.path.join(OUT, "tabla7.md"), "w").write(
        axis_table("depth_sweep", "layers", [2, 3, 5, 7], lambda v: f"L = {v}"))
    open(os.path.join(OUT, "tabla8.md"), "w").write(
        axis_table("low_shot_sweep", "shots", [4, 8, 16, 64], lambda v: f"S = {v}"))

    # Task variants: parity and K=8
    lines = ["| Método | Paridad: J final | Paridad: AUC$_{25}$ | K=8: J final | K=8: AUC$_{25}$ |",
             "|---|---:|---:|---:|---:|"]
    for m in ext_methods:
        cells = []
        for sc, val in [("parity_task", "parity"), ("k8_task", "k8")]:
            for key in ["final_J", "auc_25"]:
                cells.append(ext_cell(sc, "value", val, m, key))
        lines.append(f"| {ext_label[m]} | " + " | ".join(cells) + " |")
    open(os.path.join(OUT, "tabla9.md"), "w").write("\n".join(lines) + "\n")

    # Reward shift
    lines = ["| Método | J pre-cambio | J justo tras cambio | J final | AUC$_{50}$ post-cambio | Pasos de recuperación |",
             "|---|---:|---:|---:|---:|---:|"]
    for m in ext_methods:
        rs = [r for r in ext if r["scenario"] == "reward_shift" and r["method"] == m]
        pre = np.array([r["pre_shift_level"] for r in rs])
        post0 = np.array([r["post_initial_J"] for r in rs])
        fin = np.array([r["final_J"] for r in rs])
        post_auc = np.array([r["post_auc_50"] for r in rs])
        rec = [r["recovery_steps"] for r in rs if r["recovery_steps"] >= 0]
        rec_str = f"{np.mean(rec):.1f} ({len(rec)}/{len(rs)})" if rec else f"— (0/{len(rs)})"
        cells = [ext_ms(pre.mean(), pre.std(ddof=1)), ext_ms(post0.mean(), post0.std(ddof=1)),
                 ext_ms(fin.mean(), fin.std(ddof=1)), ext_ms(post_auc.mean(), post_auc.std(ddof=1)),
                 rec_str]
        lines.append(f"| {ext_label[m]} | " + " | ".join(cells) + " |")
    open(os.path.join(OUT, "tabla10.md"), "w").write("\n".join(lines) + "\n")
    print("extended tables written")
