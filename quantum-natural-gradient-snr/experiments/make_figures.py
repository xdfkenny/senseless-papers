"""Generate publication-style SVG/PDF/PNG figures from the experiment JSON files."""
from __future__ import annotations

import html
import json
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "paper", "figures")
os.makedirs(FIG, exist_ok=True)

COLORS = {
    "PG-SGD": "#8c564b",
    "PG-Adam": "#7f7f7f",
    "QNG (lambda=0.05)": "#1f77b4",
    "QNG (lambda=0.30)": "#2ca02c",
    "QNA (proposed)": "#d62728",
    "QNA w/o TR": "#ff7f0e",
}


def esc(s):
    return html.escape(str(s))


class SVG:
    def __init__(self, width, height, font_size=15):
        self.w, self.h = width, height
        self.fs = font_size
        self.parts = []
        self.parts.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">'
        )
        self.parts.append(f'<rect width="{width}" height="{height}" fill="white"/>')

    def add(self, s):
        self.parts.append(s)

    def line(self, x1, y1, x2, y2, stroke="#000", width=1.2, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{width}" opacity="{opacity}"{d}/>'
        )

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1, opacity=1.0, rx=0):
        self.parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}" rx="{rx}"/>'
        )

    def poly(self, pts, fill="none", stroke="none", sw=1, opacity=1.0):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.parts.append(
            f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"/>'
        )

    def polyline(self, pts, stroke="#000", sw=2.0, dash=None, opacity=1.0):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linejoin="round" stroke-linecap="round" opacity="{opacity}"{d}/>'
        )

    def text(self, x, y, s, size=None, anchor="start", fill="#000", weight="normal",
             style="normal", rotate=None):
        size = size or self.fs
        rot = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{fill}" font-weight="{weight}" font-style="{style}"{rot}>{esc(s)}</text>'
        )

    def finish(self):
        self.parts.append("</svg>")
        return "\n".join(self.parts)


def axes(svg, x0, y0, w, h, xlim, ylim, xticks, yticks, xlabel, ylabel, title=None,
         panel=None, xfmt="{:.0f}", yfmt="{:.2f}"):
    """Draw a standard plot frame and return data->pixel transform."""
    (xa, xb), (ya, yb) = xlim, ylim

    def X(v):
        return x0 + (v - xa) / (xb - xa) * w

    def Y(v):
        return y0 + h - (v - ya) / (yb - ya) * h

    # grid
    for yt in yticks:
        svg.line(x0, Y(yt), x0 + w, Y(yt), stroke="#dddddd", width=1.0)
        svg.text(x0 - 8, Y(yt) + 5, yfmt.format(yt), size=svg.fs - 2, anchor="end", fill="#333")
    for xt in xticks:
        svg.line(X(xt), y0, X(xt), y0 + h, stroke="#eeeeee", width=1.0)
        svg.text(X(xt), y0 + h + 22, xfmt.format(xt), size=svg.fs - 2, anchor="middle", fill="#333")
    svg.rect(x0, y0, w, h, fill="none", stroke="#222", sw=1.3)
    svg.text(x0 + w / 2, y0 + h + 48, xlabel, size=svg.fs, anchor="middle")
    svg.text(x0 - 56, y0 + h / 2, ylabel, size=svg.fs, anchor="middle", rotate=-90)
    if title:
        svg.text(x0 + w / 2, y0 - 12, title, size=svg.fs + 2, anchor="middle", weight="bold")
    if panel:
        svg.text(x0 - 48, y0 - 11, panel, size=svg.fs + 3, anchor="start", weight="bold")
    return X, Y


def legend(svg, x, y, items, ncol=1, dx=190, dy=22, size=None, sw=3):
    size = size or svg.fs - 2
    for i, (label, color, dash) in enumerate(items):
        r, c = divmod(i, ncol)
        xx = x + c * dx
        yy = y + r * dy
        svg.line(xx, yy, xx + 28, yy, stroke=color, width=sw, dash=dash)
        svg.text(xx + 36, yy + 5, label, size=size, fill="#111")


def learning_panel(svg, x0, y0, w, h, results, setting, methods, xlim=(0, 180),
                   ylim=(0.18, 0.75), xticks=(0, 30, 60, 90, 120, 150, 180),
                   yticks=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7), title="", panel=None,
                   xlabel="Iteración k", ylabel="Recompensa esperada  J(θ_k)"):
    X, Y = axes(svg, x0, y0, w, h, xlim, ylim, xticks, yticks, xlabel, ylabel,
                title=title, panel=panel)
    for m in methods:
        rs = [r for r in results if r["setting"] == setting and r["method"] == m]
        if not rs:
            continue
        J = np.array([r["history"]["J"] for r in rs])
        mean = J.mean(axis=0)
        std = J.std(axis=0, ddof=1) if J.shape[0] > 1 else np.zeros_like(mean)
        xs = np.arange(len(mean))
        lo = np.clip(mean - std, ylim[0], ylim[1])
        hi = np.clip(mean + std, ylim[0], ylim[1])
        pts = [(X(x), Y(v)) for x, v in zip(xs, hi)] + [(X(x), Y(v)) for x, v in zip(xs[::-1], lo[::-1])]
        svg.poly(pts, fill=COLORS[m], opacity=0.13)
        svg.polyline([(X(x), Y(v)) for x, v in zip(xs, mean)], stroke=COLORS[m], sw=2.6)


def fig_learning_curves():
    raw = json.load(open(os.path.join(RES, "raw_results.json")))["results"]
    methods = ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]
    W, H = 1400, 960
    svg = SVG(W, H, font_size=16)
    panels = [
        ("ideal_exact", "Ideal, gradiente exacto", "(a)"),
        ("noisy_exact", "Ruido depolarizante p=0.05, gradiente exacto", "(b)"),
        ("ideal_shots64", "Ideal, 64 disparos por contexto", "(c)"),
        ("noisy_shots64", "Ruido p=0.05, 64 disparos por contexto", "(d)"),
    ]
    positions = [(90, 82, 560, 330), (790, 82, 560, 330), (90, 560, 560, 330), (790, 560, 560, 330)]
    for (setting, title, panel), (x0, y0, w, h) in zip(panels, positions):
        learning_panel(svg, x0, y0, w, h, raw, setting, methods, title=title, panel=panel)
    items = [
        ("PG-Adam (λr=0.03)", COLORS["PG-Adam"], None),
        ("QNG fijo λ=0.05", COLORS["QNG (lambda=0.05)"], None),
        ("QNG fijo λ=0.30", COLORS["QNG (lambda=0.30)"], None),
        ("QNA-TR (propuesto)", COLORS["QNA (proposed)"], None),
    ]
    legend(svg, 250, 30, items, ncol=4, dx=250, size=15)
    out = os.path.join(FIG, "fig_learning_curves.svg")
    open(out, "w").write(svg.finish())
    return out


def fig_stress():
    raw = json.load(open(os.path.join(RES, "raw_results.json")))["results"]
    methods = ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]
    W, H = 800, 630
    svg = SVG(W, H, font_size=16)
    learning_panel(svg, 95, 70, 660, 400, raw, "deep_noisy_shots64", methods,
                   xlim=(0, 150), ylim=(0.20, 0.45),
                   xticks=(0, 25, 50, 75, 100, 125, 150),
                   yticks=(0.20, 0.25, 0.30, 0.35, 0.40, 0.45),
                   title="Estrés: L=5, p=0.08, 64 disparos por contexto",
                   ylabel="Recompensa esperada  J(θ_k)")
    items = [("PG-Adam", COLORS["PG-Adam"], None),
             ("QNG fijo λ=0.05", COLORS["QNG (lambda=0.05)"], None),
             ("QNG fijo λ=0.30", COLORS["QNG (lambda=0.30)"], None),
             ("QNA-TR (propuesto)", COLORS["QNA (proposed)"], None)]
    legend(svg, 110, 558, items, ncol=2, dx=300, dy=26, size=15)
    out = os.path.join(FIG, "fig_stress.svg")
    open(out, "w").write(svg.finish())
    return out


def fig_diagnostics():
    raw = json.load(open(os.path.join(RES, "raw_results.json")))["results"]
    supp = json.load(open(os.path.join(RES, "supplementary_results.json")))
    W, H = 1400, 610
    svg = SVG(W, H, font_size=16)

    # (a) SNR trajectories (median, IQR) for QNA, log y axis
    import math
    x0, y0, w, h = 95, 75, 555, 380
    X, Y = axes(svg, x0, y0, w, h, (0, 180), (-0.25, 2.5),
                (0, 30, 60, 90, 120, 150, 180), (0, 0.5, 1.0, 1.5, 2.0, 2.5),
                "Iteración k", "log₁₀ SNR_k", title="Señal-ruido durante el entrenamiento", panel="(a)",
                yfmt="{:.1f}")
    for setting, label, color, dash in [
        ("noisy_shots64", "QNA, p=0.05, 64 disparos", COLORS["QNA (proposed)"], None),
        ("ideal_shots64", "QNA, ideal, 64 disparos", "#1f77b4", "6,4"),
    ]:
        rs = [r for r in raw if r["setting"] == setting and r["method"] == "QNA (proposed)"]
        S = np.array([r["history"]["snr"] for r in rs])[:180]
        logS = np.log10(np.clip(S, 0.05, 400))
        med = np.clip(np.median(logS, axis=0), -0.25, 2.5)
        q1 = np.clip(np.percentile(logS, 25, axis=0), -0.25, 2.5)
        q3 = np.clip(np.percentile(logS, 75, axis=0), -0.25, 2.5)
        xs = np.arange(len(med))
        pts = [(X(x), Y(v)) for x, v in zip(xs, q3)] + [(X(x), Y(v)) for x, v in zip(xs[::-1], q1[::-1])]
        svg.poly(pts, fill=color, opacity=0.14)
        svg.polyline([(X(x), Y(v)) for x, v in zip(xs, med)], stroke=color, sw=2.4, dash=dash)
    # threshold s0 = 1  -> log10 = 0
    svg.line(X(0), Y(0.0), X(180), Y(0.0), stroke="#444", width=1.3, dash="4,4")
    svg.rect(X(148), Y(0.0) - 21, 100, 18, fill="white", opacity=0.9)
    svg.text(X(179), Y(0.0) - 7, "umbral s₀ = 1", size=13, anchor="end", fill="#444")
    legend(svg, 120, 525,
           [("QNA ruidoso (mediana, IQR)", COLORS["QNA (proposed)"], None),
            ("QNA ideal (mediana, IQR)", "#1f77b4", "6,4")],
           ncol=2, dx=255, size=14)

    # (b) AUC25 vs shots (categorical x positions)
    shots_vals = [16, 64, 256, 0]
    labels = ["16", "64", "256", "∞ (exacto)"]
    methods = ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]
    x2, y2, w2, h2 = 795, 75, 555, 380
    X2, Y2 = axes(svg, x2, y2, w2, h2, (-0.45, 3.45), (0.30, 0.55),
                  (0, 1, 2, 3), (0.30, 0.35, 0.40, 0.45, 0.50, 0.55),
                  "Disparos por contexto S", "AUC en las primeras 25 iteraciones",
                  title="Precisión vs. presupuesto de disparos (p=0.05)", panel="(b)",
                  yfmt="{:.2f}")
    for xi, lab in zip([0, 1, 2, 3], labels):
        svg.rect(X2(xi) - 29, y2 + h2 + 14, 58, 22, fill="white")
        svg.text(X2(xi), y2 + h2 + 30, lab, size=13, anchor="middle", fill="#222")
    offsets = [-0.18, -0.06, 0.06, 0.18]
    for m, off in zip(methods, offsets):
        means, stds = [], []
        for sh in shots_vals:
            rs = [r for r in supp if r["exp"] == "shot_sweep" and r["shots"] == sh and r["method"] == m]
            vals = np.array([r["auc_25"] for r in rs])
            means.append(vals.mean()); stds.append(vals.std(ddof=1))
        xs = [i + off for i in range(len(shots_vals))]
        svg.polyline([(X2(x), Y2(v)) for x, v in zip(xs, means)], stroke=COLORS[m], sw=2.4)
        for x, mu, sd in zip(xs, means, stds):
            svg.line(X2(x), Y2(mu - sd), X2(x), Y2(mu + sd), stroke=COLORS[m], width=1.4)
            svg.rect(X2(x) - 3.5, Y2(mu) - 3.5, 7, 7, fill=COLORS[m], rx=1)
    legend(svg, 825, 548,
           [("PG-Adam", COLORS["PG-Adam"], None),
            ("QNG λ=0.05", COLORS["QNG (lambda=0.05)"], None),
            ("QNG λ=0.30", COLORS["QNG (lambda=0.30)"], None),
            ("QNA-TR", COLORS["QNA (proposed)"], None)],
           ncol=4, dx=150, size=13)
    out = os.path.join(FIG, "fig_diagnostics.svg")
    open(out, "w").write(svg.finish())
    return out


def fig_schematic():
    W, H = 1400, 640
    svg = SVG(W, H, font_size=17)
    svg.rect(20, 20, 1360, 600, fill="#f7f9fc", stroke="#9fb3c8", sw=1.5, rx=18)
    svg.text(42, 54, "Optimizador clásico QNA-TR (bucle exterior)", size=19, weight="bold", fill="#1f3b57")

    # Quantum agent box
    svg.rect(55, 85, 440, 450, fill="#ffffff", stroke="#1f77b4", sw=2, rx=14)
    svg.text(80, 118, "Agente cuántico (PQC + mediciones)", size=17, weight="bold", fill="#1f77b4")
    boxes = [
        (135, ["Contexto cuántico  ρ_c", "(estado no ortogonal)"]),
        (215, ["Circuito variacional  U(θ)  +  canal ruidoso  E"]),
        (295, ["Medición  {Π_a}  →  política de Born", "π_θ(a|c) = Tr[Π_a ρ_θ(c)]"]),
        (375, ["Recompensa  R(c,a)  →  retorno  J(θ)"]),
    ]
    for (y, lines) in boxes:
        svg.rect(78, y, 394, 60, fill="#e8f1fb", stroke="#8fb3d9", sw=1.3, rx=8)
        if len(lines) == 1:
            svg.text(275, y + 36, lines[0], size=15, anchor="middle")
        else:
            svg.text(275, y + 25, lines[0], size=15, anchor="middle")
            svg.text(275, y + 47, lines[1], size=15, anchor="middle")
    for y1, y2 in [(195, 215), (275, 295), (355, 375)]:
        svg.line(275, y1, 275, y2, stroke="#1f77b4", width=1.8)
        svg.poly([(271, y2 - 7), (279, y2 - 7), (275, y2)], fill="#1f77b4")

    # Feedback arrow from optimizer to agent (routed below)
    svg.line(274, 535, 274, 514, stroke="#d62728", width=2.2)
    svg.poly([(268, 521), (280, 521), (274, 512)], fill="#d62728")
    svg.text(292, 560, "θ_(k+1)  (nuevos parámetros del circuito)", size=14, anchor="start", fill="#d62728")

    # Arrows from agent to optimizer
    svg.line(495, 165, 600, 165, stroke="#d62728", width=2.2)
    svg.poly([(593, 159), (593, 171), (602, 165)], fill="#d62728")
    svg.text(548, 151, "J(θ), ĝ_k", size=15, anchor="middle", fill="#d62728")
    svg.line(495, 405, 600, 405, stroke="#1f77b4", width=2.2)
    svg.poly([(593, 399), (593, 411), (602, 405)], fill="#1f77b4")
    svg.text(548, 390, "F^Q, F^π", size=15, anchor="middle", fill="#1f77b4")
    svg.text(548, 431, "(geometría)", size=13, anchor="middle", fill="#1f77b4")

    # Optimizer steps
    svg.rect(620, 95, 720, 92, fill="#fff", stroke="#d62728", sw=1.6, rx=10)
    svg.text(980, 127, "1. Estimar señal y ruido:  ĝ_k,  σ̂_k  (mitades independientes)  →  SNR_k = ||ĝ_k|| / σ̂_k",
             size=15, anchor="middle")
    svg.text(980, 158, "2. Construir métrica:  M_k = F^Q(θ_k) + κ F^π(θ_k)", size=15, anchor="middle")
    svg.rect(620, 205, 720, 98, fill="#fff", stroke="#d62728", sw=1.6, rx=10)
    svg.text(980, 236, "3. Amortiguación adaptativa:  λ_k = s_k [ λ_min + (λ_max − λ_min) / (1 + (SNR_k / s₀)²) ]",
             size=15, anchor="middle")
    svg.text(980, 264, "4. Dirección natural:  d_k = (M_k + λ_k I)^(-1) ĝ_k", size=15, anchor="middle")
    svg.text(980, 289, "(ascenso máximo por unidad de longitud de Bures/Fisher)", size=13, anchor="middle", fill="#555")
    svg.rect(620, 321, 720, 98, fill="#fff", stroke="#d62728", sw=1.6, rx=10)
    svg.text(980, 352, "5. Región de confianza:  η_k = mín{ η_max,  √(2 ε_TR / d_kᵀ F^π d_k),  2√(δ_FS / d_kᵀ F^Q d_k) }",
             size=15, anchor="middle")
    svg.text(980, 382, "6. Actualización:  θ_(k+1) = θ_k + η_k d_k   (retroceso si KL > ε_TR)", size=15, anchor="middle")
    # route from step 3 box bottom to feedback line
    svg.line(980, 419, 980, 535, stroke="#d62728", width=2.2)
    svg.line(980, 535, 274, 535, stroke="#d62728", width=2.2)
    out = os.path.join(FIG, "fig_framework.svg")
    open(out, "w").write(svg.finish())
    return out


def convert(svg_path):
    base = os.path.splitext(svg_path)[0]
    for ext, extra in [("pdf", []), ("png", ["-w", "1800"])]:
        subprocess.run(["rsvg-convert", svg_path, "-o", f"{base}.{ext}"] + extra, check=True)




# ---------------------------------------------------------------------------
# Extended figures (v0.3)
# ---------------------------------------------------------------------------
def _categorical_panel(svg, x0, y0, w, h, series, labels, xlabel, ylabel, title, panel,
                       ylim=None, yfmt="{:.2f}"):
    """series: list of (name, color, means, stds). Categorical x positions 0..n-1."""
    allv = []
    for _, _, mu, sd in series:
        allv += list(np.array(mu) - np.array(sd)) + list(np.array(mu) + np.array(sd))
    if ylim is None:
        lo = max(0.0, np.floor((min(allv) - 0.02) * 20.0) / 20.0)
        hi = min(1.0, np.ceil((max(allv) + 0.02) * 20.0) / 20.0)
        ylim = (lo, hi)
    yticks = np.round(np.linspace(ylim[0], ylim[1], 6), 2)
    X, Y = axes(svg, x0, y0, w, h, (-0.5, len(labels) - 0.5), ylim, [], yticks,
                xlabel, ylabel, title=title, panel=panel, yfmt=yfmt)
    for i, lab in enumerate(labels):
        svg.line(X(i), y0 + h, X(i), y0 + h - 5, stroke="#222", width=1.0)
        svg.text(X(i), y0 + h + 22, lab, size=svg.fs - 2, anchor="middle", fill="#333")
    for name, color, mu, sd in series:
        xs = list(range(len(mu)))
        svg.polyline([(X(x), Y(v)) for x, v in zip(xs, mu)], stroke=color, sw=2.4)
        for x, m, s in zip(xs, mu, sd):
            svg.line(X(x), Y(m - s), X(x), Y(m + s), stroke=color, width=1.5)
            svg.line(X(x) - 6, Y(m - s), X(x) + 6, Y(m - s), stroke=color, width=1.5)
            svg.line(X(x) - 6, Y(m + s), X(x) + 6, Y(m + s), stroke=color, width=1.5)
            svg.rect(X(x) - 3.5, Y(m) - 3.5, 7, 7, fill=color, rx=1)


def fig_extended():
    ext = json.load(open(os.path.join(RES, "extended_results.json")))["results"]
    methods = ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]
    W, H = 1400, 1040
    svg = SVG(W, H, font_size=16)

    def series_for(sc, axis, vals, key):
        out = []
        for m in methods:
            mu, sd = [], []
            for v in vals:
                arr = np.array([r[key] for r in ext if r["scenario"] == sc and r[axis] == v and r["method"] == m])
                mu.append(arr.mean()); sd.append(arr.std(ddof=1))
            out.append((m, COLORS[m], mu, sd))
        return out

    # (a) noise sweep
    _categorical_panel(svg, 90, 85, 555, 330,
                       series_for("noise_sweep", "p_noise", [0.0, 0.02, 0.05, 0.08, 0.12], "final_J"),
                       ["0", "0.02", "0.05", "0.08", "0.12"],
                       "Probabilidad de ruido depolarizante p", "J final",
                       "Barrido de ruido (S=64, L=3)", "(a)")
    # (b) depth sweep
    _categorical_panel(svg, 795, 85, 555, 330,
                       series_for("depth_sweep", "layers", [2, 3, 5, 7], "final_J"),
                       ["2", "3", "5", "7"], "Capas del circuito L", "J final",
                       "Barrido de profundidad (p=0.05, S=64)", "(b)")
    # (c) low-shot sweep
    _categorical_panel(svg, 90, 575, 555, 330,
                       series_for("low_shot_sweep", "shots", [4, 8, 16, 64], "auc_25"),
                       ["4", "8", "16", "64"], "Disparos por contexto S", "AUC25 (primeras 25 iteraciones)",
                       "Barrido de disparos bajos (p=0.05, L=3)", "(c)")

    # (d) reward-shift curves
    x0, y0, w, h = 795, 575, 555, 330
    rs_all = [r for r in ext if r["scenario"] == "reward_shift"]
    maxJ = max(max(r["history"]["J"]) for r in rs_all)
    minJ = min(min(r["history"]["J"]) for r in rs_all)
    ylim = (max(0.0, np.floor((minJ - 0.02) * 20) / 20), min(1.0, np.ceil((maxJ + 0.02) * 20) / 20))
    yticks = np.round(np.linspace(ylim[0], ylim[1], 6), 2)
    X, Y = axes(svg, x0, y0, w, h, (0, 180), ylim, (0, 30, 60, 90, 120, 150, 180), yticks,
                "Iteración k", "Recompensa esperada J(θ_k)",
                title="Cambio de recompensa en k=80 (p=0.05, S=64)", panel="(d)", yfmt="{:.2f}")
    for m in methods:
        rs = [r for r in rs_all if r["method"] == m]
        J = np.array([r["history"]["J"] for r in rs])
        mean, std = J.mean(axis=0), J.std(axis=0, ddof=1)
        xs = np.arange(len(mean))
        lo = np.clip(mean - std, ylim[0], ylim[1]); hi = np.clip(mean + std, ylim[0], ylim[1])
        pts = [(X(x), Y(v)) for x, v in zip(xs, hi)] + [(X(x), Y(v)) for x, v in zip(xs[::-1], lo[::-1])]
        svg.poly(pts, fill=COLORS[m], opacity=0.10)
        svg.polyline([(X(x), Y(v)) for x, v in zip(xs, mean)], stroke=COLORS[m], sw=2.4)
    svg.line(X(80), Y(ylim[0]), X(80), Y(ylim[1]), stroke="#333", width=1.4, dash="5,4")
    svg.rect(X(80) + 4, Y(ylim[1]) + 4, 156, 20, fill="white", opacity=0.9)
    svg.text(X(80) + 8, Y(ylim[1]) + 19, "cambio de recompensa", size=12, fill="#333")

    items = [("PG-Adam", COLORS["PG-Adam"], None),
             ("QNG fijo λ=0.05", COLORS["QNG (lambda=0.05)"], None),
             ("QNG fijo λ=0.30", COLORS["QNG (lambda=0.30)"], None),
             ("QNA-TR (propuesto)", COLORS["QNA (proposed)"], None)]
    legend(svg, 250, 30, items, ncol=4, dx=250, size=15)
    out = os.path.join(FIG, "fig_extended.svg")
    open(out, "w").write(svg.finish())
    return out


def fig_lambda_grid():
    grid = json.load(open(os.path.join(RES, "lambda_grid_results.json")))["results"]
    lams = sorted({r["lam"] for r in grid})
    W, H = 1400, 630
    svg = SVG(W, H, font_size=16)
    panel_cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]

    def panel(x0, title, tag, curves):
        y0, w, h = 85, 555, 350
        ys = []
        for _, _, sc in curves:
            for lam in lams:
                rs = [r["auc_25"] for r in grid if r["scenario"] == sc and r["lam"] == lam]
                ys.append(np.mean(rs))
        lo = np.floor((min(ys) - 0.02) * 20) / 20
        hi = np.ceil((max(ys) + 0.02) * 20) / 20
        yticks = np.round(np.linspace(lo, hi, 6), 2)
        X, Y = axes(svg, x0, y0, w, h, (-3.15, -0.2), (lo, hi), [], yticks,
                    "Amortiguación fija λ (escala logarítmica)", "AUC25",
                    title=title, panel=tag, yfmt="{:.2f}")
        for tick in np.arange(-3.0, -0.49, 0.5):
            svg.line(X(tick), y0 + h, X(tick), y0 + h - 5, stroke="#222", width=1.0)
            val = 10 ** tick
            lab = f"{val:.3f}".rstrip("0").rstrip(".") if val < 0.1 else f"{val:.2f}".rstrip("0").rstrip(".")
            svg.text(X(tick), y0 + h + 22, lab, size=13, anchor="middle", fill="#333")
        for (name, color, sc) in curves:
            pts = []
            for lam in lams:
                rs = [r["auc_25"] for r in grid if r["scenario"] == sc and r["lam"] == lam]
                pts.append((X(np.log10(lam)), Y(np.mean(rs))))
            svg.polyline(pts, stroke=color, sw=2.4)
            for px, py in pts:
                svg.rect(px - 3.2, py - 3.2, 6.4, 6.4, fill=color, rx=1)
        legend(svg, x0 + 5, 525, [(n, c, None) for n, c, _ in curves], ncol=2 if len(curves) > 3 else 1,
               dx=250, dy=24, size=13)

    panel(90, "Núcleo: AUC25 frente a λ fijo", "(a)",
          [("Ideal exacto", panel_cols[0], "ideal_exact"),
           ("Ruidoso exacto", panel_cols[1], "noisy_exact"),
           ("Ideal, 64 disparos", panel_cols[2], "ideal_shots64"),
           ("Ruidoso, 64 disparos", panel_cols[3], "noisy_shots64")])
    panel(795, "Escenarios extendidos: AUC25 frente a λ fijo", "(b)",
          [("Paridad", panel_cols[0], "parity_task"),
           ("S=4", panel_cols[1], "low_shot_s4"),
           ("p=0.12", panel_cols[2], "noise_p012"),
           ("L=7", panel_cols[3], "depth_l7"),
           ("Estrés L=5, p=0.08", panel_cols[4], "stress_l5_p008")])
    out = os.path.join(FIG, "fig_lambda_grid.svg")
    open(out, "w").write(svg.finish())
    return out


if __name__ == "__main__":
    paths = [fig_schematic(), fig_learning_curves(), fig_stress(), fig_diagnostics()]
    if os.path.exists(os.path.join(RES, "extended_results.json")):
        paths.append(fig_extended())
    if os.path.exists(os.path.join(RES, "lambda_grid_results.json")):
        paths.append(fig_lambda_grid())
    for p in paths:
        convert(p)
        print("wrote", p, "->", p.replace(".svg", ".pdf"), ", .png")


# ---------------------------------------------------------------------------
# Figure 6: dense fixed-lambda grid (v0.4)
# ---------------------------------------------------------------------------
