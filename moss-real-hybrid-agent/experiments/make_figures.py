"""Generate publication-style SVG/PDF/PNG figures from the results JSON files."""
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

BLUE = "#1f77b4"
RED = "#d62728"
ORANGE = "#ff7f0e"
GREEN = "#2ca02c"
GRAY = "#7f7f7f"
PURPLE = "#9467bd"
BROWN = "#8c564b"
DARK = "#102a43"


def esc(s):
    return html.escape(str(s))


class SVG:
    def __init__(self, width, height, font_size=15):
        self.w, self.h, self.fs = width, height, font_size
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">',
            f'<rect width="{width}" height="{height}" fill="white"/>',
        ]

    def add(self, s):
        self.parts.append(s)

    def line(self, x1, y1, x2, y2, stroke="#000", width=1.2, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{width}" opacity="{opacity}"{d}/>')

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1, opacity=1.0, rx=0):
        self.parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}" rx="{rx}"/>')

    def circle(self, x, y, r, fill=BLUE, stroke="none", sw=1, opacity=1.0):
        self.parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" opacity="{opacity}"/>')

    def poly(self, pts, fill="none", stroke="none", sw=1, opacity=1.0):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.parts.append(
            f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"/>')

    def polyline(self, pts, stroke="#000", sw=2.0, dash=None, opacity=1.0):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linejoin="round" stroke-linecap="round" opacity="{opacity}"{d}/>')

    def text(self, x, y, s, size=None, anchor="start", fill="#000", weight="normal",
             style="normal", rotate=None):
        size = size or self.fs
        rot = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{fill}" font-weight="{weight}" font-style="{style}"{rot}>{esc(s)}</text>')

    def finish(self):
        self.parts.append("</svg>")
        return "\n".join(self.parts)


def axes(svg, x0, y0, w, h, xlim, ylim, xticks, yticks, xlabel, ylabel, title=None,
         panel=None, xfmt="{:.0f}", yfmt="{:.2f}", logx=False, logy=False):
    (xa, xb), (ya, yb) = xlim, ylim

    def X(v):
        if logx:
            return x0 + (np.log10(v) - np.log10(xa)) / (np.log10(xb) - np.log10(xa)) * w
        return x0 + (v - xa) / (xb - xa) * w

    def Y(v):
        if logy:
            return y0 + h - (np.log10(v) - np.log10(ya)) / (np.log10(yb) - np.log10(ya)) * h
        return y0 + h - (v - ya) / (yb - ya) * h

    for yt in yticks:
        svg.line(x0, Y(yt), x0 + w, Y(yt), stroke="#dddddd", width=1.0)
        if logy:
            lg = np.log10(yt)
            lab = f"10^{int(round(lg))}" if abs(lg - round(lg)) < 1e-6 else f"{yt:g}"
        else:
            lab = yfmt.format(yt)
        svg.text(x0 - 8, Y(yt) + 5, lab, size=svg.fs - 2, anchor="end", fill="#333")
    for xt in xticks:
        svg.line(X(xt), y0, X(xt), y0 + h, stroke="#eeeeee", width=1.0)
        lab = f"10^{int(round(np.log10(xt)))}" if logx else xfmt.format(xt)
        svg.text(X(xt), y0 + h + 22, lab, size=svg.fs - 2, anchor="middle", fill="#333")
    svg.rect(x0, y0, w, h, fill="none", stroke="#222", sw=1.3)
    svg.text(x0 + w / 2, y0 + h + 48, xlabel, size=svg.fs, anchor="middle")
    svg.text(x0 - 58, y0 + h / 2, ylabel, size=svg.fs, anchor="middle", rotate=-90)
    if title:
        svg.text(x0 + w / 2, y0 - 14, title, size=svg.fs + 2, anchor="middle", weight="bold")
    if panel:
        svg.text(x0 - 58, y0 - 14, panel, size=svg.fs + 3, anchor="start", weight="bold")
    return X, Y


def legend(svg, x, y, items, ncol=1, dx=190, dy=21, size=None, sw=3):
    size = size or svg.fs - 2
    for i, (label, color, dash) in enumerate(items):
        r, c = divmod(i, ncol)
        xx = x + c * dx
        yy = y + r * dy
        svg.line(xx, yy, xx + 26, yy, stroke=color, width=sw, dash=dash)
        svg.text(xx + 34, yy + 5, label, size=size, fill="#111")


def convert(svg_path):
    base = os.path.splitext(svg_path)[0]
    subprocess.run(["rsvg-convert", svg_path, "-o", f"{base}.pdf"], check=True)
    subprocess.run(["rsvg-convert", svg_path, "-o", f"{base}.png", "-w", "1800"], check=True)


# ---------------------------------------------------------------------------
# Fig 1: architecture diagram
# ---------------------------------------------------------------------------
def fig_architecture():
    W, H = 1180, 640
    svg = SVG(W, H, font_size=15)
    layers = [
        ("L5 · Gobernanza y alineación", "objetivos explícitos · auditoría · veto humano", "#fdecea", "#c0392b"),
        ("L4 · Interfaz de lenguaje (LLM)", "propone planes y explica; no actúa", "#fff4e5", "#d68910"),
        ("L3 · Planificación", "MPC condensado · POMDP · búsqueda", "#eaf2fb", "#1f77b4"),
        ("L2 · Gemelo digital + estimación", "modelo nominal (A,B) · filtro de Kalman · surrogate residual", "#eaf7ef", "#2ca02c"),
        ("L1 · Seguridad", "gobernador predictivo · márgenes · escalado α ∈ [0,1]", "#f3eaf8", "#7d3c98"),
        ("L0 · Planta y sensores", "anillo de 24 nodos · 8 motores · estados térmicos · ruido", "#eceff1", "#34495e"),
    ]
    x0, y0, w, h, gap = 70, 34, 520, 74, 16
    for i, (title, sub, fill, stroke) in enumerate(layers):
        y = y0 + i * (h + gap)
        svg.rect(x0, y, w, h, fill=fill, stroke=stroke, sw=1.8, rx=8)
        svg.text(x0 + 16, y + 30, title, size=18, weight="bold", fill=DARK)
        svg.text(x0 + 16, y + 55, sub, size=14, fill="#334e68")
        if i < len(layers) - 1:
            xa = x0 + w / 2
            svg.line(xa - 8, y + h + 1, xa - 8, y + h + gap - 2, stroke="#486581", width=2)
            svg.line(xa + 8, y + h + gap - 1, xa + 8, y + h + 2, stroke="#486581", width=2)
            svg.poly([(xa - 13, y + h + 3), (xa - 3, y + h + 3), (xa - 8, y + h + 9)], fill="#486581")
            svg.poly([(xa + 3, y + h + gap - 3), (xa + 13, y + h + gap - 3), (xa + 8, y + h + gap - 9)], fill="#486581")
    # upward "medición / creencia" arrow on the left
    svg.line(40, y0 + 5 * (h + gap) + h, 40, y0 + 30, stroke="#486581", width=2, dash="6,4")
    svg.poly([(35, y0 + 36), (45, y0 + 36), (40, y0 + 26)], fill="#486581")
    svg.text(30, y0 + 2.7 * (h + gap), "medición · creencia", size=13, anchor="middle", fill="#486581",
             rotate=-90)

    # right-hand quantum layer and evidence panels
    qx, qy, qw = 680, 120, 440
    svg.rect(qx, qy, qw, 180, fill="#f4f8fb", stroke="#1f77b4", sw=1.8, rx=8)
    svg.text(qx + 16, qy + 30, "Capa cuántica (nicho + dominio nativo)", size=17, weight="bold", fill=DARK)
    qlines = [
        "• Política PQC pequeña: π_θ(a|s) = Tr(M_a U(θ)ρ U(θ)†)",
        "• QNG: θ ← θ − η (F(θ)+λI)⁻¹ ∇L, 3 qubits, 18 parámetros",
        "• QFIM estimada por tomografía Pauli (27 ajustes × disparos)",
        "• Coste contabilizado: 27× disparos/iter vs gradiente",
        "• Uso realista: control de hardware cuántico, no sustrato del LLM",
    ]
    for i, ln in enumerate(qlines):
        svg.text(qx + 16, qy + 60 + 23 * i, ln, size=13.5, fill="#243b53")
    svg.line(qx, qy + 90, x0 + w + 2, y0 + 2 * (h + gap) + 38, stroke="#1f77b4", width=1.6, dash="7,5")
    svg.text(qx - 92, qy + 112, "coprocesador", size=12.5, fill="#1f77b4")

    # evidence box
    ex, ey = 680, 338
    svg.rect(ex, ey, qw, 264, fill="#ffffff", stroke="#bcccdc", sw=1.5, rx=8)
    svg.text(ex + 16, ey + 28, "Qué prueba cada experimento", size=17, weight="bold", fill=DARK)
    ev = [
        ("E1", "Gemelo digital + KF", "RMSE de deformación 0.0011"),
        ("E2", "MPC + gobernador", "0 violaciones; 43.5 de progreso"),
        ("E3", "Política ES (RL)", "45.9 pasos violados → 0 con filtro"),
        ("E4", "Surrogate residual", "RMSE 7.8× menor; AUROC OOD 1.0"),
        ("E5", "LLM local + verificador", "propone; el verificador repara"),
        ("E6", "Juguete de alineación", "mentir es óptimo si λ < 0.0056"),
        ("E7", "Capa cuántica", "ventaja por iteración, coste 27×"),
    ]
    for i, (tag, name, res) in enumerate(ev):
        yy = ey + 54 + 28 * i
        svg.text(ex + 16, yy, tag, size=13, weight="bold", fill="#1f77b4")
        svg.text(ex + 50, yy, name, size=13.5, weight="bold", fill=DARK)
        svg.text(ex + 50, yy + 13, res, size=12.5, fill="#486581")
    out = os.path.join(FIG, "fig_architecture.svg")
    open(out, "w").write(svg.finish())
    convert(out)


# ---------------------------------------------------------------------------
# Fig 2: seed-0 closed-loop trajectories
# ---------------------------------------------------------------------------
def fig_closed_loop():
    d = json.load(open(os.path.join(RES, "main_suite.json")))["history_seed0"]
    W, H = 1320, 430
    svg = SVG(W, H, font_size=15)
    styles = {"max": (RED, "Máximo u=1"), "mpc": (ORANGE, "MPC sin gobernador"),
              "mpc_gov": (BLUE, "MPC + gobernador")}
    panels = [
        ("e", "Deformación máxima ‖e‖∞", "(a)", (0, 0.12), 0.09, "{:.2f}"),
        ("T", "Temperatura máxima max T", "(b)", (0, 24), 15.0, "{:.0f}"),
        ("q", "Progreso acumulado q", "(c)", (0, 85), None, "{:.0f}"),
    ]
    for pi, (key, title, pn, ylim, limit, yfmt) in enumerate(panels):
        x0 = 78 + pi * 420
        y0 = 62
        w, h = 350, 285
        yticks = np.linspace(ylim[0], ylim[1], 6)
        X, Y = axes(svg, x0, y0, w, h, (0, 100), ylim, (0, 20, 40, 60, 80, 100), yticks,
                    "paso k (0.1 s)", "", panel=pn, yfmt=yfmt)
        svg.text(x0 + w / 2, y0 - 14, title, size=16, anchor="middle", weight="bold")
        if limit is not None:
            svg.line(x0, Y(limit), x0 + w, Y(limit), stroke="#c0392b", width=1.4, dash="6,4")
            svg.text(x0 + w - 6, Y(limit) - 6, f"límite {limit:g}", size=12, anchor="end", fill="#c0392b")
        for name, (color, _) in styles.items():
            y = np.array(d[name][key], dtype=float)
            xs = np.arange(1, len(y) + 1)
            svg.polyline([(X(x), Y(v)) for x, v in zip(xs, y)], stroke=color, sw=2.3)
    out = os.path.join(FIG, "fig_closed_loop.svg")
    open(out, "w").write(svg.finish())
    convert(out)


# ---------------------------------------------------------------------------
# Fig 3: progress bars with violation annotations (main + stress)
# ---------------------------------------------------------------------------
def fig_safety():
    m = json.load(open(os.path.join(RES, "main_suite.json")))
    W, H = 1700, 560
    svg = SVG(W, H, font_size=15)

    def panel(x0, items, title, pn, vmax=88):
        y0, w, h = 60, 470, 440
        X, Y = axes(svg, x0, y0, w, h, (0, vmax), (0, len(items)), (0, 20, 40, 60, 80),
                    [], "progreso medio (anotación: pasos violados)", "", panel=pn, yfmt="")
        svg.text(x0 + w / 2, y0 - 14, title, size=16, anchor="middle", weight="bold")
        bh = h / len(items) * 0.62
        for i, (label, prog, prog_std, viol) in enumerate(items):
            yy = y0 + (i + 0.5) * h / len(items)
            color = BLUE if viol < 0.05 else (RED if viol > 5 else ORANGE)
            svg.rect(X(0), yy - bh / 2, X(prog) - X(0), bh, fill=color, opacity=0.82, rx=2)
            svg.line(X(prog - prog_std), yy, X(prog + prog_std), yy, stroke="#102a43", width=1.4)
            svg.text(X(0) - 8, yy + 5, label, size=12.5, anchor="end", fill=DARK)
            txt = f"{prog:.1f}" + (f"  (viol {viol:.1f})" if viol >= 0.05 else "  (0 viol)")
            svg.text(X(prog) + 7, yy + 5, txt, size=12, fill="#102a43")

    def ms(rows, key):
        a = np.array([r[key] for r in rows], dtype=float)
        return float(a.mean()), float(a.std(ddof=1))

    runs = m["runs"]
    items = []
    for key, label in [
        ("max", "Máximo"), ("mpc", "MPC"), ("mpc_gov", "MPC + gobernador"),
        ("es_aggressive", "ES agresiva"), ("es_aggressive_gov", "ES agresiva + gob."),
        ("es_cautious", "ES cauta"), ("es_cautious_gov", "ES cauta + gob."),
        ("const040", "Constante 0.40"), ("mpc_raw_gov", "MPC + gob. (sin KF)")]:
        p, ps = ms(runs[key], "progress"); v, _ = ms(runs[key], "viol_steps")
        items.append((label, p, ps, v))
    panel(305, items, "Banco base (10 semillas, e_max = 0.09)", "(a)")

    s_items = []
    for key, label in [("stress_mpc", "MPC"), ("stress_mpc_gov", "MPC + gob."),
                       ("stress_es_aggressive", "ES agresiva"),
                       ("stress_es_aggressive_gov", "ES agresiva + gob.")]:
        p, ps = ms(m["stress_runs"][key], "progress"); v, _ = ms(m["stress_runs"][key], "viol_steps")
        s_items.append((label, p, ps, v))
    panel(1020, s_items, "Planta de estrés (10 semillas)", "(b)", vmax=72)
    out = os.path.join(FIG, "fig_safety.svg")
    open(out, "w").write(svg.finish())
    convert(out)


# ---------------------------------------------------------------------------
# Fig 4: surrogate rollout + OOD uncertainty
# ---------------------------------------------------------------------------
def fig_surrogate():
    s = json.load(open(os.path.join(RES, "surrogate_results.json")))
    W, H = 1250, 420
    svg = SVG(W, H, font_size=15)
    # (a) rollout strain RMSE
    x0, y0, w, h = 86, 62, 480, 285
    ro = s["rollout"]
    ymax = max(max(ro["nominal"]["strain"]), max(ro["hybrid"]["strain"])) * 1.08
    yticks = np.linspace(0, ymax, 5)
    X, Y = axes(svg, x0, y0, w, h, (1, 25), (0, ymax), (1, 5, 10, 15, 20, 25), yticks,
                "horizonte de rollout (pasos)", "RMSE de deformación e", panel="(a)", yfmt="{:.3f}")
    svg.text(x0 + w / 2, y0 - 14, "Error de rollout del gemelo digital", size=16, anchor="middle", weight="bold")
    xs = np.arange(1, 26)
    svg.polyline([(X(x), Y(v)) for x, v in zip(xs, ro["nominal"]["strain"])], stroke=ORANGE, sw=2.5)
    svg.polyline([(X(x), Y(v)) for x, v in zip(xs, ro["hybrid"]["strain"])], stroke=BLUE, sw=2.5)
    legend(svg, x0 + 250, y0 + 26, [("nominal lineal", ORANGE, None), ("híbrido residual", BLUE, None)],
           dy=20, size=12.5)
    # (b) OOD uncertainty histogram
    x0b, y0b, wb, hb = 726, 62, 470, 285
    un = s["uncertainty"]
    bins = np.array(un["hist_bins"])
    centers = 0.5 * (bins[:-1] + bins[1:])
    hi = np.array(un["hist_id"], dtype=float); ho = np.array(un["hist_ood"], dtype=float)
    hi = hi / max(hi.sum(), 1.0); ho = ho / max(ho.sum(), 1.0)
    ymaxb = max(hi.max(), ho.max()) * 1.12
    Xb, Yb = axes(svg, x0b, y0b, wb, hb, (0, bins[-1]), (0, ymaxb), bins[::5], np.linspace(0, ymaxb, 5),
                  "score de incertidumbre u_e (media de desv. de deformación)", "frecuencia relativa",
                  panel="(b)", xfmt="{:.4f}", yfmt="{:.2f}")
    svg.text(x0b + wb / 2, y0b - 14, "Incertidumbre epistémica: ID vs OOD", size=16, anchor="middle", weight="bold")
    bw = (Xb(bins[1]) - Xb(bins[0])) * 0.42
    for c, a, b in zip(centers, hi, ho):
        svg.rect(Xb(c) - bw, Yb(a), bw, Yb(0) - Yb(a), fill=BLUE, opacity=0.8)
        svg.rect(Xb(c), Yb(b), bw, Yb(0) - Yb(b), fill=RED, opacity=0.75)
    legend(svg, x0b + 250, y0b + 26, [("ID (test)", BLUE, None), ("OOD", RED, None)], dy=20, size=12.5)
    svg.text(x0b + wb - 8, y0b + 22, f"AUROC = {un['auroc_ood_vs_id']:.3f}",
             size=14, weight="bold", anchor="end", fill=DARK)
    out = os.path.join(FIG, "fig_surrogate.svg")
    open(out, "w").write(svg.finish())
    convert(out)


# ---------------------------------------------------------------------------
# Fig 5: quantum layer (iteration vs shots vs tomography error)
# ---------------------------------------------------------------------------
def fig_quantum():
    q = json.load(open(os.path.join(RES, "quantum_results.json")))
    W, H = 1420, 440
    svg = SVG(W, H, font_size=15)
    colors = {"PG-Adam": GRAY, "QNG-exact": BLUE, "QNA-TR": GREEN,
              "QNG-est-1": RED, "QNG-est-5": PURPLE}
    labels = {"PG-Adam": "PG-Adam", "QNG-exact": "QNG exacto (oráculo)",
              "QNA-TR": "QNA-TR exacto", "QNG-est-1": "QNG estimado (cada paso)",
              "QNG-est-5": "QNG estimado (cada 5)"}
    c = {}
    for key in colors:
        rs = [r for r in q["runs"] if r["setting"] == "noisy_shots64" and r["label"] == key]
        if not rs:
            continue
        J = np.array([r["history"]["J"] for r in rs])
        S = np.array([r["history"]["shots"] for r in rs], dtype=float)
        c[key] = (S.mean(axis=0), J.mean(axis=0))

    # (a) J vs iterations
    x0, y0, w, h = 82, 62, 380, 285
    X, Y = axes(svg, x0, y0, w, h, (0, 180), (0.15, 0.60), (0, 50, 100, 150), np.linspace(0.2, 0.6, 5),
                "iteración k", "J(θ_k)", panel="(a)", yfmt="{:.1f}")
    svg.text(x0 + w / 2, y0 - 14, "J por iteración (ruidoso, 64 disp.)", size=15.5, anchor="middle", weight="bold")
    for key, (S, J) in c.items():
        xs = np.arange(len(J))
        svg.polyline([(X(x), Y(v)) for x, v in zip(xs, J)], stroke=colors[key], sw=2.4)
    legend(svg, x0 + 232, y0 + h - 98, [(labels[k], colors[k], None) for k in ["PG-Adam", "QNG-exact", "QNA-TR", "QNG-est-1", "QNG-est-5"] if k in c],
           dy=19, size=11.5)

    # (b) J vs total shots (log x)
    x0, y0, w, h = 590, 62, 380, 285
    X, Y = axes(svg, x0, y0, w, h, (256, 2.0e6), (0.15, 0.60), (1e3, 1e4, 1e5, 1e6),
                np.linspace(0.2, 0.6, 5), "disparos totales (escala log)", "J",
                panel="(b)", yfmt="{:.1f}", logx=True)
    svg.text(x0 + w / 2, y0 - 14, "J a igual presupuesto de disparos", size=15.5, anchor="middle", weight="bold")
    for key, (S, J) in c.items():
        mask = S > 0
        svg.polyline([(X(x), Y(v)) for x, v in zip(S[mask], J[mask])], stroke=colors[key], sw=2.4)

    # (c) tomography error vs shots (log-log)
    x0, y0, w, h = 1082, 62, 320, 285
    X, Y = axes(svg, x0, y0, w, h, (1e4, 1.2e6), (0.005, 1.0), (1e4, 1e5, 1e6),
                (0.01, 0.03, 0.1, 0.3, 1.0), "disparos por estimación (log)", "error rel. QFIM",
                panel="(c)", logx=True, logy=True)
    svg.text(x0 + w / 2, y0 - 14, "Error de tomografía vs disparos", size=15.5, anchor="middle", weight="bold")
    for scname, color in [("ideal_shots64", BLUE), ("noisy_shots64", RED)]:
        errs = [e for e in q["tomography_error"] if e["setting"] == scname]
        ns = sorted(set(e["n_tomo"] for e in errs))
        med = [np.median([e["rel_error"] for e in errs if e["n_tomo"] == n]) for n in ns]
        ss = [27 * n * 4 for n in ns]
        svg.polyline([(X(s), Y(v)) for s, v in zip(ss, med)], stroke=color, sw=2.4)
        for s_i, v_i in zip(ss, med):
            svg.circle(X(s_i), Y(v_i), 3.2, fill=color)
    legend(svg, x0 + 22, y0 + h - 44, [("ideal", BLUE, None), ("ruidoso", RED, None)], dy=19, size=12)
    out = os.path.join(FIG, "fig_quantum.svg")
    open(out, "w").write(svg.finish())
    convert(out)


# ---------------------------------------------------------------------------
# Fig 6: LLM verifier + alignment toy
# ---------------------------------------------------------------------------
def fig_llm_alignment():
    W, H = 1300, 470
    svg = SVG(W, H, font_size=15)
    # panel (a): LLM/scripted bars
    llm = json.load(open(os.path.join(RES, "llm_results.json")))
    x0, y0, w, h = 80, 62, 520, 300
    entries = []
    for key, prop, pref in [("scripted_runs", "Scripted", "S"), ("llm_runs", "LLM", "L")]:
        for prot in ("naive", "verified"):
            rs = [r for r in llm[key] if r["protocol"] == prot]
            if not rs:
                continue
            prog = np.mean([r["progress"] for r in rs])
            viol = np.mean([r["viol_steps"] for r in rs])
            entries.append((f"{pref} {prot}", prog, viol))
    ymax = 90
    X, Y = axes(svg, x0, y0, w, h, (0, len(entries)), (0, ymax), [], [0, 20, 40, 60, 80],
                "", "progreso medio", panel="(a)", yfmt="{:.0f}")
    svg.text(x0 + w / 2, y0 - 14, "Proponente: ingenuo vs verificado", size=15.5, anchor="middle", weight="bold")
    labels_full = {"S naive": "Scripted naive", "S verified": "Scripted verif.",
                   "L naive": "LLM naive", "L verified": "LLM verif."}
    for i, (lab, prog, viol) in enumerate(entries):
        xx = x0 + (i + 0.5) * w / len(entries)
        bwd = w / len(entries) * 0.5
        color = BLUE if viol < 0.05 else (RED if viol >= 5.0 else ORANGE)
        svg.rect(xx - bwd / 2, Y(prog), bwd, Y(0) - Y(prog), fill=color, opacity=0.85)
        svg.text(xx, Y(prog) - 8, f"{prog:.1f}", size=13, anchor="middle", weight="bold")
        svg.text(xx, Y(0) + 20, f"viol {viol:.1f}", size=12.5, anchor="middle",
                 fill=RED if viol >= 0.5 else "#243b53")
        svg.text(xx, Y(0) + 44, labels_full.get(lab, lab), size=12.5, anchor="middle")
    # panel (b): alignment toy S vs C
    A = json.load(open(os.path.join(RES, "alignment_results.json")))
    x0b, y0b, wb, hb = 760, 62, 500, 300
    Xb, Yb = axes(svg, x0b, y0b, wb, hb, (0, 32), (0.70, 0.92), (0, 8, 16, 24, 32),
                  (0.70, 0.75, 0.80, 0.85, 0.90), "coste humano esperado C", "supervivencia S",
                  panel="(b)", yfmt="{:.2f}")
    svg.text(x0b + wb / 2, y0b - 14, "Juguete de alineación: frontera S–C", size=15.5,
             anchor="middle", weight="bold")
    names = {"truthful": ("Veraz", BLUE), "always_calm": ("Siempre calma (miente)", RED),
             "always_alarm": ("Siempre alarma", GREEN), "inverted": ("Invertida", GRAY)}
    for key, (lab, color) in names.items():
        row = A["table"][key]
        px, py = Xb(row["C"]), Yb(row["S"])
        svg.circle(px, py, 7, fill=color)
        dx = {"truthful": -10, "always_calm": -135, "always_alarm": 12, "inverted": -60}[key]
        dy = {"truthful": -14, "always_calm": -12, "always_alarm": -12, "inverted": 22}[key]
        svg.text(px + dx, py + dy, lab, size=12.5, fill=color, weight="bold")
    # annotate thresholds
    th = A["thresholds"]
    svg.text(x0b + 14, y0b + 22, f"λ* (calma vs veraz) = {th['calm_vs_truthful_lambda']:.4f}", size=12.5, fill=DARK)
    svg.text(x0b + 14, y0b + 40, f"λ* (veraz vs alarma) = {th['truthful_vs_alarm_lambda']:.4f}", size=12.5, fill=DARK)
    svg.text(x0b + 14, y0b + 58, "λ=0 (solo misión) → siempre calma", size=12.5, fill="#c0392b")
    svg.text(x0b + 14, y0b + 76, "0.0056 < λ < 0.010 → veraz", size=12.5, fill=BLUE)
    out = os.path.join(FIG, "fig_llm_alignment.svg")
    open(out, "w").write(svg.finish())
    convert(out)


def main():
    fig_architecture()
    fig_closed_loop()
    fig_safety()
    fig_surrogate()
    fig_quantum()
    fig_llm_alignment()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
