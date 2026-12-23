"""Fair reward-shift baseline comparison with the same RNG streams as run_extended_experiments."""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_policy as qp
from optimizers import train

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
QNA_BASE = dict(kappa=0.0, adaptive=True, use_tr=True, eps_tr=0.2, delta_fs=0.5, lam_min=0.005,
                eta_max=1.0, backtrack=True)
METHODS = {
    "PG-Adam": ("pg_adam", dict(lr=0.03)),
    "QNG lam=0.001": ("qng", dict(lr=1.0, lam_fixed=0.001, adaptive=False, use_tr=False, backtrack=False)),
    "QNG lam=0.005": ("qng", dict(lr=1.0, lam_fixed=0.005, adaptive=False, use_tr=False, backtrack=False)),
    "QNG lam=0.02": ("qng", dict(lr=1.0, lam_fixed=0.02, adaptive=False, use_tr=False, backtrack=False)),
    "QNG lam=0.05": ("qng", dict(lr=1.0, lam_fixed=0.05, adaptive=False, use_tr=False, backtrack=False)),
    "CFIM lam=0.20": ("cfim", dict(lr=1.0, lam_fixed=0.2, adaptive=False, use_tr=False, backtrack=False)),
    "QNA-TR legacy": ("qnpg_adapt", dict(QNA_BASE, snr_mode="ratio", lam_max=0.5, snr0=1.0)),
    "QNA-v2 debiased": ("qnpg_adapt", dict(QNA_BASE, snr_mode="debiased", lam_max=0.05, snr0=0.5)),
}
ORDER = list(METHODS.keys())
SHIFT = 80
STEPS = 180


def run_one(task):
    m, seed = task["method"], task["seed"]
    pol = qp.PQCPolicy(3, 3, 0.05)
    ctx, R = qp.make_contexts(), qp.make_rewards()
    theta0 = np.random.default_rng(3000 + seed).normal(0.0, 0.3, pol.n_params)
    code = sum(ord(ch) for ch in "reward_shift")
    rng = np.random.default_rng(7000 + 41 * seed + 13 * code + 17 * 3 + 19 * 64 + 5)
    mkey, cfg = METHODS[m]
    t0 = time.time()
    _, h = train(pol, theta0, mkey, ctx, R, steps=STEPS, shots=64, rng=rng, config=cfg,
                 reward_events={SHIFT: qp.make_shifted_rewards()})
    J = np.array(h["J"]); lam = np.array(h["lam"]); snr = np.array(h["snr"])
    pre = float(np.mean(J[SHIFT - 10:SHIFT]))
    threshold = 0.9 * pre
    rec = next((k - SHIFT for k in range(SHIFT, len(J)) if J[k] >= threshold), -1)
    return dict(method=m, seed=seed, pre_shift_level=pre, post_initial_J=float(J[SHIFT]),
                final_J=float(J[-1]), recovery_steps=int(rec),
                post_auc_50=float(np.mean(J[SHIFT:SHIFT + 50])),
                lam_pre=float(np.median(lam[SHIFT - 15:SHIFT])),
                lam_post=float(np.median(lam[SHIFT:SHIFT + 6])),
                lam_end=float(np.median(lam[-20:])),
                snr_pre=float(np.median(snr[SHIFT - 15:SHIFT])),
                snr_post=float(np.median(snr[SHIFT:SHIFT + 6])),
                J_history=[float(x) for x in J], elapsed_s=time.time() - t0)


def main():
    tasks = [dict(method=m, seed=s) for m in ORDER for s in range(5)]
    res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for f in as_completed([ex.submit(run_one, t) for t in tasks]):
            res.append(f.result())
    res.sort(key=lambda r: (ORDER.index(r["method"]), r["seed"]))
    json.dump(res, open(os.path.join(RES, "shift_fair_results.json"), "w"), indent=1)
    lines = ["Reward-shift fair comparison (5 seeds, change at k=80)"]
    lines.append(f"{'method':20s} {'pre':>7s} {'post0':>7s} {'final':>7s} {'postAUC50':>9s} {'rec':>6s} {'lam pre/post/end':>22s} {'snr pre/post':>14s}")
    for m in ORDER:
        rs = [r for r in res if r["method"] == m]
        rec = [r["recovery_steps"] for r in rs if r["recovery_steps"] >= 0]
        lines.append(f"{m:20s} {np.mean([r['pre_shift_level'] for r in rs]):7.4f} {np.mean([r['post_initial_J'] for r in rs]):7.4f} "
                     f"{np.mean([r['final_J'] for r in rs]):7.4f} {np.mean([r['post_auc_50'] for r in rs]):9.4f} "
                     f"{np.mean(rec):6.1f} {np.mean([r['lam_pre'] for r in rs]):.3f}/{np.mean([r['lam_post'] for r in rs]):.3f}/{np.mean([r['lam_end'] for r in rs]):.3f}   "
                     f"{np.mean([r['snr_pre'] for r in rs]):.2f}/{np.mean([r['snr_post'] for r in rs]):.2f}")
    txt = "\n".join(lines); print(txt); open(os.path.join(RES, "shift_fair_summary.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
