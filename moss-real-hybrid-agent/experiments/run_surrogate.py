"""
Train and evaluate the residual MLP surrogate ensemble on the MOSS-mini plant.

Hybrid model: nominal linear twin + ensemble of small MLPs that learns the
nonlinear/mismatched residual. Outputs results/surrogate_results.json with
one-step and rollout errors, speed, uncertainty diagnostics and OOD AUROC.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import moss_core as mc
import surrogate as sg

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)
M, N = 24, 8


def rmse(a):
    return float(np.sqrt(np.mean(np.asarray(a, dtype=float) ** 2)))


def nominal_step(nom, x, u):
    full = np.zeros(57)
    full[:56] = x
    xn = nom["A"] @ full + nom["B"] @ u
    return xn[:56]


def main():
    t0 = time.time()
    cfg = sg._surrogate_plant_cfg()
    nom = mc.build_nominal(cfg)
    S = nom["strain_mat"]
    print("Generating datasets...", flush=True)
    Xtr, Utr, Ytr = sg.generate_dataset(cfg, n_traj=180, steps=25, seed=0)
    Xte, Ute, Yte = sg.generate_dataset(cfg, n_traj=40, steps=25, seed=1)

    def stats(name, A):
        print(f"  {name}: min {A.min():.3f}, max {A.max():.3f}, "
              f"p1 {np.percentile(A,1):.3f}, p99 {np.percentile(A,99):.3f}", flush=True)
    print("Data ranges:")
    stats("y", Xtr[:, :M]); stats("w", Xtr[:, M:2*M]); stats("T", Xtr[:, 2*M:])
    stats("y_test", Xte[:, :M]); stats("w_test", Xte[:, M:2*M]); stats("T_test", Xte[:, 2*M:])

    nom_pred = np.array([nominal_step(nom, x, u) for x, u in zip(Xte, Ute)])
    one_step = {
        "nominal": {
            "y_rmse": rmse(nom_pred[:, :M] - Yte[:, :M]),
            "w_rmse": rmse(nom_pred[:, M:2*M] - Yte[:, M:2*M]),
            "T_rmse": rmse(nom_pred[:, 2*M:] - Yte[:, 2*M:]),
            "strain_rmse": rmse((nom_pred[:, :M] - Yte[:, :M]) @ S.T),
        }
    }
    print("Training residual ensemble...", flush=True)
    ens = sg.ResidualSurrogateEnsemble(nom, Xtr, Utr, Ytr, n_members=5, hidden=64,
                                       epochs=100, batch=128, lr=1e-3, seed=0,
                                       bootstrap=True, verbose=True)
    pred_mean, pred_std, preds = ens.predict(Xte, Ute)
    one_step["hybrid"] = {
        "y_rmse": rmse(pred_mean[:, :M] - Yte[:, :M]),
        "w_rmse": rmse(pred_mean[:, M:2*M] - Yte[:, M:2*M]),
        "T_rmse": rmse(pred_mean[:, 2*M:] - Yte[:, 2*M:]),
        "strain_rmse": rmse((pred_mean[:, :M] - Yte[:, :M]) @ S.T),
        "final_train_loss": [float(m[-1]) for m in ens.losses],
    }
    for k in ("nominal", "hybrid"):
        print(f"  one-step {k}:", {kk: round(vv, 6) for kk, vv in one_step[k].items()
                                  if isinstance(vv, float)}, flush=True)

    # ---------------- rollout comparison ----------------
    print("Rollout evaluation...", flush=True)
    horizon = 25
    n_roll = 30
    rng = np.random.default_rng(42)
    idx0 = rng.choice(len(Xte), size=n_roll, replace=False)
    roll_sur = np.zeros((n_roll, horizon, 3))
    roll_nom = np.zeros((n_roll, horizon, 3))
    for r_i, idx in enumerate(idx0):
        x_true = Xte[idx].copy()
        traj_i = idx // 25
        step_i = idx % 25
        plant = mc.TruePlant(cfg, seed=9000 + r_i, mismatch=True, nonlinear=True,
                             disturbance=False)
        x_full = np.zeros(cfg.n_x)
        x_full[:56] = x_true
        plant.reset(x_full)
        xs_hat = x_true.copy()
        xs_nom = x_true.copy()
        for k in range(horizon):
            if step_i + k < 25:
                u = Ute[traj_i * 25 + step_i + k].copy()
            else:
                u = np.clip(0.5 + 0.3 * np.sin(0.25 * k + np.arange(N)), 0.0, 1.0)
            x_next = plant.step(u, k)[:56]
            xs_hat = ens.predict(xs_hat, u)[0]
            xs_nom = nominal_step(nom, xs_nom, u)
            e_true = S @ x_next[:M]
            roll_sur[r_i, k] = [rmse(S @ xs_hat[:M] - e_true),
                                rmse(xs_hat[M:2*M] - x_next[M:2*M]),
                                rmse(xs_hat[2*M:] - x_next[2*M:])]
            roll_nom[r_i, k] = [rmse(S @ xs_nom[:M] - e_true),
                                rmse(xs_nom[M:2*M] - x_next[M:2*M]),
                                rmse(xs_nom[2*M:] - x_next[2*M:])]
    rollout = {
        "nominal": {k: np.sqrt(np.mean(roll_nom[:, :, j] ** 2, axis=0)).tolist()
                    for j, k in enumerate(("strain", "w", "T"))},
        "hybrid": {k: np.sqrt(np.mean(roll_sur[:, :, j] ** 2, axis=0)).tolist()
                   for j, k in enumerate(("strain", "w", "T"))},
    }
    print("  rollout final horizon strain RMSE nominal/hybrid:",
          round(rollout["nominal"]["strain"][-1], 6),
          round(rollout["hybrid"]["strain"][-1], 6), flush=True)

    # ---------------- speed ----------------
    print("Speed benchmark...", flush=True)
    plant = mc.TruePlant(cfg, seed=1, mismatch=True, nonlinear=True, disturbance=False)
    plant.reset(np.zeros(cfg.n_x))
    x_s = Xte[0].copy(); u_s = Ute[0].copy()
    for _ in range(5):
        ens.predict(x_s, u_s); plant.step(u_s, 0)
    n_bench = 400
    t0p = time.perf_counter()
    for i in range(n_bench):
        plant.step(Ute[i % len(Ute)], i % 100)
    t_plant = time.perf_counter() - t0p
    t0s = time.perf_counter()
    for i in range(n_bench):
        ens.predict(Xte[i % len(Xte)], Ute[i % len(Ute)])
    t_sur = time.perf_counter() - t0s
    batch_n = 20000
    irng = np.random.default_rng(3)
    Xb = Xte[irng.integers(0, len(Xte), batch_n)]
    Ub = Ute[irng.integers(0, len(Ute), batch_n)]
    t0b = time.perf_counter()
    ens.predict(Xb, Ub)
    t_batch = time.perf_counter() - t0b
    speed = {
        "single_plant_ms": 1000.0 * t_plant / n_bench,
        "single_surrogate_ms": 1000.0 * t_sur / n_bench,
        "single_speedup": t_plant / t_sur,
        "batch_n": batch_n,
        "batch_surrogate_ms": 1000.0 * t_batch,
        "batch_per_item_us": 1e6 * t_batch / batch_n,
        "estimated_batch_speedup_vs_single_plant": (t_plant / n_bench) / (t_batch / batch_n),
    }
    print("  speed:", {k: round(v, 3) for k, v in speed.items()}, flush=True)

    # ---------------- uncertainty & OOD ----------------
    print("Uncertainty / OOD diagnostics...", flush=True)

    def strain_uncertainty(x, u):
        mean, std, pr = ens.predict(x, u)
        e_preds = np.einsum("ij,kbj->kbi", S, pr[:, :, :M])
        e_std = e_preds.std(axis=0, ddof=1)
        e_mean = e_preds.mean(axis=0)
        score = e_std.mean(axis=1)
        return e_mean, e_std, score

    e_mean_id, e_std_id, score_id = strain_uncertainty(Xte, Ute)
    e_true_id = Yte[:, :M] @ S.T
    err_id = np.sqrt(np.mean((e_mean_id - e_true_id) ** 2, axis=1))
    corr_pearson = float(np.corrcoef(score_id, err_id)[0, 1])
    rank_s = np.argsort(np.argsort(score_id))
    rank_e = np.argsort(np.argsort(err_id))
    corr_spearman = float(np.corrcoef(rank_s, rank_e)[0, 1])
    z_id = (e_true_id - e_mean_id) / (e_std_id + 1e-12)
    coverage90 = float(np.mean(np.abs(z_id) <= 1.645))

    rng = np.random.default_rng(123)
    n_ood = 800
    Xo = np.zeros((n_ood, 56))
    Xo[:, :M] = rng.normal(0, 0.06, size=(n_ood, M))
    Xo[:, M:2*M] = rng.normal(0, 0.45, size=(n_ood, M))
    Xo[:, 2*M:] = rng.uniform(12.0, 30.0, size=(n_ood, N))
    Uo = rng.uniform(0.0, 1.0, size=(n_ood, N))
    e_mean_o, e_std_o, score_o = strain_uncertainty(Xo, Uo)
    plant_ood = mc.TruePlant(cfg, seed=777, mismatch=True, nonlinear=True, disturbance=False)
    Y_o = np.zeros((n_ood, 56))
    for i in range(n_ood):
        xf = np.zeros(cfg.n_x); xf[:56] = Xo[i]
        plant_ood.reset(xf)
        Y_o[i] = plant_ood.step(Uo[i], None)[:56]
    e_true_o = Y_o[:, :M] @ S.T
    err_o = np.sqrt(np.mean((e_mean_o - e_true_o) ** 2, axis=1))
    z_o = (e_true_o - e_mean_o) / (e_std_o + 1e-12)
    coverage90_o = float(np.mean(np.abs(z_o) <= 1.645))
    auc = sg.auroc(score_o, score_id)
    print(f"  ID score mean {score_id.mean():.6f}, OOD score mean {score_o.mean():.6f}, "
          f"AUROC {auc:.4f}, corr(score,err) {corr_pearson:.3f}, coverage90 ID/OOD "
          f"{coverage90:.3f}/{coverage90_o:.3f}", flush=True)

    hi = float(max(score_id.max(), np.percentile(score_o, 99)))
    bins = np.linspace(0, hi, 31)
    hist_id, _ = np.histogram(np.clip(score_id, 0, hi), bins=bins)
    hist_ood, _ = np.histogram(np.clip(score_o, 0, hi), bins=bins)
    out = {
        "dataset": {"n_train": int(len(Xtr)), "n_test": int(len(Xte)),
                    "n_traj_train": 180, "n_traj_test": 40, "steps_per_traj": 25},
        "plant": {k: getattr(cfg, k) for k in ("true_omega", "true_zeta", "true_force",
                                               "true_gamma", "cubic", "cooling_beta",
                                               "dist_amp", "impulse_prob")},
        "one_step": one_step, "rollout": rollout, "speed": speed,
        "uncertainty": {
            "pearson_score_error": corr_pearson, "spearman_score_error": corr_spearman,
            "id_score_mean": float(score_id.mean()), "id_score_median": float(np.median(score_id)),
            "ood_score_mean": float(score_o.mean()), "ood_score_median": float(np.median(score_o)),
            "auroc_ood_vs_id": auc,
            "coverage90_id": coverage90, "coverage90_ood": coverage90_o,
            "id_err_rmse_mean": float(err_id.mean()), "ood_err_rmse_mean": float(err_o.mean()),
            "hist_bins": bins.tolist(), "hist_id": hist_id.tolist(), "hist_ood": hist_ood.tolist(),
            "n_ood": n_ood,
        },
        "wall_seconds": float(time.time() - t0),
    }
    path = os.path.join(RESULTS, "surrogate_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(RESULTS, "surrogate_weights.json"), "w") as f:
        json.dump(ens.to_json(), f)
    print(f"Saved {path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
