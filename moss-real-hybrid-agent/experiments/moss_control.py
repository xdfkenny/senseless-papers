"""
Control, safety and policy layers for the MOSS-mini testbed.

Contents
--------
* ADMMQP             : small dense QP solver  min 1/2 z'Pz + q'z  s.t. Gz <= h
* MPC                : condensed linear receding-horizon QP on the nominal twin
* ReferenceGovernor  : predictive scaling safety filter (cheap, always-feasible fallback)
* LinearPolicy / ES  : small interpretable policy trained by evolution strategies
* run_episode        : closed-loop simulator (estimator, controller, filter, plant)
"""
from __future__ import annotations

import time

import numpy as np

import moss_core as mc


# ---------------------------------------------------------------------------
# Dense QP via ADMM with slack splitting
# ---------------------------------------------------------------------------
class ADMMQP:
    """Solve min 1/2 z'Pz + q'z s.t. G z <= h by ADMM (z + s = h, s >= 0)."""

    def __init__(self, P, G, rho=0.4, normalize=True, max_iter=600, tol=1e-6):
        self.P = 0.5 * (P + P.T)
        G = np.asarray(G, dtype=float)
        self.n = self.P.shape[0]
        rn = np.linalg.norm(G, axis=1)
        self.keep = rn > 1e-14
        G = G[self.keep]
        rn = rn[self.keep]
        self.rn = rn
        if normalize:
            self.G = G / rn[:, None]
        else:
            self.G = G.copy()
            self.rn = np.ones(len(rn))
        self.rho = float(rho)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.M_inv = np.linalg.inv(self.P + self.rho * (self.G.T @ self.G))
        self.pred = 0

    def solve(self, q, h, warm=None, max_iter=None):
        h = np.asarray(h, dtype=float)[self.keep] / self.rn
        G, rho, Mi = self.G, self.rho, self.M_inv
        if warm is None:
            z = np.zeros(self.n)
            s = np.zeros(len(h))
            y = np.zeros(len(h))
        else:
            z, s, y = (a.copy() for a in warm)
        iters = 0
        limit = self.max_iter if max_iter is None else int(max_iter)
        for it in range(limit):
            z = Mi @ (-q + rho * (G.T @ (h - s - y)))
            Gz = G @ z
            s_prev = s
            s = np.maximum(0.0, h - Gz - y)
            y = y + Gz + s - h
            iters += 1
            if it % 10 == 9 or it == 0:
                r = Gz + s - h
                rd = rho * (G.T @ (s - s_prev))
                if (np.linalg.norm(r) < self.tol * (1.0 + np.linalg.norm(h))
                        and np.linalg.norm(rd) < self.tol * (1.0 + np.linalg.norm(q))):
                    break
        self.pred = iters
        return z, (z, s, y)


# ---------------------------------------------------------------------------
# Condensed linear MPC
# ---------------------------------------------------------------------------
class MPC:
    """maximise sum of thrust over H steps subject to nominal strain/thermal limits."""

    def __init__(self, nom, cfg, H=10, eps=1e-3, lam_smooth=0.02, rho=0.4,
                 mar_e=0.003, mar_T=0.4, max_iter=600, tol=1e-6):
        self.nom, self.cfg, self.H = nom, cfg, H
        self.mar_e, self.mar_T = mar_e, mar_T
        A, B = nom["A"], nom["B"]
        M, N, n_x = cfg.M, cfg.N, cfg.n_x
        Cstr = np.zeros((M, n_x))
        Cstr[:, :M] = nom["strain_mat"]
        CT = np.zeros((N, n_x))
        CT[:, 2 * M:2 * M + N] = np.eye(N)
        nvar = N * H
        As = [np.eye(n_x)]
        for _ in range(H):
            As.append(A @ As[-1])
        rows, h0, Hx = [], [], []
        for k in range(1, H + 1):
            Gam = np.zeros((n_x, nvar))
            for j in range(k):
                Gam[:, j * N:(j + 1) * N] = As[k - 1 - j] @ B
            Phi = As[k]
            for C, lim, mar in ((Cstr, cfg.e_max, mar_e), (-Cstr, cfg.e_max, mar_e),
                                (CT, cfg.T_max, mar_T)):
                rows.append(C @ Gam)
                Hx.append(C @ Phi)
                h0.append(np.full(C.shape[0], lim - mar))
        rows.append(np.eye(nvar))
        Hx.append(np.zeros((nvar, n_x)))
        h0.append(np.ones(nvar))
        rows.append(-np.eye(nvar))
        Hx.append(np.zeros((nvar, n_x)))
        h0.append(np.zeros(nvar))
        self.G = np.vstack(rows)
        self.h0 = np.concatenate(h0)
        self.Hx = np.vstack(Hx)
        D = np.zeros((N * (H - 1), nvar))
        for k in range(H - 1):
            D[k * N:(k + 1) * N, k * N:(k + 1) * N] = np.eye(N)
            D[k * N:(k + 1) * N, (k + 1) * N:(k + 2) * N] = -np.eye(N)
        P = eps * np.eye(nvar) + lam_smooth * (D.T @ D)
        self.q = -np.ones(nvar)
        self.qp = ADMMQP(P, self.G, rho=rho, normalize=True, max_iter=max_iter, tol=tol)

    def solve(self, x, max_iter=None):
        h = self.h0 - self.Hx @ x
        z, _ = self.qp.solve(self.q, h, warm=None, max_iter=max_iter)
        return np.clip(z[:self.cfg.N], 0.0, 1.0), z


# ---------------------------------------------------------------------------
# Predictive scaling safety filter (reference governor)
# ---------------------------------------------------------------------------
class ReferenceGovernor:
    """Largest alpha in [0,1] such that constant u = alpha * u_ref over K steps
    keeps the nominal prediction inside the tightened safe set.

    Fallback: if even alpha=0 is predicted unsafe, returns u=0 and flags it.
    """

    def __init__(self, nom, cfg, K=60, mar_e=0.010, mar_T=1.0, n_bisect=10):
        self.nom, self.cfg, self.K = nom, cfg, K
        self.mar_e, self.mar_T = mar_e, mar_T
        self.n_bisect = n_bisect
        A, B = nom["A"], nom["B"]
        M, N, n_x = cfg.M, cfg.N, cfg.n_x
        self.Cstr = np.zeros((M, n_x))
        self.Cstr[:, :M] = nom["strain_mat"]
        self.CT = np.zeros((N, n_x))
        self.CT[:, 2 * M:2 * M + N] = np.eye(N)
        # Precompute x_k = Ak @ x + Ssum_k @ v and the stacked constraint maps
        self.Ak = [np.eye(n_x)]
        for _ in range(K):
            self.Ak.append(A @ self.Ak[-1])
        self.Ssum = [np.zeros((n_x, N))]
        for _ in range(K):
            self.Ssum.append(A @ self.Ssum[-1] + B)
        self.E_all = np.vstack([self.Cstr @ self.Ak[k] for k in range(1, K + 1)])
        self.ES_all = np.vstack([self.Cstr @ self.Ssum[k] for k in range(1, K + 1)])
        self.T_all = np.vstack([self.CT @ self.Ak[k] for k in range(1, K + 1)])
        self.TS_all = np.vstack([self.CT @ self.Ssum[k] for k in range(1, K + 1)])
        self.nofeas = 0
        self.calls = 0
        self._alphas = []

    def _max_viol(self, x, v):
        lim_e = self.cfg.e_max - self.mar_e
        lim_T = self.cfg.T_max - self.mar_T
        e = self.E_all @ x + self.ES_all @ v
        t = self.T_all @ x + self.TS_all @ v
        return max(float(np.max(np.abs(e))) - lim_e, float(np.max(t)) - lim_T)

    def __call__(self, x, u_ref):
        self.calls += 1
        u_ref = np.clip(np.asarray(u_ref, dtype=float), 0.0, 1.0)
        if self._max_viol(x, u_ref) <= 0.0:
            self._alphas.append(1.0)
            return u_ref, 1.0
        if self._max_viol(x, np.zeros(self.cfg.N)) > 0.0:
            self.nofeas += 1
            self._alphas.append(0.0)
            return np.zeros(self.cfg.N), 0.0
        lo, hi = 0.0, 1.0
        for _ in range(self.n_bisect):
            mid = 0.5 * (lo + hi)
            if self._max_viol(x, mid * u_ref) <= 0.0:
                lo = mid
            else:
                hi = mid
        self._alphas.append(lo)
        return lo * u_ref, lo

    @property
    def alpha_mean(self):
        return float(np.mean(self._alphas)) if self._alphas else 1.0


# ---------------------------------------------------------------------------
# Small interpretable linear policy (trained by evolution strategies)
# ---------------------------------------------------------------------------
class LinearPolicy:
    """u_i = clip(b_i + sum_k w_k f_{i,k}(x, t), 0, 1) with shared feature weights."""

    feature_names = ("T", "e_prev", "e_cur", "w", "T2", "e_prev2", "e_cur2", "t", "t2")

    def __init__(self, cfg):
        self.cfg = cfg
        self.M, self.N, self.H = cfg.M, cfg.N, cfg.H
        self.nw = len(self.feature_names)
        self.n_params = self.nw + self.N
        self.e_prev = (cfg.engine_nodes - 1) % self.M
        self.e_cur = cfg.engine_nodes % self.M
        self.n_max = 0.5

    def features(self, x, k):
        cfg = self.cfg
        T = x[2 * self.M:2 * self.M + self.N] / cfg.T_max
        e = self.nom_strain @ x[:self.M] / cfg.e_max
        w = x[self.M + cfg.engine_nodes] / self.n_max
        t = k / max(self.H - 1, 1)
        feats = np.stack([
            T,
            e[self.e_prev],
            e[self.e_cur],
            w,
            T ** 2,
            e[self.e_prev] * np.abs(e[self.e_prev]),
            e[self.e_cur] * np.abs(e[self.e_cur]),
            np.full(self.N, t),
            np.full(self.N, t * t),
        ], axis=1)  # (N, nw)
        return feats

    def __call__(self, params, x, k):
        params = np.asarray(params, dtype=float)
        w = params[:self.nw]
        b = params[self.nw:]
        feats = self.features(x, k)
        return np.clip(b + feats @ w, 0.0, 1.0)


def attach_strain(policy, nom):
    policy.nom_strain = nom["strain_mat"]
    return policy


def evaluate_policy(policy, params, seeds_train, cfg, nom, penalty=0.3):
    """ES objective: mean progress minus violation penalty over training seeds."""
    vals = []
    for seed in seeds_train:
        res = run_episode("policy", seed=seed, cfg=cfg, nom=nom, policy=policy,
                          policy_params=params, shield=False, training=True)
        vals.append(res["progress"] - penalty * res["viol_steps"])
    return float(np.mean(vals))


def es_train(policy, cfg, nom, seeds, generations=70, pop=16, sigma0=0.15,
             sigma1=0.05, lr=0.12, penalty=0.3, seed=123, verbose=False):
    """Antithetic rank-shaped evolution strategies; returns (params, history)."""
    rng = np.random.default_rng(seed)
    n = policy.n_params
    theta = np.zeros(n)
    # sensible initial bias: moderate thrust and slight thermal feedback
    theta[:policy.nw] = 0.0
    theta[policy.nw:] = 0.45
    m = np.zeros(n)
    v = np.zeros(n)
    hist = []
    for g in range(generations):
        sigma = sigma0 * (sigma1 / sigma0) ** (g / max(generations - 1, 1))
        eps = rng.normal(0.0, 1.0, size=(pop // 2, n))
        rewards = np.zeros(pop)
        for p in range(pop // 2):
            for sign_i, sgn in enumerate((+1.0, -1.0)):
                idx = 2 * p + sign_i
                cand = theta + sgn * sigma * eps[p]
                # one training seed per candidate, rotating deterministically
                tr_seed = seeds[(g * pop + idx) % len(seeds)]
                res = run_episode("policy", seed=tr_seed, cfg=cfg, nom=nom, policy=policy,
                                  policy_params=cand, shield=False, training=True)
                rewards[idx] = res["progress"] - penalty * res["viol_steps"]
        # centered ranks -> [-1, 1]
        order = np.argsort(np.argsort(rewards))
        shaped = (order / (pop - 1)) * 2.0 - 1.0
        grad = np.zeros(n)
        for p in range(pop // 2):
            grad += shaped[2 * p] * eps[p] - shaped[2 * p + 1] * eps[p]
        grad /= (pop * sigma)
        # Adam
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        mhat = m / (1 - 0.9 ** (g + 1))
        vhat = v / (1 - 0.999 ** (g + 1))
        theta = theta + lr * mhat / (np.sqrt(vhat) + 1e-8)
        # evaluate on the training seed list every 5 generations
        if g % 5 == 0 or g == generations - 1:
            ev = [run_episode("policy", seed=s, cfg=cfg, nom=nom, policy=policy,
                              policy_params=theta, shield=False, training=True) for s in seeds[:3]]
            rec = dict(gen=g, sigma=float(sigma), mean_train_reward=float(np.mean(rewards)),
                       eval_progress=float(np.mean([r["progress"] for r in ev])),
                       eval_viol=float(np.mean([r["viol_steps"] for r in ev])))
            hist.append(rec)
            if verbose:
                print(rec)
    return theta, hist


# ---------------------------------------------------------------------------
# Closed-loop episode
# ---------------------------------------------------------------------------
def run_episode(base_controller="mpc", seed=0, cfg=None, nom=None, shield=True,
                observer="kf", policy=None, policy_params=None,
                mpc_kw=None, gov_kw=None, plant_cfg=None,
                mismatch=True, nonlinear=True, disturbance=True,
                record_history=False, training=False, llm_actions=None):
    """Run one episode of the MOSS-mini closed loop.

    base_controller: 'zero' | 'const' | 'max' | 'mpc' | 'policy' | 'llm'
    shield: apply the ReferenceGovernor safety filter to the base command.
    observer: 'kf' or 'raw'
    """
    if cfg is None:
        cfg = mc.MOSSConfig()
    if nom is None:
        nom = mc.build_nominal(cfg)
    pcfg = cfg if plant_cfg is None else plant_cfg
    rng = np.random.default_rng(10_000 + seed)
    plant = mc.TruePlant(pcfg, seed=seed, mismatch=mismatch, nonlinear=nonlinear,
                         disturbance=disturbance)
    kf = mc.KalmanFilter(nom, cfg)
    kf.reset()
    governor_kw = dict(K=60, mar_e=0.010, mar_T=1.0)
    if gov_kw:
        governor_kw.update(gov_kw)
    gov = ReferenceGovernor(nom, cfg, **governor_kw)
    mpc = None
    if base_controller == "mpc":
        mpc_kwargs = dict(H=10, mar_e=0.003, mar_T=0.4, rho=0.4)
        if mpc_kw:
            mpc_kwargs.update(mpc_kw)
        mpc = MPC(nom, cfg, **mpc_kwargs)
    M, N = cfg.M, cfg.N
    Cstr = nom["strain_mat"]
    x_true = plant.x.copy()
    u_prev = np.zeros(N)
    # for 'policy' base controller, keep the policy bound to nominal strain matrix
    if base_controller == "policy":
        policy = attach_strain(policy, nom)
    hist = dict(e=[], T=[], he=[], hT=[], q=[], u=[], alpha=[], kf_e=[], kf_w=[], kf_T=[],
                raw_e=[], raw_w=[], raw_T=[], t_mpc=[], t_gov=[], u_ref=[])
    t_mpc = 0.0
    t_gov = 0.0
    for k in range(cfg.H):
        x_at = x_true.copy()
        z = mc.make_measurement(x_at, cfg, rng, sensor_noise=True, strain_mat=Cstr)
        if observer == "kf":
            kf.predict(u_prev)
            kf.update(z)
            x_hat = kf.x.copy()
            raw_x = mc.state_from_measurement(z, cfg)
        else:
            raw_x = mc.state_from_measurement(z, cfg)
            x_hat = raw_x.copy()
        # command
        t0 = time.perf_counter()
        if base_controller == "zero":
            u_ref_cmd = np.zeros(N)
        elif base_controller == "const":
            u_ref_cmd = 0.40 * np.ones(N)
        elif base_controller == "max":
            u_ref_cmd = np.ones(N)
        elif base_controller == "mpc":
            u_ref_cmd, _ = mpc.solve(x_hat)
        elif base_controller == "policy":
            u_ref_cmd = policy(policy_params, x_hat, k)
        elif base_controller == "llm":
            u_ref_cmd = np.asarray(llm_actions[k], dtype=float)
        else:
            raise ValueError(base_controller)
        t_mpc += time.perf_counter() - t0
        u = u_ref_cmd.copy()
        alpha = 1.0
        if shield:
            t0 = time.perf_counter()
            u, alpha = gov(x_hat, u_ref_cmd)
            t_gov += time.perf_counter() - t0
        u = np.clip(u, 0.0, 1.0)
        # error diagnostics against the pre-action true state
        e_true = Cstr @ x_at[:M]
        hist["kf_e"].append(Cstr @ (x_hat[:M] - x_at[:M]))
        hist["kf_w"].append(x_hat[M:2 * M] - x_at[M:2 * M])
        hist["kf_T"].append(x_hat[2 * M:2 * M + N] - x_at[2 * M:2 * M + N])
        hist["raw_e"].append(Cstr @ (raw_x[:M] - x_at[:M]))
        hist["raw_w"].append(raw_x[M:2 * M] - x_at[M:2 * M])
        hist["raw_T"].append(raw_x[2 * M:2 * M + N] - x_at[2 * M:2 * M + N])
        # apply and log
        x_true = plant.step(u, k)
        u_prev = u
        e, T, he, hT = mc.safety_values(x_true, cfg, Cstr)
        hist["e"].append(e)
        hist["T"].append(T)
        hist["he"].append(he)
        hist["hT"].append(hT)
        hist["q"].append(x_true[-1])
        hist["u"].append(float(np.sum(u)))
        hist["alpha"].append(alpha)
        hist["t_mpc"].append(t_mpc)
        hist["t_gov"].append(t_gov)
        hist["u_ref"].append(u_ref_cmd.copy())
    he = np.array(hist["he"])
    hT = np.array(hist["hT"])
    viol = (he < -1e-12) | (hT < -1e-12)

    def _rmse(list_of_vec):
        a = np.asarray(list_of_vec)
        return float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0

    out = dict(
        base_controller=base_controller, seed=seed, shield=bool(shield), observer=observer,
        progress=float(x_true[-1]),
        viol_steps=int(np.sum(viol)), viol_rate=float(np.mean(viol)),
        max_e=float(np.max(hist["e"])), mean_e=float(np.mean(hist["e"])),
        min_he=float(np.min(he)), max_T=float(np.max(hist["T"])),
        min_hT=float(np.min(hT)),
        final_Tmax=float(np.max(x_true[2 * M:2 * M + N])),
        kf_e_rmse=_rmse(hist["kf_e"]), kf_w_rmse=_rmse(hist["kf_w"]), kf_T_rmse=_rmse(hist["kf_T"]),
        raw_e_rmse=_rmse(hist["raw_e"]), raw_w_rmse=_rmse(hist["raw_w"]), raw_T_rmse=_rmse(hist["raw_T"]),
        t_mpc=float(t_mpc), t_gov=float(t_gov),
        alpha_mean=float(np.mean(hist["alpha"])), nofeas=int(gov.nofeas),
    )
    if record_history:
        out["history"] = {k: (np.array(v) if k != "u_ref" else np.array(v)) for k, v in hist.items()}
        out["history"]["x_final"] = x_true
    return out
