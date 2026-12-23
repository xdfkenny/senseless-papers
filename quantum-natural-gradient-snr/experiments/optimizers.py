"""
Policy optimisers for the quantum contextual bandit.

Methods (``method`` argument of :func:`train`)
------------------------------------------------
pg_adam      : first-order policy gradient with Adam
pg_sgd       : first-order policy gradient with plain SGD (reference)
qng          : quantum natural gradient with fixed damping (config: lam_fixed, lr)
qnpg_adapt   : QNA-TR family.  Config flags select the variant:
               adaptive=True/False, use_tr=True/False, kappa>=0.
               The paper's proposed method uses adaptive damping + trust region;
               setting use_tr=False gives the "QNA w/o TR" ablation, and
               adaptive=False with lam_fixed gives a fixed-damping QNG+TR variant.
cfim         : classical policy-FIM natural gradient (experimental option)
qna          : QNG without policy-FIM term (equivalent to kappa=0)
"""
from __future__ import annotations

import warnings

# NumPy/Accelerate on macOS may emit spurious floating-point flags from
# complex matmul even when inputs/outputs are finite; results are checked
# against finite differences in test_simulator.py.
warnings.filterwarnings("ignore", message=".*in matmul", category=RuntimeWarning)

import numpy as np


def sym_psd(F):
    F = 0.5 * (F + F.T)
    w, V = np.linalg.eigh(F)
    return (V * np.clip(w, 0.0, None)) @ V.T


def policy_kl_from_result(res_a, res_b):
    pi = np.clip(res_a["pi"], 1e-12, 1.0)
    qi = np.clip(res_b["pi"], 1e-12, 1.0)
    return float(np.mean(np.sum(pi * np.log(pi / qi), axis=1)))


def train(policy, theta0, method, eval_contexts, rewards, steps=300,
          shots=None, rng=None, config=None, track_metric=True,
          reward_events=None):
    """Train a policy and return parameter vector plus training history.

    ``reward_events`` is an optional mapping ``{iteration: new_reward_matrix}``
    that changes the reward function before the given iteration (non-stationary
    environment).  The policy is evaluated again at the switch point so that
    the recorded J history always refers to the reward active at that step.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    reward_events = {} if reward_events is None else dict(reward_events)
    current_rewards = rewards
    cfg = dict(config or {})
    theta = np.asarray(theta0, dtype=float).copy()
    p = policy.n_params
    hist = {k: [] for k in [
        "J", "grad_norm", "theta_norm", "step_norm", "lam", "eta",
        "kl_step", "bures_step", "snr", "noise_norm", "cond"
    ]}

    # Adam state
    m = np.zeros(p)
    v = np.zeros(p)
    beta1 = cfg.get("beta1", 0.9)
    beta2 = cfg.get("beta2", 0.999)
    adam_eps = cfg.get("adam_eps", 1e-8)

    # Metric configuration
    kappa = cfg.get("kappa", 0.0)          # weight of classical policy FIM
    lam_min = cfg.get("lam_min", 0.005)    # minimum relative damping (paper default)
    lam_max = cfg.get("lam_max", 0.5)      # maximum relative damping (paper default)
    snr0 = cfg.get("snr0", 1.0)            # SNR where damping is halfway
    lam_abs = cfg.get("lam_abs", 1e-8)
    eta_max = cfg.get("eta_max", 1.0)
    eps_tr = cfg.get("eps_tr", 0.2)        # KL trust-region radius (paper default)
    delta_fs = cfg.get("delta_fs", 0.5)    # Fubini-Study infidelity radius (paper default)
    snr_mode = cfg.get("snr_mode", "ratio")  # "ratio" (legacy) or "debiased"
    backtrack = cfg.get("backtrack", True)
    max_backtrack = cfg.get("max_backtrack", 8)
    lr = cfg.get("lr", 0.05)
    adaptive = cfg.get("adaptive", True)
    use_tr = cfg.get("use_tr", True)
    lam_fixed = cfg.get("lam_fixed", 0.1)

    res_track = policy.evaluate(
        theta, eval_contexts, rewards, shots=None, rng=rng,
        need_qfim=False, need_policy_fim=False,
    )

    for k in range(steps):
        if k in reward_events:
            current_rewards = reward_events[k]
            res_track = policy.evaluate(
                theta, eval_contexts, current_rewards, shots=None, rng=rng,
                need_qfim=False, need_policy_fim=False,
            )
        res = policy.evaluate(
            theta, eval_contexts, current_rewards, shots=shots, rng=rng,
            need_qfim=(method not in ("pg_adam", "pg_sgd")),
            need_policy_fim=(method not in ("pg_adam", "pg_sgd", "qng", "qng_adapt")),
        )
        g_true = res["grad"]
        g = res["grad_hat"] if ("grad_hat" in res and shots is not None) else g_true
        noise_mse = res.get("noise_mse", 0.0) if shots is not None else 0.0
        noise_norm = float(np.sqrt(max(noise_mse, 0.0)))
        gnorm = float(np.linalg.norm(g))
        if shots is None:
            snr = np.inf
        elif snr_mode == "debiased":
            snr = float(res.get("snr_debiased", 0.0))
        else:
            snr = float(res.get("snr_ratio", gnorm / (noise_norm + 1e-12)))

        Fq = res["Fq"]
        Fp = res["Fp"]
        trFq = float(np.trace(Fq) / p) if Fq.size else 0.0
        trFp = float(np.trace(Fp) / p) if Fp.size else 0.0

        step_info = {"lam": 0.0, "eta": 0.0, "cond": 0.0}
        if method in ("pg_adam", "pg_sgd"):
            if method == "pg_adam":
                m = beta1 * m + (1 - beta1) * g
                v = beta2 * v + (1 - beta2) * (g * g)
                mhat = m / (1 - beta1 ** (k + 1))
                vhat = v / (1 - beta2 ** (k + 1))
                delta = lr * mhat / (np.sqrt(vhat) + adam_eps)
            else:
                delta = lr * g
        else:
            if method in ("cfim",):
                base = Fp.copy()
                kappa_eff = 0.0
            elif method in ("qna", "qnpg_adapt_nofp"):
                base = Fq.copy()
                kappa_eff = 0.0
            else:
                base = Fq + kappa * Fp
                kappa_eff = kappa
            base = sym_psd(base)
            scale = max(float(np.trace(base) / p), 1e-8)
            if adaptive:
                # high noise-to-signal -> stronger damping
                ratio = (snr / snr0) ** 2 if np.isfinite(snr) else 1e18
                lam_rel = lam_min + (lam_max - lam_min) / (1.0 + ratio)
            else:
                lam_rel = lam_fixed
            lam = lam_rel * scale + lam_abs
            M = base + lam * np.eye(p)
            # solve M d = g
            try:
                d = np.linalg.solve(M, g)
            except np.linalg.LinAlgError:
                d = np.linalg.lstsq(M, g, rcond=None)[0]
            w = np.linalg.eigvalsh(M)
            cond = float(w[-1] / max(w[0], 1e-15))
            if use_tr:
                # KL trust region: KL(pi_theta || pi_{theta+eta d}) ~ eta^2/2 d^T Fp d
                if method in ("cfim",):
                    # use Bures radius since Fp is the metric itself
                    q_pi = float(d @ Fp @ d)
                    eta_kl = np.sqrt(2.0 * eps_tr / (q_pi + 1e-12))
                else:
                    q_pi = float(d @ Fp @ d) if Fp.size else 0.0
                    eta_kl = np.sqrt(2.0 * eps_tr / (max(q_pi, 1e-12))) if q_pi > 0 else np.inf
                q_q = float(d @ Fq @ d) if Fq.size else 0.0
                eta_fs = (2.0 * np.sqrt(delta_fs / max(q_q, 1e-12))
                          if q_q > 0 else np.inf)
                eta = float(min(eta_max, eta_kl, eta_fs))
            else:
                base_eta = float(cfg.get("lr", 1.0))
                sched = cfg.get("eta_schedule")
                if sched == "cosine":
                    frac = k / max(steps - 1, 1)
                    floor = float(cfg.get("eta_floor", 0.1))
                    factor = floor + (1.0 - floor) * 0.5 * (1.0 + np.cos(np.pi * frac))
                elif sched == "exp":
                    factor = float(cfg.get("eta_decay", 0.995)) ** k
                else:
                    factor = 1.0
                eta = base_eta * factor
            delta = eta * d
            step_info = {"lam": float(lam), "eta": float(eta), "cond": cond}
            if backtrack:
                # line search on the KL constraint using fresh evaluations
                eta_try = eta
                for bt in range(max_backtrack):
                    cand = theta + eta_try * d
                    # cheap eval: no QFIM/policy FIM, no shots needed for KL
                    cand_res = policy.evaluate(
                        cand, eval_contexts, current_rewards, shots=None, rng=rng,
                        need_qfim=False, need_policy_fim=False,
                    )
                    kl = policy_kl_from_result(res_track, cand_res)
                    if kl <= eps_tr * 1.25 or eta_try < 1e-6:
                        break
                    eta_try *= 0.5
                if eta_try != eta:
                    delta = eta_try * d
                    step_info["eta"] = float(eta_try)
                step_info["eta_bt"] = float(eta_try)

        theta_new = theta + delta
        # Exact policy at the new point: used for tracking, KL diagnostics and
        # as the reference for the next line search.
        res_new = policy.evaluate(
            theta_new, eval_contexts, current_rewards, shots=None, rng=rng,
            need_qfim=False, need_policy_fim=False,
        )
        kl_step = policy_kl_from_result(res_track, res_new)
        # Bures angle approximation from QFIM at old theta (for diagnostics)
        if Fq.size:
            q_step = float(delta @ Fq @ delta)
            bures = 0.5 * np.sqrt(max(q_step, 0.0))
        else:
            bures = 0.0

        hist["J"].append(res_track["J"])
        hist["grad_norm"].append(gnorm)
        hist["theta_norm"].append(float(np.linalg.norm(theta)))
        hist["step_norm"].append(float(np.linalg.norm(delta)))
        hist["lam"].append(step_info["lam"])
        hist["eta"].append(step_info["eta"])
        hist["kl_step"].append(kl_step)
        hist["bures_step"].append(float(bures))
        hist["snr"].append(float(snr) if np.isfinite(snr) else 1e9)
        hist["noise_norm"].append(noise_norm)
        hist["cond"].append(step_info["cond"])

        theta = theta_new
        res_track = res_new

    hist["J"].append(res_track["J"])
    return theta, hist
