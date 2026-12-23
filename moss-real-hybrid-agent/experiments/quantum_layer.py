"""
Quantum layer for MOSS-mini: PQC policy benchmark + shot-cost-accounted QFIM.

Reuses the validated 3-qubit density-matrix simulator and optimisers of the
companion study (``experiments/quantum_policy.py`` and ``optimizers.py``) and
adds:
  * full single-qubit Pauli tomography (27 settings x n_shots x contexts) to
    estimate the mixed-state QFIM from finite shots,
  * a QNG loop that uses the estimated QFIM and charges its shot cost,
  * a shot-budget frontier comparing oracle-QFIM QNG, estimated-QFIM QNG and
    first-order PG-Adam at equal total shot budgets.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT_EXPERIMENTS = os.path.normpath(os.path.join(HERE, "..", "..", "experiments"))
if PARENT_EXPERIMENTS not in sys.path:
    sys.path.insert(0, PARENT_EXPERIMENTS)

import quantum_policy as qp          # noqa: E402
from optimizers import train          # noqa: E402

# ---------------------------------------------------------------------------
# Single-qubit Pauli bases and 3-qubit measurement settings
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=complex)
H_GATE = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2.0)
S_DAG = np.array([[1, 0], [0, -1j]], dtype=complex)
BASIS_UNITARY = {
    "X": H_GATE,                # U^dag Z U = X
    "Y": H_GATE @ S_DAG,        # U^dag Z U = Y
    "Z": I2,
}
PAULI = {
    "I": I2,
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
BASIS_NAMES = ("X", "Y", "Z")


def _kron_list(mats):
    out = np.array([[1.0]], dtype=complex)
    for m in mats:
        out = np.kron(out, m)
    return out


def _build_tomography_tables(n=3):
    """Precompute settings, rotations, sign vectors and Pauli matrices."""
    settings = []
    import itertools
    for combo in itertools.product(range(3), repeat=n):
        names = [BASIS_NAMES[c] for c in combo]
        U = _kron_list([BASIS_UNITARY[b] for b in names])
        # for every non-empty subset mask, Pauli label and +/- sign vector
        rows = []
        for mask in range(1, 1 << n):
            label = "".join(names[q] if (mask >> q) & 1 else "I" for q in range(n))
            signs = np.ones(1 << n)
            for x in range(1 << n):
                parity = 0
                for q in range(n):
                    if (mask >> q) & 1:
                        bit = (x >> (n - 1 - q)) & 1
                        parity ^= bit
                signs[x] = -1.0 if parity else 1.0
            rows.append((label, signs))
        settings.append((combo, names, U, rows))
    labels = ["".join(p) for p in itertools.product("IXYZ", repeat=n)]
    labels = [l for l in labels if set(l) != {"I"}]
    paulis = {}
    for lab in labels:
        paulis[lab] = _kron_list([PAULI[ch] for ch in lab])
    return settings, labels, paulis


_TOMO_TABLES = _build_tomography_tables(3)


def _state_rho(pol, theta, psi0):
    """Exact final state (dim x dim) for one context."""
    _, S_tot, _ = pol._build(theta)
    rho0 = np.outer(psi0, psi0.conj()).reshape(-1, order="F")
    return (S_tot @ rho0).reshape(pol.dim, pol.dim, order="F")


def _rho_derivs(pol, theta, psi0):
    _, _, dS = pol._build(theta)
    rho0 = np.outer(psi0, psi0.conj()).reshape(-1, order="F")
    dr = dS @ rho0  # (P, dim^2) column-major
    return dr.reshape(pol.n_params, pol.dim, pol.dim, order="F")


def qfim_from_rho(rho, drho):
    """SLD-QFIM from a (possibly estimated, PSD-projected) state and exact drho."""
    rho = 0.5 * (rho + rho.conj().T)
    w, V = np.linalg.eigh(rho)
    w = np.clip(w.real, 0.0, None)
    if w.sum() > 0:
        w = w / w.sum()
    p = drho.shape[0]
    D = np.einsum("ai,pab,bj->pij", V.conj().T, drho, V) if False else None
    # D[p,a,b] = <a| drho_p |b>
    D = np.empty((p, len(w), len(w)), dtype=complex)
    for i in range(p):
        D[i] = V.conj().T @ drho[i] @ V
    denom = w[:, None] + w[None, :]
    inv = np.where(denom > 1e-10, 1.0 / np.maximum(denom, 1e-10), 0.0)
    F = np.zeros((p, p))
    for i in range(p):
        for j in range(i, p):
            val = 2.0 * np.sum(np.real(D[i] * D[j].conj()) * inv)
            F[i, j] = F[j, i] = val
    F = 0.5 * (F + F.T)
    ew, EV = np.linalg.eigh(F)
    return (EV * np.clip(ew.real, 0.0, None)) @ EV.T


def tomography_rho(rho_true, n_shots, rng, return_paulis=False):
    """Estimate a 3-qubit density matrix from single-qubit Pauli tomography."""
    n = 3
    dim = 8
    settings, labels, paulis = _TOMO_TABLES
    est = {lab: 0.0 for lab in labels}
    cnt = {lab: 0 for lab in labels}
    for combo, names, U, rows in settings:
        rho_b = U @ rho_true @ U.conj().T
        p = np.clip(np.real(np.diag(rho_b)), 0.0, None)
        p = p / p.sum()
        counts = rng.multinomial(int(n_shots), p)
        freq = counts / float(n_shots)
        for lab, signs in rows:
            est[lab] += float(signs @ freq)
            cnt[lab] += 1
    rho_hat = np.eye(dim, dtype=complex)  # identity term <I> = 1
    for lab in labels:
        rho_hat += (est[lab] / cnt[lab]) * paulis[lab]
    rho_hat /= float(dim)
    rho_hat = 0.5 * (rho_hat + rho_hat.conj().T)
    if return_paulis:
        return rho_hat, {lab: est[lab] / cnt[lab] for lab in labels}
    return rho_hat


def project_psd_trace1(rho):
    rho = 0.5 * (rho + rho.conj().T)
    w, V = np.linalg.eigh(rho)
    w = np.clip(w.real, 0.0, None)
    if w.sum() <= 0:
        return np.eye(rho.shape[0], dtype=complex) / rho.shape[0]
    w = w / w.sum()
    return (V * w) @ V.conj().T


def estimated_qfim(pol, theta, contexts, n_shots, rng, project=True):
    """QFIM with exact model derivatives but state estimated by shot tomography.

    Shot cost: 27 settings * n_shots * len(contexts) (single-qubit Pauli bases).
    """
    theta = np.asarray(theta, dtype=float)
    F = np.zeros((pol.n_params, pol.n_params))
    for psi0 in contexts:
        rho = _state_rho(pol, theta, psi0)
        rho_hat = tomography_rho(rho, n_shots, rng)
        if project:
            rho_hat = project_psd_trace1(rho_hat)
        drho = _rho_derivs(pol, theta, psi0)
        F += qfim_from_rho(rho_hat, drho)
    F /= len(contexts)
    F = 0.5 * (F + F.T)
    ew, EV = np.linalg.eigh(F)
    return (EV * np.clip(ew.real, 0.0, None)) @ EV.T


# ---------------------------------------------------------------------------
# Optimisation loops
# ---------------------------------------------------------------------------
def qng_estimated_loop(pol, theta0, contexts, rewards, steps, shots, n_tomo,
                       rng, lam_fixed=0.02, lr=1.0, recompute_every=1,
                       eval_every=1):
    """QNG with finite-shot REINFORCE gradient and tomography-estimated QFIM.

    Returns theta, history and shot accounting (gradient + QFIM estimations).
    """
    theta = np.asarray(theta0, dtype=float).copy()
    P = pol.n_params
    Kc = len(contexts)
    grad_shots_per_iter = Kc * int(shots)
    tomo_shots_per_est = 27 * int(n_tomo) * Kc
    J_hist = [pol.evaluate(theta, contexts, rewards, need_qfim=False,
                           need_policy_fim=False)["J"]]
    F_hat = None
    total_shots = 0
    hist = dict(J=[J_hist[0]], shots=[0], lam=[], grad_norm=[], F_recompute=[])
    for k in range(steps):
        res = pol.evaluate(theta, contexts, rewards, shots=shots, rng=rng,
                           need_qfim=False, need_policy_fim=False)
        g = res["grad_hat"]
        total_shots += grad_shots_per_iter
        if F_hat is None or (k % recompute_every == 0):
            F_hat = estimated_qfim(pol, theta, contexts, n_tomo, rng)
            total_shots += tomo_shots_per_est
            hist["F_recompute"].append(1)
        else:
            hist["F_recompute"].append(0)
        scale = max(float(np.trace(F_hat) / P), 1e-8)
        lam = lam_fixed * scale
        M = F_hat + lam * np.eye(P)
        try:
            d = np.linalg.solve(M, g)
        except np.linalg.LinAlgError:
            d = np.linalg.lstsq(M, g, rcond=None)[0]
        theta = theta + lr * d
        J = pol.evaluate(theta, contexts, rewards, need_qfim=False,
                         need_policy_fim=False)["J"]
        hist["J"].append(float(J))
        hist["shots"].append(total_shots)
        hist["lam"].append(float(lam))
        hist["grad_norm"].append(float(np.linalg.norm(g)))
    return theta, hist


def run_method(method, setting_conf, seed, extra=None):
    """Run one optimisation method in a given regime; returns metrics + history."""
    extra = dict(extra or {})
    p_noise = setting_conf["p_noise"]
    shots = setting_conf["shots"]
    layers = setting_conf.get("layers", 3)
    steps = setting_conf["steps"]
    pol = qp.PQCPolicy(n=3, layers=layers, p_noise=p_noise)
    contexts = qp.make_contexts()
    rewards = qp.make_rewards()
    theta0 = np.random.default_rng(1000 + seed).normal(0.0, 0.3, pol.n_params)
    rng = np.random.default_rng(5000 + 101 * seed + 13 * len(method))
    t0 = time.time()
    if method == "PG-Adam":
        theta, hist = train(pol, theta0, "pg_adam", contexts, rewards, steps=steps,
                            shots=shots, rng=rng, config=dict(lr=extra.get("lr", 0.03)))
        J = np.array(hist["J"])
        out_hist = dict(J=J.tolist(), shots=(np.arange(len(J)) * 4 * (shots or 0)).tolist())
        shots_total = len(J) * 4 * (shots or 0)
    elif method == "QNG-exact":
        cfg = dict(lr=extra.get("lr", 1.0), lam_fixed=extra.get("lam_fixed", 0.005),
                   adaptive=False, use_tr=False, backtrack=False)
        theta, hist = train(pol, theta0, "qng", contexts, rewards, steps=steps,
                            shots=shots, rng=rng, config=cfg)
        J = np.array(hist["J"])
        out_hist = dict(J=J.tolist(), shots=(np.arange(len(J)) * 4 * (shots or 0)).tolist())
        shots_total = len(J) * 4 * (shots or 0)
    elif method == "QNA-TR":
        cfg = dict(kappa=0.0, adaptive=True, use_tr=True, eps_tr=0.2, delta_fs=0.5,
                   lam_min=0.005, lam_max=0.5, snr0=1.0, eta_max=1.0, backtrack=True)
        theta, hist = train(pol, theta0, "qnpg_adapt", contexts, rewards, steps=steps,
                            shots=shots, rng=rng, config=cfg)
        J = np.array(hist["J"])
        out_hist = dict(J=J.tolist(), shots=(np.arange(len(J)) * 4 * (shots or 0)).tolist())
        shots_total = len(J) * 4 * (shots or 0)
    elif method == "QNG-estimated":
        theta, hist = qng_estimated_loop(
            pol, theta0, contexts, rewards, steps=steps, shots=shots,
            n_tomo=extra.get("n_tomo", 32), rng=rng,
            lam_fixed=extra.get("lam_fixed", 0.02), lr=extra.get("lr", 1.0),
            recompute_every=extra.get("recompute_every", 1))
        out_hist = dict(J=hist["J"], shots=hist["shots"])
        shots_total = hist["shots"][-1]
    else:
        raise ValueError(method)
    J = np.array(out_hist["J"])
    elapsed = time.time() - t0
    S = np.array(out_hist["shots"], dtype=float)
    # AUC on the first 26 evaluations when available, else all
    k_auc = min(25, len(J) - 1)
    auc25 = float(np.trapezoid(J[:k_auc + 1], dx=1.0) / max(k_auc, 1)) if k_auc > 0 else float(J[0])
    return dict(
        method=method, seed=seed, extra=extra, elapsed_s=elapsed,
        final_J=float(J[-1]), best_J=float(np.max(J)), J_at_25=float(J[min(25, len(J) - 1)]),
        auc_25=auc25, n_iters=len(J) - 1, shots_total=float(shots_total),
        J_final_per_1k_shots=float(J[-1] / max(shots_total / 1000.0, 1e-9)),
        history=dict(J=J.tolist(), shots=S.tolist()),
        p_noise=p_noise, shots_per_iter=shots, layers=layers,
    )
