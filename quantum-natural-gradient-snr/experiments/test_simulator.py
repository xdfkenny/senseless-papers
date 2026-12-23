"""Sanity checks for the density-matrix simulator and the analytical derivatives."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_policy as qp

rng = np.random.default_rng(7)
ctx, R = qp.make_contexts(), qp.make_rewards()

# 1. Superoperator trace preservation on maximally mixed state
for p in [0.0, 0.05, 0.08]:
    pol = qp.PQCPolicy(3, 3, p)
    vI = np.eye(8).reshape(-1, order="F")
    out = (pol.S_noise @ vI).reshape(8, 8, order="F")
    assert abs(np.trace(out) - 8) < 1e-10, (p, np.trace(out))

# 2. Analytic gradient vs central finite differences, ideal and noisy
for p in [0.0, 0.05]:
    pol = qp.PQCPolicy(3, 3, p)
    th = rng.normal(0, 0.3, pol.n_params)
    res = pol.evaluate(th, ctx, R)
    h = 1e-6
    g_fd = np.zeros(pol.n_params)
    for i in range(pol.n_params):
        tp, tm = th.copy(), th.copy(); tp[i] += h; tm[i] -= h
        Jp = pol.evaluate(tp, ctx, R, need_qfim=False, need_policy_fim=False)["J"]
        Jm = pol.evaluate(tm, ctx, R, need_qfim=False, need_policy_fim=False)["J"]
        g_fd[i] = (Jp - Jm) / (2 * h)
    err = np.max(np.abs(g_fd - res["grad"]))
    print(f"p_noise={p}: max |grad_analytic - grad_fd| = {err:.3e}")
    assert err < 1e-7

# 3. Pure-state QFIM equals 4 Re Fubini-Study from state-vector finite differences
pol = qp.PQCPolicy(3, 3, 0.0)
th = rng.normal(0, 0.3, pol.n_params); p = pol.n_params; h = 1e-6
res = pol.evaluate(th, ctx, R)
g = np.zeros((p, p))
for psi0 in ctx:
    psi = pol._build(th)[0] @ psi0
    dpsi = []
    for i in range(p):
        tp, tm = th.copy(), th.copy(); tp[i] += h; tm[i] -= h
        dpsi.append(((pol._build(tp)[0] - pol._build(tm)[0]) / (2 * h)) @ psi0)
    dpsi = np.array(dpsi)
    A = dpsi.conj() @ dpsi.T - np.outer(dpsi.conj() @ psi, (dpsi.conj() @ psi).conj())
    g += A.real
g /= len(ctx)
err = np.max(np.abs(res["Fq"] - 4 * g))
print(f"pure-state QFIM vs 4*Re(Fubini-Study): max abs error = {err:.3e}")
assert err < 1e-7

# 4. Bures/infidelity expansion: 1 - |<psi|phi>|^2 = (1/4) d^T F d + O(d^3)
d = rng.normal(0, 0.01, p)
c0 = np.array([pol._build(th)[0] @ x for x in ctx])
c1 = np.array([pol._build(th + d)[0] @ x for x in ctx])
infid = float(np.mean([1 - abs(np.vdot(a, b)) ** 2 for a, b in zip(c0, c1)]))
quad = float(0.25 * d @ res["Fq"] @ d)
print(f"Bures expansion: infidelity={infid:.8e}, (1/4)d^T F d={quad:.8e}, rel.err={abs(infid-quad)/infid:.2e}")
assert abs(infid - quad) / infid < 5e-3

# 5. Helstrom limit for four symmetric two-copy phase states.
#    Gram matrix of the COMPLEX overlaps <psi_c|psi_d> = (<phi_c|phi_d>)^2.
K = 4
def two_copy_state(c):
    psi1 = np.array([1.0, np.exp(1j * c * np.pi / 2)]) / np.sqrt(2.0)
    return np.kron(psi1, psi1)
states2 = [two_copy_state(c) for c in range(K)]
gram = np.array([[np.vdot(states2[c], states2[d]) for d in range(K)] for c in range(K)])
lam = np.linalg.eigvalsh(0.5 * (gram + gram.conj().T))
p_succ = (np.sum(np.sqrt(np.clip(lam, 0, None))) ** 2) / K ** 2
print("Gram eigenvalues (two-copy states):", np.round(lam, 6))
print(f"Helstrom limit (4 symmetric phase states, 2 copies) = {p_succ:.6f}")
assert abs(p_succ - (2 + np.sqrt(2)) ** 2 / 16) < 1e-10

# 6. Mixed-state SLD-QFIM vs Bures distance for the noisy channel (p=0.05)
pol_n = qp.PQCPolicy(3, 3, 0.05)
th_n = rng.normal(0, 0.3, pol_n.n_params)
res_n = pol_n.evaluate(th_n, ctx, R)
def rho_at(theta, ci):
    S = pol_n._build(theta)[1]
    rho0 = np.outer(ctx[ci], ctx[ci].conj()).reshape(-1, order="F")
    return (S @ rho0).reshape(8, 8, order="F")
def sqrtm(A):
    w, V = np.linalg.eigh(0.5 * (A + A.conj().T))
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T
def fidelity(A, B):
    sA = sqrtm(A); M = sA @ B @ sA
    w = np.linalg.eigvalsh(0.5 * (M + M.conj().T))
    return float(np.sum(np.sqrt(np.clip(w, 0, None))) ** 2)
d = rng.normal(size=pol_n.n_params); d /= np.linalg.norm(d)
dq = 1e-3 * d
db2 = np.mean([2 - 2 * np.sqrt(max(fidelity(rho_at(th_n, ci), rho_at(th_n + dq, ci)), 0.0))
               for ci in range(4)])
quad = float(0.25 * dq @ res_n["Fq"] @ dq)
print(f"Mixed-state QFIM check (p=0.05): D_B^2={db2:.6e}, (1/4)d^T F d={quad:.6e}, "
      f"rel.err={abs(db2-quad)/db2:.2e}")
assert abs(db2 - quad) / db2 < 1e-3


# 7. Helstrom limit for K=8 three-copy phase states (used in the K=8 task)
K8 = 8
def three_copy_state(c):
    psi1 = np.array([1.0, np.exp(1j * c * np.pi / 4)]) / np.sqrt(2.0)
    return np.kron(np.kron(psi1, psi1), psi1)
states8 = [three_copy_state(c) for c in range(K8)]
gram8 = np.array([[np.vdot(states8[c], states8[d]) for d in range(K8)] for c in range(K8)])
lam8 = np.linalg.eigvalsh(0.5 * (gram8 + gram8.conj().T))
p8 = (np.sum(np.sqrt(np.clip(lam8, 0, None))) ** 2) / K8 ** 2
print("Gram eigenvalues (K=8, three copies):", np.round(lam8, 6))
print(f"Helstrom limit (K=8, three copies) = {p8:.6f}")
assert abs(p8 - 0.46650635807162266) < 1e-9


# 8. Lemma 1 remainder for Bures distance is O(||d||^2), not O(||d||^3)
pol_d = qp.PQCPolicy(3, 3, 0.0)
th_d = rng.normal(0, 0.3, pol_d.n_params)
ctx0 = [ctx[0]]
F0 = pol_d.evaluate(th_d, ctx0, R[:1])["Fq"]
dvec = rng.normal(size=pol_d.n_params); dvec /= np.linalg.norm(dvec)
U0 = pol_d._build(th_d)[0]
psi0 = U0 @ ctx[0]
ratios = []
for eps in [1e-2, 5e-3, 2.5e-3]:
    phi = pol_d._build(th_d + eps * dvec)[0] @ ctx[0]
    fid = abs(np.vdot(psi0, phi)) ** 2
    db = np.sqrt(max(2.0 - 2.0 * np.sqrt(fid), 0.0))
    lin = 0.5 * np.sqrt(eps ** 2 * float(dvec @ F0 @ dvec))
    ratios.append((db - lin) / eps ** 2)
print("Lemma 1 Bures remainder/||d||^2 for eps=1e-2,5e-3,2.5e-3:", [f"{x:.4e}" for x in ratios])
assert max(abs(x) for x in ratios) / min(abs(x) for x in ratios) < 1.2 and abs(ratios[0]) > 0
print("ALL SIMULATOR CHECKS PASSED")
