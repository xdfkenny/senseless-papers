"""
Quantum phase-discrimination bandit simulator and optimizers.

Simulator
---------
n = 3 qubits, L trainable layers, each layer:
  * Ry(alpha_{l,q}) then Rz(beta_{l,q}) on every qubit  (2 params / qubit / layer)
  * CNOT ring (0->1, 1->2, 2->0)
  * local depolarizing noise with probability p_noise after the layer
The agent receives one of K=4 quantum contexts
  |psi_c> = ((|0> + exp(i c pi/2)|1>)/sqrt(2))^{otimes 2} otimes |0>,
applies the PQC and measures all qubits.  The first two measurement bits define
the action a in {0,1,2,3}; reward is 1 if a == c, else 0.

Everything is implemented with dense state vectors / 8x8 density matrices and
column-major vectorisation, so the whole experiment is self-contained (NumPy only).
"""
from __future__ import annotations

import warnings

# NumPy/Accelerate on macOS may emit spurious floating-point flags from
# complex matmul even when inputs/outputs are finite; results are checked
# against finite differences in test_simulator.py.
warnings.filterwarnings("ignore", message=".*in matmul", category=RuntimeWarning)

import numpy as np

# ---------------------------------------------------------------------------
# Basic gates
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)

K = 4  # number of contexts / actions


def ry(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def dry(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    return 0.5 * np.array([[-s, -c], [c, -s]], dtype=complex)


def rz(b):
    return np.diag([np.exp(-0.5j * b), np.exp(0.5j * b)]).astype(complex)


def drz(b):
    return np.diag([-0.5j * np.exp(-0.5j * b), 0.5j * np.exp(0.5j * b)]).astype(complex)


def cnot_matrix(n, control, target):
    dim = 1 << n
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        # qubit 0 is the most significant bit
        bc = (x >> (n - 1 - control)) & 1
        bt = (x >> (n - 1 - target)) & 1
        y = x
        if bc:
            y ^= 1 << (n - 1 - target)
        U[y, x] = 1.0
    return U


def build_ring_cnot(n):
    U = np.eye(1 << n, dtype=complex)
    for q in range(n):
        U = cnot_matrix(n, q, (q + 1) % n) @ U
    return U


# ---------------------------------------------------------------------------
# Noise superoperator
# ---------------------------------------------------------------------------
def noise_superop(n, p):
    """Full local-depolarizing superoperator on n qubits (column-major vec).

    Builds the 4^n Kraus operators K_a = K_{a_0} otimes ... otimes K_{a_{n-1}}
    explicitly, then S = sum_a kron(K_a.conj(), K_a).
    """
    dim = 1 << n
    if p <= 0:
        return np.eye(dim * dim, dtype=complex)
    Ks = [np.sqrt(1.0 - p) * I2,
          np.sqrt(p / 3.0) * X,
          np.sqrt(p / 3.0) * Y,
          np.sqrt(p / 3.0) * Z]
    S = np.zeros((dim * dim, dim * dim), dtype=complex)
    for idx in range(4 ** n):
        K = np.array([[1.0]], dtype=complex)
        for q in range(n):
            K = np.kron(K, Ks[(idx >> (2 * q)) & 3])
        S += np.kron(K.conj(), K)
    return S


# ---------------------------------------------------------------------------
# Parameterised quantum circuit
# ---------------------------------------------------------------------------
class PQCPolicy:
    def __init__(self, n=3, layers=3, p_noise=0.0, n_actions=K, action_mapping="contiguous"):
        self.n = n
        self.layers = layers
        self.p_noise = float(p_noise)
        self.dim = 1 << n
        self.n_actions = n_actions
        self.params_per_layer = 2 * n
        self.n_params = layers * self.params_per_layer
        self.cnot_ring = build_ring_cnot(n)
        self.S_noise = noise_superop(n, p_noise)
        # contiguous action partition: first log2(n_actions) bits define action
        self.n_action_bits = int(np.log2(n_actions))
        assert 1 << self.n_action_bits == n_actions
        assert self.n_action_bits <= n
        self.action_mapping = action_mapping
        if action_mapping == "contiguous":
            self.action_of_outcome = np.array(
                [x >> (n - self.n_action_bits) for x in range(self.dim)]
            )
        elif action_mapping == "parity":
            # two parity bits on the three measured qubits (global partition)
            acts = []
            for x in range(self.dim):
                b = [(x >> (n - 1 - q)) & 1 for q in range(n)]
                hi = b[0] ^ b[1]
                lo = b[1] ^ b[2]
                acts.append((hi << 1) | lo)
            self.action_of_outcome = np.array(acts)
        else:
            raise ValueError(action_mapping)

    # -- circuit pieces -----------------------------------------------------
    def layer_unitary(self, theta_layer):
        n = self.n
        Uqs, dUqs = [], []
        for q in range(n):
            a = theta_layer[2 * q]
            b = theta_layer[2 * q + 1]
            Uqs.append(rz(b) @ ry(a))
            dUqs.append((rz(b) @ dry(a), drz(b) @ ry(a)))
        U_loc = np.array([[1.0]], dtype=complex)
        for Uq in Uqs:
            U_loc = np.kron(U_loc, Uq)
        U = self.cnot_ring @ U_loc
        # derivatives of the local layer (CNOT commutes with derivative)
        derivs = []
        for q in range(n):
            for k in range(2):
                mats = list(Uqs)
                mats[q] = dUqs[q][k]
                D_loc = np.array([[1.0]], dtype=complex)
                for m in mats:
                    D_loc = np.kron(D_loc, m)
                derivs.append(self.cnot_ring @ D_loc)
        return U, derivs

    def _build(self, theta):
        """Return total unitary (noiseless), total superoperator and dS/dtheta."""
        theta = np.asarray(theta, dtype=float)
        layer_S, layer_dS = [], []
        for l in range(self.layers):
            th_l = theta[l * self.params_per_layer:(l + 1) * self.params_per_layer]
            U, dU = self.layer_unitary(th_l)
            # column-major vec: vec(U rho U^dag) = (U^* kron U) vec(rho)
            S_u = np.kron(U.conj(), U)
            layer_S.append(self.S_noise @ S_u)
            ds = []
            for D in dU:
                dSu = np.kron(D.conj(), U) + np.kron(U.conj(), D)
                ds.append(self.S_noise @ dSu)
            layer_dS.append(ds)

        # total superoperator S_tot = S_{L-1} ... S_0
        prefix = [np.eye(4 ** self.n, dtype=complex)]
        for l in range(self.layers):
            prefix.append(layer_S[l] @ prefix[-1])
        S_tot = prefix[-1]
        suffix = [np.eye(4 ** self.n, dtype=complex)] * (self.layers + 1)
        for l in range(self.layers - 1, -1, -1):
            suffix[l] = suffix[l + 1] @ layer_S[l]

        dS = []
        for l in range(self.layers):
            left = suffix[l + 1]
            right = prefix[l]
            for ds in layer_dS[l]:
                dS.append(left @ ds @ right)

        # noiseless total unitary for pure-state checks (same gate order)
        U_tot = np.eye(self.dim, dtype=complex)
        for l in range(self.layers):
            th_l = theta[l * self.params_per_layer:(l + 1) * self.params_per_layer]
            U_l, _ = self.layer_unitary(th_l)
            U_tot = U_l @ U_tot
        return U_tot, S_tot, np.array(dS)

    # -- evaluation ---------------------------------------------------------
    def evaluate(self, theta, contexts, rewards, shots=None, rng=None,
                 need_qfim=True, need_policy_fim=True):
        """Evaluate objective, analytic policy gradient, QFIM and policy FIM.

        contexts: list/array of initial state vectors |phi_c> (dim,)
        rewards: (K, n_actions) reward matrix
        If shots is not None, also returns a finite-shot REINFORCE gradient and
        a noise estimate from splitting the shots into two halves.
        """
        theta = np.asarray(theta, dtype=float)
        U_tot, S_tot, dS = self._build(theta)
        n, dim = self.n, self.dim
        Kc = len(contexts)
        p = self.n_params
        diag_idx = np.arange(dim) * (dim + 1)

        pi_all = np.zeros((Kc, self.n_actions))
        dpi_all = np.zeros((Kc, p, self.n_actions))
        dJ = np.zeros(p)
        Fq = np.zeros((p, p))
        Fp = np.zeros((p, p))
        rho_vecs = []
        drho_vecs = []  # list per context of (p, dim*dim)

        for ci, psi0 in enumerate(contexts):
            rho0 = np.outer(psi0, psi0.conj()).reshape(-1, order='F')  # column-major vec
            rho = S_tot @ rho0
            rho_vecs.append(rho)
            drho = dS @ rho0  # (p, dim^2)
            drho_vecs.append(drho)
            probs_x = np.real(rho[diag_idx])
            probs_x = np.clip(probs_x, 0.0, None)
            probs_x /= probs_x.sum()
            # action probabilities (vectorised aggregation)
            pi = np.bincount(self.action_of_outcome, weights=probs_x,
                             minlength=self.n_actions).real
            pi = np.clip(pi, 0.0, None)
            pi /= pi.sum()
            pi_all[ci] = pi

            # d probabilities: (p, dim) real
            dprobs_x = np.real(drho[:, diag_idx])
            dpi = np.zeros((p, self.n_actions))
            for a in range(self.n_actions):
                mask = self.action_of_outcome == a
                dpi[:, a] = dprobs_x[:, mask].sum(axis=1)
            dpi_all[ci] = dpi
            dJ += dpi @ rewards[ci]
            # classical policy Fisher information
            if need_policy_fim:
                score = np.zeros_like(dpi)
                ok = pi > 1e-12
                score[:, ok] = dpi[:, ok] / pi[ok]
                Fp += score @ score.T

            # quantum Fisher information (SLD / Bures metric)
            if need_qfim:
                rho_m = rho.reshape(dim, dim, order='F')
                rho_m = 0.5 * (rho_m + rho_m.conj().T)
                evals, evecs = np.linalg.eigh(rho_m)
                lam = np.clip(evals, 0.0, None)
                V = evecs
                # rotated derivatives D_i[a,b] = <a|drho_i|b>
                D = np.empty((p, dim, dim), dtype=complex)
                for i in range(p):
                    drho_m = drho[i].reshape(dim, dim, order='F')
                    D[i] = V.conj().T @ drho_m @ V
                denom = lam[:, None] + lam[None, :]
                # pairs (a,b) with lam_a + lam_b = 0 do not contribute
                inv_denom = np.where(denom > 1e-10, 1.0 / np.maximum(denom, 1e-10), 0.0)
                # Fq_ij = sum_ab 2 Re(D_i[a,b] conj(D_j[a,b])) / (lam_a + lam_b)
                for i in range(p):
                    for j in range(i, p):
                        val = 2.0 * np.sum(
                            np.real(D[i] * D[j].conj()) * inv_denom
                        )
                        Fq[i, j] += val
        dJ /= Kc
        Fp /= Kc
        Fq /= Kc
        Fq = np.triu(Fq) + np.triu(Fq, 1).T
        # numerical clean-up: project to PSD
        Fq = 0.5 * (Fq + Fq.T)
        w, V = np.linalg.eigh(Fq)
        w = np.clip(w, 0.0, None)
        Fq = (V * w) @ V.T
        Fp = 0.5 * (Fp + Fp.T)
        w, V = np.linalg.eigh(Fp)
        Fp = (V * np.clip(w, 0.0, None)) @ V.T

        out = {
            "J": float(np.mean(np.sum(pi_all * rewards, axis=1))),
            "grad": dJ,
            "pi": pi_all,
            "dpi": dpi_all,
            "Fq": Fq,
            "Fp": Fp,
            "U": U_tot,
            "S": S_tot,
        }

        # finite-shot REINFORCE gradient, split-half noise estimate
        if shots is not None:
            rng = np.random.default_rng() if rng is None else rng
            M = int(shots)
            half = M // 2
            g_halves = [np.zeros(p), np.zeros(p)]
            for ci in range(Kc):
                pi = pi_all[ci]
                dpi = dpi_all[ci]
                # draw M action samples
                a_s = rng.choice(self.n_actions, size=M, p=pi)
                r_s = rewards[ci][a_s]
                for h in range(2):
                    sl = slice(h * half, (h + 1) * half)
                    a_h = a_s[sl]
                    r_h = r_s[sl]
                    base = r_h.mean()
                    # accumulate score weighted by (r - baseline)
                    for a in range(self.n_actions):
                        cnt = np.sum(a_h == a)
                        if cnt == 0:
                            continue
                        score = dpi[:, a] / max(pi[a], 1e-12)
                        g_halves[h] += (cnt / half) * (r_h[a_h == a].sum() / cnt - base) * score
            g_halves = [g / Kc for g in g_halves]
            g1, g2 = g_halves
            g_hat = 0.5 * (g1 + g2)
            noise_mse = 0.25 * float(np.sum((g1 - g2) ** 2))
            out["grad_hat"] = g_hat
            out["grad_halves"] = np.array(g_halves)
            out["noise_mse"] = noise_mse
            if noise_mse > 0:
                out["snr_ratio"] = float(np.linalg.norm(g_hat) / (np.sqrt(noise_mse) + 1e-12))
                # debiased signal power: max(g1 . g2, 0) is unbiased for ||g||^2
                out["snr_debiased"] = float(np.sqrt(max(float(g1 @ g2), 0.0) / noise_mse))
            else:
                out["snr_ratio"] = 1e9
                out["snr_debiased"] = 1e9
        return out


# ---------------------------------------------------------------------------
# Contexts and reward matrix
# ---------------------------------------------------------------------------
def make_contexts(n=3):
    contexts = []
    for c in range(K):
        phase = c * np.pi / 2.0
        psi1 = np.array([1.0, np.exp(1j * phase)]) / np.sqrt(2.0)
        anc = np.array([1.0, 0.0], dtype=complex)
        psi = np.kron(np.kron(psi1, psi1), anc) if n == 3 else None
        if n != 3:
            raise ValueError("context construction implemented for n=3")
        contexts.append(psi)
    return contexts


def make_rewards(one_hot=True):
    R = np.zeros((K, K))
    for c in range(K):
        R[c, c] = 1.0
    return R


# ---------------------------------------------------------------------------
# Metrics / utilities
# ---------------------------------------------------------------------------
def bures_infidelity_pure(psi, phi):
    return float(max(0.0, 1.0 - abs(np.vdot(psi, phi)) ** 2))


def kl_policy(pi, qi, eps=1e-12):
    pi = np.clip(pi, eps, 1.0)
    qi = np.clip(qi, eps, 1.0)
    return float(np.sum(pi * np.log(pi / qi)))


def policy_kl(result_a, result_b):
    return float(np.mean(np.sum(result_a["pi"] * np.log(
        np.clip(result_a["pi"], 1e-12, 1.0) / np.clip(result_b["pi"], 1e-12, 1.0)), axis=1)))


if __name__ == "__main__":
    ctx = make_contexts()
    R = make_rewards()
    pol = PQCPolicy(n=3, layers=3, p_noise=0.0)
    rng = np.random.default_rng(0)
    theta = rng.normal(0, 0.3, pol.n_params)
    res = pol.evaluate(theta, ctx, R)
    print("J", res["J"], "||g||", np.linalg.norm(res["grad"]))
    print("Fq eig", np.round(np.linalg.eigvalsh(res["Fq"]), 5))
    print("Fp eig", np.round(np.linalg.eigvalsh(res["Fp"]), 5))
    # finite difference check
    h = 1e-6
    g_fd = np.zeros(pol.n_params)
    for i in range(pol.n_params):
        tp = theta.copy(); tp[i] += h
        tm = theta.copy(); tm[i] -= h
        g_fd[i] = (pol.evaluate(tp, ctx, R, need_qfim=False, need_policy_fim=False)["J"]
                   - pol.evaluate(tm, ctx, R, need_qfim=False, need_policy_fim=False)["J"]) / (2 * h)
    print("max grad err", np.max(np.abs(g_fd - res["grad"])))
    # finite shot check
    res_s = pol.evaluate(theta, ctx, R, shots=1024, rng=np.random.default_rng(1))
    print("grad_hat err", np.linalg.norm(res_s["grad_hat"] - res["grad"]),
          "noise est", np.sqrt(res_s["noise_mse"]))


# ---------------------------------------------------------------------------
# Additional tasks used in the extended experiments (v0.3)
# ---------------------------------------------------------------------------
def make_contexts_k8():
    """Eight symmetric phase states encoded in three copies (8 actions)."""
    contexts = []
    for c in range(8):
        phase = c * np.pi / 4.0
        psi1 = np.array([1.0, np.exp(1j * phase)]) / np.sqrt(2.0)
        contexts.append(np.kron(np.kron(psi1, psi1), psi1))
    return contexts


def make_rewards_k8():
    return np.eye(8)


def make_shifted_rewards(perm=(2, 0, 3, 1)):
    """Reward matrix whose optimal action for context c is perm[c]."""
    R = np.zeros((K, K))
    for c, a in enumerate(perm):
        R[c, a] = 1.0
    return R
