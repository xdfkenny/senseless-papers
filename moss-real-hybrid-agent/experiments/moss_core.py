"""
MOSS-mini: reproducible testbed for a hybrid classical-quantum control stack.

The testbed is a synthetic planetary-control analogue ("Earth Engine array"):
  * a periodic 24-node crust ring driven by N=8 thrusters placed every 3 nodes,
  * a per-engine thermal state with first-order heating and cooling,
  * a scalar mission-progress accumulator (thrust-seconds),
  * a nonlinear, mismatched "true plant" with disturbances and sensor noise,
  * a nominal linear digital twin used by estimation, MPC and the safety shield.

Everything is NumPy-only (no SciPy / PyTorch) so the whole suite is
self-contained and reproducible on a stock macOS Python 3.9 install.
"""
from __future__ import annotations

import time
import warnings

warnings.filterwarnings("ignore", message=".*in matmul", category=RuntimeWarning)

import numpy as np


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
class MOSSConfig:
    """All constants of the MOSS-mini benchmark (nominal digital twin + truth)."""

    # geometry / time
    M = 24              # ring nodes
    N = 8               # engines
    dt = 0.1            # control step [s]
    H = 100             # steps per episode (10 s)
    engine_nodes = np.arange(0, 24, 3)

    # nominal structural model: y'' = -omega^2 K y - 2 zeta omega y' + F u
    omega = 2.0
    zeta = 0.08
    gamma = 0.02        # anchoring of the ring to the core
    force = 1.0

    # nominal thermal model: T_{k+1} = aT*T_k + (1-aT)*T_eq_gain*u_k
    tau_th = 6.0
    T_eq_gain = 30.0
    T_max = 15.0
    e_max = 0.09

    # true-plant mismatch and nonlinearity (unknown to the digital twin)
    true_omega = 2.03
    true_zeta = 0.085
    true_force = 0.985
    true_gamma = 0.021
    cubic = 0.0010          # cubic stiffening in true plant
    cooling_beta = 0.08     # nonlinear radiative correction
    dist_amp = 0.015        # sinusoidal disturbance on ring acceleration
    dist_freqs = (0.11, 0.27, 0.93)   # Hz, chosen off the ring resonances
    impulse_prob = 0.04     # per-step probability of a small impulse event
    impulse_amp = 0.025

    # sensor noise (strain gauges e=S y and thermometers T)
    sigma_e = 0.0015
    sigma_T = 0.25

    # safety margins / lookahead used by the reference governor (see moss_control)
    shield_margin_e = 0.010
    shield_margin_T = 1.0
    shield_horizon = 60

    @property
    def n_x(self):
        return 2 * self.M + self.N + 1

    @property
    def n_u(self):
        return self.N


# ---------------------------------------------------------------------------
# Matrix exponential (scaling & squaring with a Taylor series)
# ---------------------------------------------------------------------------
def expm(A, order=18):
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    nrm = float(np.max(np.sum(np.abs(A), axis=1))) if n else 0.0
    s = max(0, int(np.ceil(np.log2(nrm / 0.5)))) if nrm > 0.5 else 0
    As = A / (2.0 ** s)
    E = np.eye(n)
    term = np.eye(n)
    for k in range(1, order + 1):
        term = term @ As / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


# ---------------------------------------------------------------------------
# Nominal digital twin (linear discrete-time model)
# ---------------------------------------------------------------------------
def ring_stiffness(M, gamma):
    K = np.zeros((M, M))
    for j in range(M):
        K[j, j] = 2.0 + gamma
        K[j, (j - 1) % M] = -1.0
        K[j, (j + 1) % M] = -1.0
    return K


def build_nominal(cfg: MOSSConfig):
    """Return the nominal discrete-time model x_{k+1}=A x_k + B u_k."""
    M, N, dt = cfg.M, cfg.N, cfg.dt
    K = ring_stiffness(M, cfg.gamma)
    As = np.zeros((2 * M, 2 * M))
    As[:M, M:] = np.eye(M)
    As[M:, :M] = -(cfg.omega ** 2) * K
    As[M:, M:] = -2.0 * cfg.zeta * cfg.omega * np.eye(M)
    Bs = np.zeros((2 * M, N))
    Bs[M + cfg.engine_nodes, np.arange(N)] = cfg.force

    aug = np.zeros((2 * M + N, 2 * M + N))
    aug[:2 * M, :2 * M] = As
    aug[:2 * M, 2 * M:] = Bs
    E = expm(aug * dt)
    Ad_s = E[:2 * M, :2 * M]
    Bd_s = E[:2 * M, 2 * M:]

    n_x = cfg.n_x
    A = np.zeros((n_x, n_x))
    B = np.zeros((n_x, N))
    A[:2 * M, :2 * M] = Ad_s
    B[:2 * M, :] = Bd_s

    aT = float(np.exp(-dt / cfg.tau_th))
    bT = (1.0 - aT) * cfg.T_eq_gain
    A[2 * M:2 * M + N, 2 * M:2 * M + N] = aT * np.eye(N)
    B[2 * M:2 * M + N, :] = bT * np.eye(N)

    A[-1, -1] = 1.0
    B[-1, :] = dt

    C = np.zeros((M + N, n_x))
    C[:M, :M] = strain_matrix(M)
    C[M:, 2 * M:2 * M + N] = np.eye(N)

    # continuous-time matrices for the nonlinear truth
    return {
        "A": A, "B": B, "C": C,
        "As": As, "Bs": Bs, "K": K,
        "aT": aT, "bT": bT,
        "y_idx": np.arange(M),
        "w_idx": np.arange(M, 2 * M),
        "T_idx": np.arange(2 * M, 2 * M + N),
        "q_idx": 2 * M + N,
        "strain_mat": strain_matrix(M),
        "Q": np.zeros(n_x),  # placeholder for measurement map of q
    }


def strain_matrix(M):
    """e = S y with e_j = y_{j+1} - y_j (cyclic)."""
    S = np.zeros((M, M))
    for j in range(M):
        S[j, (j + 1) % M] = 1.0
        S[j, j] = -1.0
    return S


def strain(y):
    return np.roll(y, -1) - y


# ---------------------------------------------------------------------------
# True plant (continuous nonlinear ODE integrated with RK4)
# ---------------------------------------------------------------------------
class TruePlant:
    """Nonlinear mismatched plant with disturbances; deterministic given seed."""

    def __init__(self, cfg: MOSSConfig, seed=0, mismatch=True, nonlinear=True,
                 disturbance=True):
        self.cfg = cfg
        self.mismatch = mismatch
        self.nonlinear = nonlinear
        self.disturbance = disturbance
        rng = np.random.default_rng(1000 + seed)
        self.phases = rng.uniform(0, 2 * np.pi, size=(len(cfg.dist_freqs), cfg.M))
        self.amps = cfg.dist_amp * (0.6 + 0.8 * rng.random((len(cfg.dist_freqs), cfg.M)))
        self.impulse_times = {}
        if disturbance:
            n_events = rng.poisson(cfg.impulse_prob * cfg.H)
            times = rng.integers(1, cfg.H, size=n_events) if n_events > 0 else []
            self.impulse_times = {int(t): rng.normal(0, cfg.impulse_amp, size=cfg.M)
                                  for t in times}
        self.K = ring_stiffness(cfg.M, cfg.true_gamma if mismatch else cfg.gamma)
        self.omega = cfg.true_omega if mismatch else cfg.omega
        self.zeta = cfg.true_zeta if mismatch else cfg.zeta
        self.force = cfg.true_force if mismatch else cfg.force
        self.cubic = cfg.cubic if nonlinear else 0.0
        self.beta = cfg.cooling_beta if nonlinear else 0.0
        self.reset()

    def reset(self, x0=None):
        M, N = self.cfg.M, self.cfg.N
        if x0 is None:
            x0 = np.zeros(2 * M + N + 1)
        self.x = np.array(x0, dtype=float).copy()
        self.t = 0.0

    def _dist(self, t, step):
        """Time-varying acceleration disturbance on the ring nodes."""
        if not self.disturbance:
            return np.zeros(self.cfg.M)
        d = np.zeros(self.cfg.M)
        for f, ph, a in zip(self.cfg.dist_freqs, self.phases, self.amps):
            d += a * np.sin(2 * np.pi * f * t + ph)
        return d

    def _deriv(self, x, u, dist):
        cfg = self.cfg
        M, N = cfg.M, cfg.N
        y = x[:M]
        w = x[M:2 * M]
        T = x[2 * M:2 * M + N]
        dy = w
        acc = -(self.omega ** 2) * (self.K @ y + self.cubic * y ** 3) \
              - 2.0 * self.zeta * self.omega * w + dist
        acc = acc.copy()
        acc[cfg.engine_nodes] += self.force * u
        # thermal: heating linear in u, linear cooling + nonlinear radiative term
        a_th = cfg.T_eq_gain / cfg.tau_th
        dT = a_th * u - (a_th / cfg.T_eq_gain) * T * (1.0 + self.beta * T / cfg.T_max)
        return np.concatenate([dy, acc, dT, [0.0]])

    def step(self, u, step_index=None):
        """Advance one control step dt with zero-order hold on u (RK4, 4 substeps)."""
        cfg = self.cfg
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        M, N = cfg.M, cfg.N
        n_sub = 4
        h = cfg.dt / n_sub
        x = self.x.copy()
        # q accumulates thrust-seconds
        x[-1] += cfg.dt * float(np.sum(u))
        t0 = self.t
        # optional impulse at this step
        imp = np.zeros(2 * M + N + 1)
        if step_index is not None and step_index in self.impulse_times:
            imp[M:2 * M] = self.impulse_times[step_index]
        for s in range(n_sub):
            ts = t0 + s * h
            # impulse is injected as an instantaneous velocity jump at substep 0
            if s == 0:
                x = x + imp
            d1 = self._deriv(x, u, self._dist(ts, step_index))
            d2 = self._deriv(x + 0.5 * h * d1, u, self._dist(ts + 0.5 * h, step_index))
            d3 = self._deriv(x + 0.5 * h * d2, u, self._dist(ts + 0.5 * h, step_index))
            d4 = self._deriv(x + h * d3, u, self._dist(ts + h, step_index))
            x = x + (h / 6.0) * (d1 + 2 * d2 + 2 * d3 + d4)
        self.x = x
        self.t = t0 + cfg.dt
        return self.x.copy()


# ---------------------------------------------------------------------------
# Safety metrics
# ---------------------------------------------------------------------------
def safety_values(x, cfg: MOSSConfig, strain_mat=None):
    """Return peak strain, peak temperature, slacks (h_e, h_T) and violation flag."""
    M, N = cfg.M, cfg.N
    if strain_mat is None:
        strain_mat = strain_matrix(M)
    e = strain_mat @ x[:M]
    peak_e = float(np.max(np.abs(e)))
    peak_T = float(np.max(x[2 * M:2 * M + N]))
    h_e = cfg.e_max - peak_e
    h_T = cfg.T_max - peak_T
    return peak_e, peak_T, h_e, h_T


def is_violation(x, cfg: MOSSConfig, strain_mat=None):
    peak_e, peak_T, h_e, h_T = safety_values(x, cfg, strain_mat)
    return (h_e < -1e-12) or (h_T < -1e-12)


# ---------------------------------------------------------------------------
# Kalman filter on the nominal model
# ---------------------------------------------------------------------------
class KalmanFilter:
    """Linear KF for x=[y,w,T,q] with measurements of y and T."""

    def __init__(self, nom, cfg: MOSSConfig, q_scale=0.5, r_scale=1.0, p0_scale=1.0):
        self.A, self.B, self.C = nom["A"], nom["B"], nom["C"]
        self.cfg = cfg
        n = cfg.n_x
        m = self.C.shape[0]
        # process noise: structural position / velocity / thermal / q
        Q = np.zeros((n, n))
        M, N = cfg.M, cfg.N
        qy = 1e-8 * q_scale
        qw = 1e-4 * q_scale
        qT = 5e-3 * q_scale
        Q[:M, :M] = qy * np.eye(M)
        Q[M:2 * M, M:2 * M] = qw * np.eye(M)
        Q[2 * M:2 * M + N, 2 * M:2 * M + N] = qT * np.eye(N)
        Q[-1, -1] = 1e-12
        self.Q = Q
        R = np.zeros((m, m))
        R[:M, :M] = (cfg.sigma_e ** 2) * np.eye(M) * r_scale
        R[M:, M:] = (cfg.sigma_T ** 2) * np.eye(N) * r_scale
        self.R = R
        # initial covariance: the plant starts at rest, so the prior is tight
        P0 = np.zeros((n, n))
        P0[:M, :M] = 1e-8 * p0_scale * np.eye(M)
        P0[M:2 * M, M:2 * M] = 1e-8 * p0_scale * np.eye(M)
        P0[2 * M:2 * M + N, 2 * M:2 * M + N] = 1e-6 * p0_scale * np.eye(N)
        P0[-1, -1] = 1e-12
        self.P0 = P0
        self.x = np.zeros(n)
        self.P = P0.copy()

    def reset(self, x0=None):
        self.x = np.zeros(self.cfg.n_x) if x0 is None else np.array(x0, dtype=float).copy()
        self.P = self.P0.copy()

    def predict(self, u):
        self.x = self.A @ self.x + self.B @ u
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x

    def update(self, z):
        y = z - self.C @ self.x
        S = self.C @ self.P @ self.C.T + self.R
        K = np.linalg.solve(S, self.C @ self.P).T
        self.x = self.x + K @ y
        I_KC = np.eye(self.cfg.n_x) - K @ self.C
        self.P = I_KC @ self.P @ I_KC.T + K @ self.R @ K.T
        return self.x

    def step(self, z, u_applied):
        """Propagate with previous control, then correct with measurement z."""
        self.predict(u_applied)
        self.update(z)
        return self.x.copy()


def make_measurement(x, cfg: MOSSConfig, rng=None, sensor_noise=True, strain_mat=None):
    """Noisy measurement of local strain e = S y and temperatures T."""
    if strain_mat is None:
        strain_mat = strain_matrix(cfg.M)
    z = np.concatenate([strain_mat @ x[:cfg.M], x[2 * cfg.M:2 * cfg.M + cfg.N]]).copy()
    if sensor_noise and rng is not None:
        z[:cfg.M] += rng.normal(0, cfg.sigma_e, size=cfg.M)
        z[cfg.M:] += rng.normal(0, cfg.sigma_T, size=cfg.N)
    return z


_PINV_CACHE = {}


def state_from_measurement(z, cfg: MOSSConfig):
    """Naive memoryless observer: invert strain to zero-mean y, w=0, T=z_T."""
    key = cfg.M
    if key not in _PINV_CACHE:
        _PINV_CACHE[key] = np.linalg.pinv(strain_matrix(cfg.M))
    x = np.zeros(cfg.n_x)
    x[:cfg.M] = _PINV_CACHE[key] @ z[:cfg.M]
    x[2 * cfg.M:2 * cfg.M + cfg.N] = np.clip(z[cfg.M:], 0.0, None)
    return x
