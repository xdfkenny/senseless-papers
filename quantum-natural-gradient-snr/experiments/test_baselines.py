"""Regression test for the fixed cfim path and the new baseline options."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_policy as qp
from optimizers import train

ctx, R = qp.make_contexts(), qp.make_rewards()
pol = qp.PQCPolicy(3, 3, 0.05)
th0 = np.random.default_rng(0).normal(0.0, 0.3, pol.n_params)
res = pol.evaluate(th0, ctx, R, shots=256, rng=np.random.default_rng(1),
                   need_qfim=True, need_policy_fim=True)
assert np.linalg.norm(res["Fq"]) > 0 and np.linalg.norm(res["Fp"]) > 0
assert "snr_debiased" in res and "snr_ratio" in res
_, h_cfim = train(pol, th0, "cfim", ctx, R, steps=3, shots=256, rng=np.random.default_rng(2),
                  config=dict(lr=1.0, lam_fixed=0.2, adaptive=False, use_tr=False, backtrack=False))
assert len(h_cfim["J"]) == 4 and np.all(np.array(h_cfim["lam"]) > 0)
_, h_cos = train(pol, th0, "qng", ctx, R, steps=5, shots=256, rng=np.random.default_rng(3),
                 config=dict(lr=1.0, lam_fixed=0.02, adaptive=False, use_tr=False, backtrack=False,
                             eta_schedule="cosine", eta_floor=0.1))
assert np.all(np.array(h_cos["eta"]) <= 1.0) and np.all(np.array(h_cos["eta"]) >= 0.1) and np.any(np.array(h_cos["eta"]) < 0.99)
_, h_deb = train(pol, th0, "qnpg_adapt", ctx, R, steps=3, shots=256, rng=np.random.default_rng(4),
                 config=dict(snr_mode="debiased", lam_min=0.005, lam_max=0.05, snr0=0.5))
assert len(h_deb["J"]) == 4 and np.all(np.array(h_deb["lam"]) > 0)
print("CFIM FIM norm:", round(float(np.linalg.norm(res["Fp"])), 4), "| QFIM norm:", round(float(np.linalg.norm(res["Fq"])), 4))
print("CFIM steps lam:", np.round(h_cfim["lam"], 4).tolist())
print("Cosine eta:", np.round(h_cos["eta"], 3).tolist())
print("BASELINES REGRESSION CHECK PASSED")
