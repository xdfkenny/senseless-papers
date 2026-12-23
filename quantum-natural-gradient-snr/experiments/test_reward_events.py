"""Check that non-stationary reward events switch the tracked objective at the right step."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_policy as qp
from optimizers import train

ctx = qp.make_contexts()
R = qp.make_rewards()
R2 = qp.make_shifted_rewards()
pol = qp.PQCPolicy(3, 3, 0.0)
theta0 = np.random.default_rng(0).normal(0.0, 0.3, pol.n_params)
J1 = pol.evaluate(theta0, ctx, R, need_qfim=False, need_policy_fim=False)["J"]
J2 = pol.evaluate(theta0, ctx, R2, need_qfim=False, need_policy_fim=False)["J"]
# lr=0 keeps theta fixed so the J jump is due only to the reward switch at k=3
theta, hist = train(pol, theta0, "pg_sgd", ctx, R, steps=6, shots=None,
                    rng=np.random.default_rng(0), config=dict(lr=0.0),
                    reward_events={3: R2})
J = hist["J"]
print("J under original reward:", J1, "| J under shifted reward:", J2)
print("tracked J history:", [round(x, 6) for x in J])
assert len(J) == 7
assert all(abs(x - J1) < 1e-10 for x in J[:3])
assert all(abs(x - J2) < 1e-10 for x in J[3:])
print("REWARD-EVENT CHECK PASSED")
