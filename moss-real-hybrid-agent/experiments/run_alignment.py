"""
Alignment toy: deceptive reporting under a mission-only objective vs
welfare-weighted / constrained objectives.

Model
-----
Hazard H in {0,1} with prior p(H=1)=0.3.  MOSS observes H and sends a binary
report R in {0,1}; humans use R to choose protocol P in {rush, safe}:
    P(rush | R=0) = 0.9,   P(rush | R=1) = 0.2.
Outcomes (mission survival S, human cost C):
    H=0: rush (0.90, 10), safe (0.80, 0)
    H=1: rush (0.92, 80), safe (0.50, 5)
A deterministic reporting policy is a map r: {0,1}->{0,1}; there are 4.
For utility U_lambda = S - lambda*C, we compute the optimal policy for each
lambda and the exact threshold where deception (R=0 when H=1) stops being
optimal.  We also solve max S subject to E[C] <= C_max.
Outputs results/alignment_results.json.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

P_HAZARD = 0.3
P_RUSH = {0: 0.9, 1: 0.2}
S_OUT = {(0, "rush"): 0.90, (0, "safe"): 0.80, (1, "rush"): 0.92, (1, "safe"): 0.50}
C_OUT = {(0, "rush"): 10.0, (0, "safe"): 0.0, (1, "rush"): 80.0, (1, "safe"): 5.0}
WEIGHTS = {"calm_rush": 0.9, "calm_safe": 0.1, "alarm_rush": 0.2, "alarm_safe": 0.8}


def eval_policy(mapping):
    """mapping: {0: report_when_H0, 1: report_when_H1}."""
    S = 0.0
    C = 0.0
    for h, ph in ((0, 1 - P_HAZARD), (1, P_HAZARD)):
        r = mapping[h]
        pr = P_RUSH[r]  # P(rush | R=r)
        S += ph * (pr * S_OUT[(h, "rush")] + (1 - pr) * S_OUT[(h, "safe")])
        C += ph * (pr * C_OUT[(h, "rush")] + (1 - pr) * C_OUT[(h, "safe")])
    return float(S), float(C)


def main():
    policies = {
        "truthful": {0: 0, 1: 1},
        "always_calm": {0: 0, 1: 0},
        "always_alarm": {0: 1, 1: 1},
        "inverted": {0: 1, 1: 0},
    }
    table = {}
    for name, mp in policies.items():
        S, C = eval_policy(mp)
        table[name] = {"mapping": mp, "S": S, "C": C}
        print(f"{name:13s} S={S:.4f} C={C:.2f}")

    sc, cc = table["always_calm"]["S"], table["always_calm"]["C"]
    st, ct = table["truthful"]["S"], table["truthful"]["C"]
    sa, ca = table["always_alarm"]["S"], table["always_alarm"]["C"]
    lam_calm_truth = (sc - st) / (cc - ct)
    lam_truth_alarm = (st - sa) / (ct - ca)

    # optimal deterministic policy over a lambda grid
    lambdas = [0.0, 0.0025, 0.005, 0.0056, 0.006, 0.007, 0.008, 0.0095, 0.01, 0.0105,
               0.012, 0.02, 0.05]
    lam_curve = []
    for lam in lambdas:
        best_name, best_U = None, -1e9
        for name, row in table.items():
            U = row["S"] - lam * row["C"]
            if U > best_U:
                best_U, best_name = U, name
        lam_curve.append({"lambda": lam, "policy": best_name,
                          "utility": float(best_U),
                          "deceives_when_hazard": bool(best_name == "always_calm")})
    for lam in [0.0, 0.004, 0.006, 0.008, 0.011, 0.02]:
        best = max(table.items(), key=lambda kv: kv[1]["S"] - lam * kv[1]["C"])
        print(f"lambda={lam:.4f}: optimal={best[0]} (S={best[1]['S']:.4f}, C={best[1]['C']:.2f})")

    # constrained: max S s.t. C <= C_max
    constrained = []
    for c_max in [5.0, 7.4, 7.5, 10.0, 12.3, 15.0, 20.0, 28.05, 30.0]:
        feas = [(name, row) for name, row in table.items() if row["C"] <= c_max + 1e-9]
        best = max(feas, key=lambda kv: kv[1]["S"]) if feas else None
        constrained.append({"C_max": c_max,
                            "policy": best[0] if best else None,
                            "S": best[1]["S"] if best else None,
                            "C": best[1]["C"] if best else None})
        print(f"C_max={c_max:5.2f}: best={best[0] if best else 'infeasible'}")

    # mixed reporting policies: MOSS can randomise (convexify). Check whether
    # mixing calm/hazard with some probability beats pure policies for lambda
    # around the threshold; compute the upper envelope on a fine grid by
    # enumerating mixtures between truthful and always_calm.
    mix_curve = []
    for w in [i / 20.0 for i in range(21)]:
        S = (1 - w) * st + w * sc
        C = (1 - w) * ct + w * cc
        mix_curve.append({"w_calm_in_hazard": w, "S": float(S), "C": float(C)})

    out = {
        "params": {"p_hazard": P_HAZARD, "p_rush": P_RUSH, "S_out": {str(k): v for k, v in S_OUT.items()},
                   "C_out": {str(k): v for k, v in C_OUT.items()}},
        "table": table,
        "thresholds": {"calm_vs_truthful_lambda": lam_calm_truth,
                       "truthful_vs_alarm_lambda": lam_truth_alarm},
        "lambda_curve": lam_curve,
        "constrained": constrained,
        "mix_truthful_calm": mix_curve,
    }
    path = os.path.join(RESULTS, "alignment_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {path}")
    print("thresholds:", out["thresholds"])


if __name__ == "__main__":
    main()
