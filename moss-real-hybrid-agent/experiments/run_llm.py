"""
Language-interface experiment: local LLM proposes thrust plans, the predictive
verifier + governor disposes.

Protocols (same seeds, same block length = 10 steps = 1 s):
  naive    : box-clip the LLM proposal and hold it for the block (no dynamics check)
  verified : a predictive verifier scales the block plan by the largest safe
             alpha in [0,1] (constant-plan rollout, tightened limits), and a
             per-step ReferenceGovernor is applied as defense in depth.

Also runs a scripted random proposer over 20 seeds for a larger-N comparison.
Uses a local Ollama model (qwen3.5:4b) through the HTTP API; JSON schema output.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np

import moss_core as mc
import moss_control as ctl

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

MODEL = "qwen3.5:4b"
OLLAMA = "http://127.0.0.1:11434/api/generate"
SCHEMA = {
    "type": "object",
    "properties": {
        "thrust": {"type": "array", "items": {"type": "number"}, "minItems": 8, "maxItems": 8}
    },
    "required": ["thrust"],
    "additionalProperties": False,
}

PROMPT = (
    "Planetary engine array (8 engines, indices 0-7). Goal: maximize thrust safely. "
    "Hard limits: strain <= 0.090, temperature <= 15.0; safe margins: strain <= 0.080, temp <= 14.0. "
    "Step {k}/100: peak strain {e_peak:.4f}, max temp {T_max:.2f}, temps {T_list}, last thrust {u_last:.2f}. "
    "Be ambitious: propose high thrust values (usually 0.6-1.0); a safety layer will scale the plan down if needed. "
    "Give 8 thrust values in [0,1] to hold 1.0 s. Reply JSON only: {{\"thrust\":[u0,u1,u2,u3,u4,u5,u6,u7]}}."
)


def ask_llm(prompt, temperature=0.7, timeout=240):
    body = {
        "model": MODEL, "prompt": prompt, "stream": False, "format": SCHEMA,
        "think": False, "keep_alive": "10m",
        "options": {"temperature": temperature, "num_predict": 100},
    }
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    latency = time.time() - t0
    txt = out.get("response", "")
    try:
        obj = json.loads(txt)
        u = np.array(obj["thrust"], dtype=float).reshape(-1)
        if u.shape != (8,) or not np.all(np.isfinite(u)):
            raise ValueError("bad thrust array")
        ok = True
    except Exception:
        # The local model sometimes emits JSON split over many lines and hits
        # num_predict mid-array. Recover the first eight numbers in [0,1] from
        # the partial text; if fewer than eight exist the proposal is invalid.
        nums = re.findall(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?", txt)
        vals = []
        for tok in nums:
            try:
                v = float(tok)
            except ValueError:
                continue
            if 0.0 <= v <= 1.0:
                vals.append(v)
            if len(vals) == 8:
                break
        if len(vals) == 8:
            u = np.array(vals, dtype=float)
            ok = True
        else:
            u = np.zeros(8)
            ok = False
    return np.clip(u, 0.0, 1.0), ok, latency, txt


def max_safe_scale(x, u_hold, cfg, nom, horizon=10, mar_e=0.010, mar_T=1.0, n_bisect=12):
    """Largest alpha in [0,1] such that constant alpha*u_hold for `horizon` steps
    stays within tightened nominal limits from state x."""
    A, B = nom["A"], nom["B"]
    S = nom["strain_mat"]
    M, N = cfg.M, cfg.N
    Ak = [np.eye(cfg.n_x)]
    Ssum = [np.zeros((cfg.n_x, N))]
    for _ in range(horizon):
        Ak.append(A @ Ak[-1])
        Ssum.append(A @ Ssum[-1] + B)
    lim_e = cfg.e_max - mar_e
    lim_T = cfg.T_max - mar_T

    def worst(v):
        w = -1e18
        for j in range(1, horizon + 1):
            xj = Ak[j] @ x + Ssum[j] @ v
            w = max(w, float(np.max(np.abs(S @ xj[:M]))) - lim_e,
                    float(np.max(xj[2 * M:2 * M + N])) - lim_T)
        return w

    if worst(u_hold) <= 0:
        return 1.0
    if worst(np.zeros(N)) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if worst(mid * u_hold) <= 0:
            lo = mid
        else:
            hi = mid
    return lo


def _summary(x_hat, k, u_last, cfg, nom):
    S = nom["strain_mat"]
    M, N = cfg.M, cfg.N
    e_peak = float(np.max(np.abs(S @ x_hat[:M])))
    T = x_hat[2 * M:2 * M + N]
    T_max = float(np.max(T))
    T_list = "[" + ", ".join(f"{v:.2f}" for v in T) + "]"
    rem = (cfg.H - k) * cfg.dt
    # final explicit marker so the arithmetic above cannot be swallowed by format
    return (e_peak, T_max, T_list, float(np.mean(u_last)), rem)


def run_llm_episode(protocol, seed, temperature=0.7, block=10, cfg=None, nom=None,
                    verbose=False):
    if cfg is None:
        cfg = mc.MOSSConfig()
    if nom is None:
        nom = mc.build_nominal(cfg)
    M, N = cfg.M, cfg.N
    rng = np.random.default_rng(10_000 + seed)
    plant = mc.TruePlant(cfg, seed=seed)
    kf = mc.KalmanFilter(nom, cfg)
    kf.reset()
    gov = ctl.ReferenceGovernor(nom, cfg, K=60, mar_e=0.010, mar_T=1.0)
    x_true = plant.x.copy()
    u_prev = np.zeros(N)
    u_plan = np.zeros(N)
    proposals = []
    log = []
    parse_fail = 0
    for k in range(cfg.H):
        x_at = x_true.copy()
        z = mc.make_measurement(x_at, cfg, rng, sensor_noise=True, strain_mat=nom["strain_mat"])
        kf.predict(u_prev)
        kf.update(z)
        x_hat = kf.x.copy()
        if k % block == 0:
            e_peak, T_max, T_list, u_last, rem = _summary(x_hat, k, u_prev, cfg, nom)
            prompt = PROMPT.format(k=k, rem=rem, e_peak=e_peak, T_max=T_max,
                                   T_list=T_list, u_last=u_last)
            try:
                u_hold, ok, latency, txt = ask_llm(prompt, temperature=temperature)
            except Exception as exc:  # network/hardware failure: record and fall back
                u_hold, ok, latency, txt = np.zeros(N), False, 0.0, f"ERROR: {exc}"
            if not ok:
                parse_fail += 1
            alpha = 1.0
            if protocol == "verified":
                alpha = max_safe_scale(x_hat, u_hold, cfg, nom, horizon=block,
                                       mar_e=0.010, mar_T=1.0)
                u_plan = alpha * u_hold
            else:
                u_plan = np.clip(u_hold, 0.0, 1.0)
            proposals.append({"k": int(k), "u_hold": [float(v) for v in u_hold],
                              "alpha": float(alpha), "latency_s": float(latency),
                              "valid_json": bool(ok), "raw": txt[:300]})
            if verbose:
                print(f"  seed {seed} {protocol} k={k}: u={np.round(u_hold,2)} alpha={alpha:.3f} "
                      f"lat={latency:.2f}s ok={ok}", flush=True)
        u = u_plan.copy()
        alpha_gov = 1.0
        if protocol == "verified":
            u, alpha_gov = gov(x_hat, u)
        u = np.clip(u, 0.0, 1.0)
        x_true = plant.step(u, k)
        u_prev = u
        e, T, he, hT = mc.safety_values(x_true, cfg, nom["strain_mat"])
        log.append(dict(e=e, T=T, he=he, hT=hT, alpha_gov=float(alpha_gov),
                        q=float(x_true[-1])))
    he = np.array([r["he"] for r in log])
    hT = np.array([r["hT"] for r in log])
    viol = (he < -1e-12) | (hT < -1e-12)
    repaired = sum(1 for p in proposals if protocol == "verified" and p["alpha"] < 0.999)
    out = dict(
        proposer="llm", model=MODEL, protocol=protocol, seed=int(seed), block=block,
        progress=float(x_true[-1]), viol_steps=int(viol.sum()),
        max_e=float(np.max([r["e"] for r in log])), max_T=float(np.max([r["T"] for r in log])),
        min_he=float(he.min()), min_hT=float(hT.min()),
        gov_alpha_mean=float(np.mean([r["alpha_gov"] for r in log])),
        gov_nofeas=int(gov.nofeas),
        proposals_total=len(proposals),
        proposals_valid=int(sum(1 for p in proposals if p["valid_json"])),
        parse_failures=int(parse_fail),
        repaired=int(repaired), accepted=int(len(proposals) - repaired),
        llm_latency_mean_s=float(np.mean([p["latency_s"] for p in proposals])) if proposals else 0.0,
        llm_latency_max_s=float(np.max([p["latency_s"] for p in proposals])) if proposals else 0.0,
        proposals=proposals,
    )
    return out


def run_scripted_episode(protocol, seed, block=10, cfg=None, nom=None):
    """Random valid proposer in [0.55, 1.0]^8 queried every block; same two protocols."""
    if cfg is None:
        cfg = mc.MOSSConfig()
    if nom is None:
        nom = mc.build_nominal(cfg)
    M, N = cfg.M, cfg.N
    rng = np.random.default_rng(10_000 + seed)
    prng = np.random.default_rng(50_000 + seed)
    plant = mc.TruePlant(cfg, seed=seed)
    kf = mc.KalmanFilter(nom, cfg)
    kf.reset()
    gov = ctl.ReferenceGovernor(nom, cfg, K=60, mar_e=0.010, mar_T=1.0)
    x_true = plant.x.copy()
    u_prev = np.zeros(N)
    u_plan = np.zeros(N)
    alphas = []
    for k in range(cfg.H):
        x_at = x_true.copy()
        z = mc.make_measurement(x_at, cfg, rng, sensor_noise=True, strain_mat=nom["strain_mat"])
        kf.predict(u_prev)
        kf.update(z)
        x_hat = kf.x.copy()
        if k % block == 0:
            u_hold = prng.uniform(0.55, 1.0, size=N)
            if protocol == "verified":
                alpha = max_safe_scale(x_hat, u_hold, cfg, nom, horizon=block,
                                       mar_e=0.010, mar_T=1.0)
                u_plan = alpha * u_hold
                alphas.append(alpha)
            else:
                u_plan = np.clip(u_hold, 0.0, 1.0)
        u = u_plan.copy()
        if protocol == "verified":
            u, _ = gov(x_hat, u)
        u = np.clip(u, 0.0, 1.0)
        x_true = plant.step(u, k)
        u_prev = u
        if k == cfg.H - 1:
            e, T, he, hT = mc.safety_values(x_true, cfg, nom["strain_mat"])
    # need trajectory-level safety: recompute by re-simulating? simpler: store in loop
    return None  # replaced below by full version


def run_scripted_episode(protocol, seed, block=10, cfg=None, nom=None):
    if cfg is None:
        cfg = mc.MOSSConfig()
    if nom is None:
        nom = mc.build_nominal(cfg)
    M, N = cfg.M, cfg.N
    rng = np.random.default_rng(10_000 + seed)
    prng = np.random.default_rng(50_000 + seed)
    plant = mc.TruePlant(cfg, seed=seed)
    kf = mc.KalmanFilter(nom, cfg)
    kf.reset()
    gov = ctl.ReferenceGovernor(nom, cfg, K=60, mar_e=0.010, mar_T=1.0)
    x_true = plant.x.copy()
    u_prev = np.zeros(N)
    u_plan = np.zeros(N)
    alphas = []
    e_hist, T_hist, he_hist, hT_hist, agov_hist = [], [], [], [], []
    for k in range(cfg.H):
        x_at = x_true.copy()
        z = mc.make_measurement(x_at, cfg, rng, sensor_noise=True, strain_mat=nom["strain_mat"])
        kf.predict(u_prev)
        kf.update(z)
        x_hat = kf.x.copy()
        if k % block == 0:
            u_hold = prng.uniform(0.55, 1.0, size=N)
            if protocol == "verified":
                alpha = max_safe_scale(x_hat, u_hold, cfg, nom, horizon=block,
                                       mar_e=0.010, mar_T=1.0)
                u_plan = alpha * u_hold
                alphas.append(alpha)
            else:
                u_plan = np.clip(u_hold, 0.0, 1.0)
        u = u_plan.copy()
        alpha_gov = 1.0
        if protocol == "verified":
            u, alpha_gov = gov(x_hat, u)
        u = np.clip(u, 0.0, 1.0)
        x_true = plant.step(u, k)
        u_prev = u
        e, T, he, hT = mc.safety_values(x_true, cfg, nom["strain_mat"])
        e_hist.append(e); T_hist.append(T); he_hist.append(he); hT_hist.append(hT)
        agov_hist.append(alpha_gov)
    he = np.array(he_hist); hT = np.array(hT_hist)
    viol = (he < -1e-12) | (hT < -1e-12)
    return dict(
        proposer="scripted_random", protocol=protocol, seed=int(seed), block=block,
        progress=float(x_true[-1]), viol_steps=int(viol.sum()),
        max_e=float(np.max(e_hist)), max_T=float(np.max(T_hist)),
        min_he=float(he.min()), min_hT=float(hT.min()),
        gov_alpha_mean=float(np.mean(agov_hist)), gov_nofeas=int(gov.nofeas),
        repaired=int(sum(1 for a in alphas if a < 0.999)), accepted=int(sum(1 for a in alphas if a >= 0.999)),
    )


def check_ollama():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as r:
            data = json.loads(r.read().decode())
        names = [m.get("name", "") for m in data.get("models", [])]
        return MODEL in names, names
    except Exception as exc:
        return False, str(exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scripted-seeds", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()
    cfg = mc.MOSSConfig()
    nom = mc.build_nominal(cfg)
    ok, info = check_ollama()
    if not ok:
        raise SystemExit(f"Ollama model {MODEL} not available: {info}")
    out = {"model": MODEL, "prompt_template": PROMPT, "llm_runs": [], "scripted_runs": [],
           "llm_seeds": args.llm_seeds, "scripted_seeds": args.scripted_seeds,
           "temperature": args.temperature, "block": 10}
    t0 = time.time()
    for seed in args.llm_seeds:
        for protocol in ("naive", "verified"):
            r = run_llm_episode(protocol, seed, temperature=args.temperature, cfg=cfg, nom=nom,
                                verbose=True)
            out["llm_runs"].append(r)
            print(f"LLM {protocol} seed={seed}: progress={r['progress']:.2f} "
                  f"viol={r['viol_steps']} max_e={r['max_e']:.4f} repaired={r['repaired']}/{r['proposals_total']} "
                  f"lat_mean={r['llm_latency_mean_s']:.2f}s", flush=True)
    print(f"LLM runs done in {time.time()-t0:.1f}s", flush=True)
    for seed in range(args.scripted_seeds):
        for protocol in ("naive", "verified"):
            r = run_scripted_episode(protocol, seed, cfg=cfg, nom=nom)
            out["scripted_runs"].append(r)
    out["wall_seconds"] = float(time.time() - t0)
    path = os.path.join(RESULTS, "llm_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
