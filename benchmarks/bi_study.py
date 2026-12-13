"""
Biot-number input: one network trained for Bi from 0.01 to 10, checked against finite difference at several Bi.
Run:  python benchmarks/bi_study.py rod_mixed_bi   (or plate_spot_bi)
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import thermopinn as tp
from thermopinn import metrics, reference as R

PLAN = {"rod_mixed_bi": dict(steps=4000, n_pde=4096, lb=300, n=101, stride=1),
        "plate_spot_bi": dict(steps=4000, n_pde=8192, lb=200, n=81, stride=2)}
BIS = [0.0125, 0.1, 1.0, 3.6, 10.0]
name = sys.argv[1]
seeds = [int(a) for a in sys.argv[2:]] or [1]
P = PLAN[name]
case = tp.presets()[name]
X, y, groups = R.make_eval_set_bi(case, BIS, n=P["n"], stride=P["stride"])
out = os.path.join(os.path.dirname(__file__), f"bi_study_{name}.json")
results = json.load(open(out)) if os.path.exists(out) else []
for seed in seeds:
    if any(r["seed"] == seed for r in results):
        continue
    cfg = tp.TrainConfig(steps=P["steps"], n_pde=P["n_pde"], lbfgs_steps=P["lb"], seed=seed, eval_every=P["steps"])
    res = tp.train(case, cfg, (X, y))
    err = metrics.evaluate_by_bi(res.model, X, y, groups)
    eb = {bi: metrics.energy_balance_integral(res.model, case, bi=bi) for bi in BIS}
    gaps = {bi: v[3] for bi, v in eb.items()}
    stored = {bi: float(np.max(np.abs(v[1]))) for bi, v in eb.items()}
    abs_gap = {bi: float(np.max(np.abs(v[1] - v[2]))) for bi, v in eb.items()}
    rec = {"case": name, "seed": seed, "rel_l2_all": res.history[-1]["rel_l2"],
           "rel_l2_by_bi": {str(k): v for k, v in err.items()}, "gap_by_bi": {str(k): v for k, v in gaps.items()},
           "stored_change_by_bi": {str(k): v for k, v in stored.items()}, "abs_gap_by_bi": {str(k): v for k, v in abs_gap.items()},
           "train_s": res.train_time + res.polish_time}
    results.append(rec)
    json.dump(results, open(out, "w"), indent=1)
    print(json.dumps(rec), flush=True)
