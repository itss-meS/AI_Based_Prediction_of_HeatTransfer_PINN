"""
Early-time sampling on the mixed-edge rod, three seeds per setting.
Run:  python benchmarks/early_time_rod.py 1.0   (then 2.0)
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import thermopinn as tp
from thermopinn import metrics, reference as R

power = float(sys.argv[1])
case = tp.presets()["rod_mixed"]
ev = R.make_eval_set(R.reference_solution(case, 101, 6), case)
out = os.path.join(os.path.dirname(__file__), f"early_time_rod_{power:g}.json")
results = json.load(open(out)) if os.path.exists(out) else []
for seed in (1, 2, 3):
    if any(r["seed"] == seed for r in results):
        continue
    cfg = tp.TrainConfig(steps=3000, n_pde=2048, lbfgs_steps=300, seed=seed, eval_every=3000, time_power=power)
    res = tp.train(case, cfg, ev)
    _, dE, fl = metrics.energy_balance(res.model, case, K=25)
    results.append({"time_power": power, "seed": seed, "rel_l2": res.history[-1]["rel_l2"],
                    "gap_total": metrics.energy_balance_integral(res.model, case)[3],
                    "gap_rate": float(np.max(np.abs(dE - fl)) / np.max(np.abs(dE))),
                    "stored_rate_tau0": float(dE[0]), "flux_tau0": float(fl[0])})
    json.dump(results, open(out, "w"), indent=1)
    print(json.dumps(results[-1]), flush=True)
