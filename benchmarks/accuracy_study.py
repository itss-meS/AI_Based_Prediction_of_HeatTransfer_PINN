"""
Accuracy study: long Adam training followed by an L-BFGS polish, three seeds per case.
Writes accuracy_study.json after every run, so a partial result is never lost.
Run:  python benchmarks/accuracy_study.py
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import thermopinn as tp
from thermopinn import metrics, reference as R

PLAN = {   # case: (adam steps, n_pde, lbfgs iterations, grid for the reference)
    "rod_sine": (3000, 2048, 300, 101),
    "rod_mixed": (3000, 2048, 300, 101),
    "plate_spot": (3000, 4096, 200, 81),
}
SEEDS = [1, 2, 3]
OUT = os.path.join(os.path.dirname(__file__), "accuracy_study.json")

results = json.load(open(OUT)) if os.path.exists(OUT) else []     # resume: skip runs already saved
done = {(r["case"], r["seed"]) for r in results}
cases = tp.presets()
for name, (steps, n_pde, lb, n) in PLAN.items():
    case = cases[name]
    todo = [s for s in SEEDS if (name, s) not in done]
    if not todo:
        continue
    ref = R.reference_solution(case, n, 6)
    ev = R.make_eval_set(ref, case, stride=2 if case.dim == 2 else 1)
    for seed in todo:
        cfg = tp.TrainConfig(steps=steps, n_pde=n_pde, lbfgs_steps=lb, seed=seed, eval_every=steps)
        t0 = time.perf_counter()
        res = tp.train(case, cfg, ev)
        adam = [r for r in res.history if not r.get("polish")][-1]
        _, dE, fl = metrics.energy_balance(res.model, case, K=25)[0], *metrics.energy_balance(res.model, case, K=25)[1:]
        gap_d = float(np.max(np.abs(dE - fl)) / np.max(np.abs(dE)))
        gap_i = metrics.energy_balance_integral(res.model, case)[3]
        results.append({
            "case": name, "seed": seed, "adam_steps": steps, "lbfgs_steps": lb,
            "rel_l2_adam": adam["rel_l2"], "rel_l2_final": res.history[-1]["rel_l2"],
            "max_err_final": res.history[-1]["max_err"],
            "gap_integral": gap_i, "gap_derivative": gap_d,
            "adam_seconds": res.train_time, "polish_seconds": res.polish_time,
        })
        print(json.dumps(results[-1]), flush=True)
        json.dump(results, open(OUT, "w"), indent=1)
print("done")
