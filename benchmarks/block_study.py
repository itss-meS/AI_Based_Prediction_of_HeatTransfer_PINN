"""
3D block: train on the cube, compare with the exact formula (block_sine) or finite difference (block_spot).
Run:  python benchmarks/block_study.py block_sine   (or block_spot) [seeds]
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import thermopinn as tp
from thermopinn import metrics, reference as R

SETTINGS = {"block_sine": dict(steps=3000, lbfgs_steps=100),
            "block_spot": dict(steps=2000, lbfgs_steps=2000, time_power=2.0)}
name = sys.argv[1]
seeds = [int(a) for a in sys.argv[2:]] or [1]
case = tp.presets()[name]
ev = R.make_eval_set(R.reference_solution(case, 41, 6), case, stride=2)
out = os.path.join(os.path.dirname(__file__), f"block_study_{name}{os.environ.get('SUFFIX', '')}.json")
results = json.load(open(out)) if os.path.exists(out) else []
for seed in seeds:
    if any(r["seed"] == seed for r in results):
        continue
    cfg = tp.TrainConfig(seed=seed, n_pde=4096, n_time=8, eval_every=3000, **SETTINGS[name])
    res = tp.train(case, cfg, ev)
    results.append({"case": name, "seed": seed, "rel_l2_adam": [h for h in res.history if not h.get("polish")][-1]["rel_l2"],
                    "rel_l2": res.history[-1]["rel_l2"], "max_err": res.history[-1]["max_err"],
                    "gap_total": metrics.energy_balance_integral(res.model, case, K=51)[3],
                    "adam_s": res.train_time, "polish_s": res.polish_time})
    json.dump(results, open(out, "w"), indent=1)
    print(json.dumps(results[-1]), flush=True)
