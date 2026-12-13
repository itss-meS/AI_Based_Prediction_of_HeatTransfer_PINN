"""
Plate comparison, three seeds per row, same settings in every row.
Run:  python benchmarks/corrections_study.py original hard_edge hard_edge_early
Writes corrections_study.json after every run and skips runs already saved.
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import thermopinn as tp
from thermopinn import metrics, reference as R

ROWS = {
    "original": dict(hard_dirichlet=False, time_power=1.0),
    "hard_edge": dict(hard_dirichlet=True, time_power=1.0),
    "hard_edge_early": dict(hard_dirichlet=True, time_power=2.0),
}
SEEDS = [1, 2, 3]
OUT = os.path.join(os.path.dirname(__file__), "corrections_study_" + "_".join(sys.argv[1:]) + ".json")


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else []


def main(rows):
    case = tp.presets()["plate_spot"]
    ev = R.make_eval_set(R.reference_solution(case, 81, 6), case, stride=2)
    for row in rows:
        for seed in SEEDS:
            if (row, seed) in {(r["row"], r["seed"]) for r in load()}:
                continue
            cfg = tp.TrainConfig(steps=3000, n_pde=4096, lbfgs_steps=200, seed=seed, eval_every=3000, **ROWS[row])
            res = tp.train(case, cfg, ev)
            _, dE, fl = metrics.energy_balance(res.model, case, K=25)
            rec = {"row": row, "seed": seed, "rel_l2": res.history[-1]["rel_l2"],
                   "gap_total": metrics.energy_balance_integral(res.model, case)[3],
                   "gap_rate": float(np.max(np.abs(dE - fl)) / np.max(np.abs(dE))),
                   "gap_rate_tau0": float(abs(dE[0] - fl[0])), "train_s": res.train_time + res.polish_time}
            data = load()
            data.append(rec)
            json.dump(data, open(OUT, "w"), indent=1)
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
