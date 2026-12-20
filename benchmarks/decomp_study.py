"""
One network versus domain decomposition (two slabs along x), same total points per step, Adam only.

Run (from the repo folder):
    python benchmarks/decomp_study.py rod_mixed
    python benchmarks/decomp_study.py plate_spot --steps 3000

Settings: single network, two slab networks trained one after the other in one process, two slab
networks trained in two processes. Output: benchmarks/decomp_study_<case>.json
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def main():
    import thermopinn as tp
    from thermopinn import decomp, reference as R
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default="rod_mixed")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--slabs", type=int, default=2)
    a = ap.parse_args()
    case = tp.presets()[a.case]
    ref = R.reference_solution(case, 81 if case.dim == 2 else 101, 6)
    ev = R.make_eval_set(ref, case, stride=2 if case.dim == 2 else 1)
    cfg = tp.TrainConfig(steps=a.steps, n_pde=4096, eval_every=250, time_power=2.0)
    rows = []
    r = tp.train(case, cfg, ev)
    rows.append({"setting": "single network", "networks": 1, "processes": 1, "train_time": r.train_time,
                 "rel_l2": r.history[-1]["rel_l2"], "peak_mem_mb": r.peak_mem_mb})
    for parallel in (False, True):
        d = decomp.train_decomposed(case, cfg, a.slabs, ev, parallel)
        err = float(((decomp.predict(d, ev[0]) - ev[1].reshape(-1)) ** 2).sum() ** 0.5 / ((ev[1].reshape(-1) ** 2).sum() ** 0.5))
        rows.append({"setting": f"{a.slabs} slab networks, " + (f"{a.slabs} processes" if parallel else "1 process"),
                     "networks": a.slabs, "processes": a.slabs if parallel else 1, "train_time": d.train_time,
                     "rel_l2": err, "rel_l2_during_training": d.history[-1]["rel_l2"], "peak_mem_mb": d.peak_mem_mb,
                     "cores_busy": d.cpu_seconds / d.wall_time})
    for x in rows:
        x["speedup_vs_single"] = rows[0]["train_time"] / x["train_time"]
        print(f"{x['setting']:32s} time {x['train_time']:7.1f} s  speedup {x['speedup_vs_single']:.2f}  error {x['rel_l2']:.4f}  memory {x['peak_mem_mb']:.0f} MB", flush=True)
    json.dump({"case": a.case, "steps": a.steps, "rows": rows}, open(os.path.join(HERE, f"decomp_study_{a.case}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
