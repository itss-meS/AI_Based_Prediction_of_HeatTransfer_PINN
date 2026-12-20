"""
Sequential vs parallel training, both trained to convergence on the same case.

Run (from the repo folder):
    python benchmarks/parallel_benchmark.py plate_spot --workers 2
    python benchmarks/parallel_benchmark.py plate_spot --workers 4 --repeats 3

Every run is a fresh process, so the memory figures are clean. Rules: same seed, same total
points per step, same optimiser, same number of steps. Time is the Adam training time only.
Results are saved after each run, so a stopped job resumes where it was.
workers = processes x threads. Weak scaling: every process keeps the full batch, so the work grows with the workers;
its speedup is the scaled speedup (workers x T1 / Tp) and its efficiency is T1 / Tp.
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def one_run(case_name, procs, threads, scaling, steps):
    import thermopinn as tp
    from thermopinn import reference as R
    case = tp.presets()[case_name]
    ref = R.reference_solution(case, 81 if case.dim == 2 else 101, 6)
    ev = R.make_eval_set(ref, case, stride=2 if case.dim == 2 else 1)
    cfg = tp.TrainConfig(steps=steps, n_pde=4096, eval_every=250, time_power=2.0,
                         procs=procs, threads=threads, scaling=scaling)
    r = tp.train(case, cfg, ev)
    return {"train_time": r.train_time, "wall_time": r.wall_time, "cpu_seconds": r.cpu_seconds,
            "cores_busy": r.cpu_seconds / r.wall_time, "peak_mem_mb": r.peak_mem_mb,
            "final_rel_l2": r.history[-1]["rel_l2"],
            "history": [{"step": h["step"], "train_time": h["train_time"], "rel_l2": h.get("rel_l2")} for h in r.history]}


def settings(workers, cores, weak):
    out = [("sequential, 1 thread", 1, 1, "strong"),
           (f"sequential, {cores} threads", 1, cores, "strong"),
           (f"data-parallel, {workers} processes (same total work)", workers, 1, "strong")]
    if weak:
        out.append((f"data-parallel, {workers} processes (each keeps the full batch)", workers, 1, "weak"))
    return out


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def time_to(history, target):
    for h in history:
        if h["rel_l2"] is not None and h["rel_l2"] <= target:
            return h["train_time"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default="plate_spot")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--weak", action="store_true", help="also run the weak-scaling setting (one repeat)")
    ap.add_argument("--one", nargs=3, metavar=("PROCS", "THREADS", "SCALING"), help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.one:
        print("RESULT " + json.dumps(one_run(a.case, int(a.one[0]), int(a.one[1]), a.one[2], a.steps)))
        return

    cores = os.cpu_count() or 1
    path = os.path.join(HERE, f"parallel_benchmark_{a.case}.json")
    runs = json.load(open(path))["runs"] if os.path.exists(path) else []
    done = {(r["setting"], r["repeat"]) for r in runs}
    for name, procs, threads, scaling in settings(a.workers, cores, a.weak):
        for k in range(1 if scaling == "weak" else a.repeats):
            if (name, k) in done:
                continue
            print(f"running: {name}, repeat {k + 1}", flush=True)
            cmd = [sys.executable, os.path.abspath(__file__), a.case, "--steps", str(a.steps), "--one", str(procs), str(threads), scaling]
            out = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(HERE))
            line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                sys.exit("run failed:\n" + out.stderr[-1500:])
            r = json.loads(line[0][7:])
            r.update({"setting": name, "repeat": k, "procs": procs, "threads": threads, "scaling": scaling})
            runs.append(r)
            print(f"  train {r['train_time']:.1f} s, error {r['final_rel_l2']:.4f}, cores busy {r['cores_busy']:.2f}, memory {r['peak_mem_mb']:.0f} MB", flush=True)
            json.dump({"case": a.case, "cores": cores, "steps": a.steps, "runs": runs}, open(path, "w"))

    names = []
    for r in runs:
        if r["setting"] not in names:
            names.append(r["setting"])
    base = [r for r in runs if r["setting"] == names[0]]
    base_time, base_err = median([r["train_time"] for r in base]), median([r["final_rel_l2"] for r in base])
    target = 1.1 * base_err
    base_tt = median([time_to(r["history"], target) or r["train_time"] for r in base])
    rows = []
    for n in names:
        rs = [r for r in runs if r["setting"] == n]
        t = median([r["train_time"] for r in rs])
        tt = median([time_to(r["history"], target) or float("nan") for r in rs])
        workers = rs[0]["procs"] * rs[0]["threads"]
        weak = rs[0]["scaling"] == "weak"
        rows.append({"setting": n, "workers": workers, "device": "cpu", "repeats": len(rs), "time_s": t,
                     "spread_s": max(r["train_time"] for r in rs) - min(r["train_time"] for r in rs),
                     "speedup": base_time / t * (workers if weak else 1), "efficiency": base_time / t / (1 if weak else workers),
                     "cores_busy": median([r["cores_busy"] for r in rs]), "peak_mem_mb": median([r["peak_mem_mb"] for r in rs]),
                     "final_rel_l2": median([r["final_rel_l2"] for r in rs]),
                     "time_to_target_s": tt, "speedup_to_target": base_tt / tt if tt == tt else float("nan")})
    json.dump({"case": a.case, "cores": cores, "steps": a.steps, "target_rel_l2": target, "runs": runs, "summary": rows}, open(path, "w"))
    csv = os.path.join(HERE, f"parallel_benchmark_{a.case}.csv")
    cols = list(rows[0])
    with open(csv, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c]).replace(",", ";") for c in cols) + "\n")
    print(f"\ntarget error (1.1 x sequential final): {target:.4f}")
    print(f"{'setting':58s} {'time s':>8s} {'speedup':>8s} {'effic.':>7s} {'busy':>5s} {'MB':>6s} {'error':>8s} {'to target':>10s}")
    for r in rows:
        print(f"{r['setting']:58s} {r['time_s']:8.1f} {r['speedup']:8.2f} {r['efficiency']:7.2f} {r['cores_busy']:5.2f} "
              f"{r['peak_mem_mb']:6.0f} {r['final_rel_l2']:8.4f} {r['time_to_target_s']:10.1f}")
    print("saved", csv)


if __name__ == "__main__":
    main()
