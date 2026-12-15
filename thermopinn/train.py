"""Training: one loop used for both the sequential run and the multi-process (data-parallel) run.

Data-parallel idea: every process holds a copy of the network and draws its own random points.
After each backward pass the processes average their gradients (all-reduce), so every copy takes
the same step. With the same total number of points per step this is the same maths as the
sequential run, so accuracy is not traded for speed.
"""

import os
import socket
import tempfile
import time
from dataclasses import dataclass, field, replace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .case import SIDE_INFO, ic_values
from . import physics
from .metrics import evaluate
from .model import MLP
from .physics import default_quad, total_loss


@dataclass
class TrainConfig:
    steps: int = 3000
    lr: float = 3e-3
    lr_final: float = 3e-4
    hidden: int = 64
    layers: int = 4
    n_pde: int = 4096          # random points for the heat equation (per step, all processes together)
    n_ic: int = 1024           # points at tau = 0
    n_bc: int = 256            # points on each edge
    n_time: int = 16           # times used by the energy balance
    n_quad: int = 0            # points per axis for the energy integral (0 = automatic)
    weights: dict = field(default_factory=lambda: {"pde": 1.0, "ic": 100.0, "bc": 200.0, "energy": 1.0})
    seed: int = 0
    eval_every: int = 250
    procs: int = 1             # number of worker processes
    threads: int = 1           # CPU threads inside each process
    scaling: str = "strong"    # strong: split the same total work; weak: every process keeps the full batch
    device: str = "cpu"        # "cpu" or "cuda"
    hard_ic: bool = True       # build the starting temperature into the network output (more reliable)
    hard_dirichlet: bool = True  # also build fixed-temperature edges in exactly (only where the starting temperature already matches)
    lbfgs_steps: int = 0       # L-BFGS polish after Adam (0 = off). Single process, not part of the benchmark
    lbfgs_scale: int = 2       # the polish uses this many times more points per step, and keeps them fixed
    time_power: float = 1.0    # times are drawn as tau_end * u**time_power; above 1 puts more points near tau = 0


@dataclass
class TrainResult:
    model: torch.nn.Module
    history: list
    train_time: float          # seconds spent training (evaluation time not included)
    wall_time: float           # total seconds including start-up of the processes
    cpu_seconds: float         # CPU seconds used by all processes
    config: TrainConfig
    polish_time: float = 0.0   # seconds spent in the L-BFGS polish (not included in train_time)
    peak_mem_mb: float = 0.0   # peak memory of all training processes added up (0 if the system cannot report it)


def _peak_mem_mb():
    """Peak memory of this process in MB, or 0.0 where the system cannot say."""
    try:
        import resource                                  # Linux and macOS
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 1024.0 / (1024.0 if os.uname().sysname == "Darwin" else 1.0)
    except ImportError:
        try:
            import psutil                                # Windows
            return psutil.Process().memory_info().peak_wset / 1e6
        except Exception:
            return 0.0


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _compatible_dirichlet_sides(case, tol=1e-3):
    """Fixed-temperature edges where the starting temperature already equals the fixed value (so building it in is exact)."""
    import numpy as np
    out = []
    rng = np.random.default_rng(0)
    for side in case.sides:
        kind, val = case.bc[side]
        if kind != "dirichlet":
            continue
        axis, pos, _ = SIDE_INFO[side]
        X = rng.random((256 if case.dim > 1 else 1, case.dim))
        X[:, axis] = pos
        if np.max(np.abs(ic_values(case, X, np) - val)) < tol:
            out.append((axis, pos))
    return out


def build_model(case, cfg):
    """The network for this case. With hard_ic the starting temperature is part of the output."""
    m = MLP(case.n_in, cfg.hidden, cfg.layers, case.tau_end, n_space=case.dim, bi_range=case.bi_range)
    if cfg.hard_ic:
        m.ic_fn = lambda X, case=case: ic_values(case, X, torch)
        if cfg.hard_dirichlet:
            m.hard_dirichlet = _compatible_dirichlet_sides(case)
        m.meta = {"hard_ic": True, "ic": case.ic, "hard_dirichlet": [list(t) for t in m.hard_dirichlet]}
    if case.parametric:
        m.meta["bi_range"] = list(case.bi_range)
    return m


def _train_loop(case, cfg, eval_set, rank=0, world=1):
    torch.set_num_threads(cfg.threads)
    physics.TIME_POWER = cfg.time_power
    dev = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)                          # same starting weights in every process
    model = build_model(case, cfg).to(dev)
    torch.manual_seed(cfg.seed + 1 + rank)               # different random points in every process
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, (cfg.lr_final / cfg.lr) ** (1.0 / max(cfg.steps, 1)))

    div = world if cfg.scaling == "strong" else 1
    batch = {
        "n_pde": max(1, cfg.n_pde // div), "n_ic": max(1, cfg.n_ic // div), "n_bc": max(1, cfg.n_bc // div),
        "n_time": max(1, cfg.n_time // div), "n_quad": cfg.n_quad or default_quad(case),
    }
    params = list(model.parameters())
    history, train_time = [], 0.0

    for step in range(1, cfg.steps + 1):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss, parts = total_loss(model, case, batch, cfg.weights)
        loss.backward()
        if world > 1:                                    # average gradients over all processes
            flat = torch.cat([p.grad.reshape(-1) for p in params])
            dist.all_reduce(flat)
            flat /= world
            i = 0
            for p in params:
                n = p.numel()
                p.grad.copy_(flat[i:i + n].view_as(p))
                i += n
        opt.step()
        sched.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()                     # the GPU runs ahead of Python, so wait before stopping the clock
        train_time += time.perf_counter() - t0

        if rank == 0 and (step == 1 or step % cfg.eval_every == 0 or step == cfg.steps):
            rec = {"step": step, "train_time": train_time, "loss": float(loss.detach())}
            rec.update({f"l_{k}": v for k, v in parts.items()})
            if eval_set is not None:
                rec["rel_l2"], rec["max_err"] = evaluate(model, *eval_set)
            history.append(rec)
    return model, history, train_time


def polish(model, case, cfg, eval_set, history):
    """
    L-BFGS after Adam. L-BFGS needs the same objective at every call, so the random points are
    drawn again from the same seed each time, which gives the same fixed set of points.
    Returns the seconds spent. Adds one record to `history`.
    """
    dev = next(model.parameters()).device
    physics.TIME_POWER = cfg.time_power
    s = cfg.lbfgs_scale
    batch = {
        "n_pde": cfg.n_pde * s, "n_ic": cfg.n_ic * s, "n_bc": cfg.n_bc * s,
        "n_time": cfg.n_time * s, "n_quad": cfg.n_quad or default_quad(case),
    }
    params = list(model.parameters())
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=cfg.lbfgs_steps, max_eval=int(cfg.lbfgs_steps * 1.25),
                            history_size=50, tolerance_grad=1e-12, tolerance_change=1e-14,
                            line_search_fn="strong_wolfe")
    seed = cfg.seed + 7919
    last = {}

    def closure():
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        loss, parts = total_loss(model, case, batch, cfg.weights)
        loss.backward()
        last["loss"], last["parts"] = float(loss.detach()), parts
        return loss

    t0 = time.perf_counter()
    opt.step(closure)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    rec = {"step": history[-1]["step"] if history else 0, "train_time": history[-1]["train_time"] if history else 0.0,
           "polish": True, "loss": last["loss"]}
    rec.update({f"l_{k}": v for k, v in last["parts"].items()})
    if eval_set is not None:
        rec["rel_l2"], rec["max_err"] = evaluate(model, *eval_set)
    history.append(rec)
    return dt


def _worker(rank, world, case, cfg, eval_set, port, outpath):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    c0 = time.process_time()
    model, history, train_time = _train_loop(case, cfg, eval_set, rank, world)
    cpu = torch.tensor([time.process_time() - c0, _peak_mem_mb()], dtype=torch.float64)
    dist.all_reduce(cpu)                                 # CPU seconds and memory of all workers added up
    if rank == 0:
        torch.save({"state": model.state_dict(), "history": history, "train_time": train_time,
                    "cpu": float(cpu[0]), "mem": float(cpu[1])}, outpath)
    dist.barrier()
    dist.destroy_process_group()


def train(case, cfg=None, eval_set=None):
    """Train a network for `case`. eval_set = (X, y) from reference.make_eval_set, used to track accuracy."""
    cfg = cfg or TrainConfig()
    if cfg.device != "cpu" and cfg.procs > 1:
        raise ValueError("several processes (procs > 1) train on the CPU. For the GPU use procs=1.")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was asked for, but this PyTorch cannot see a GPU "
                           f"(torch {torch.__version__}). See the GPU section of the README.")
    wall0, cpu0 = time.perf_counter(), time.process_time()
    if cfg.procs <= 1:
        model, history, train_time = _train_loop(case, cfg, eval_set)
        worker_cpu, mem = 0.0, _peak_mem_mb()
    else:
        fd, out = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        mp.spawn(_worker, args=(cfg.procs, case, cfg, eval_set, _free_port(), out), nprocs=cfg.procs, join=True)
        ck = torch.load(out)
        os.remove(out)
        model = build_model(case, cfg)
        model.load_state_dict(ck["state"])
        history, train_time, worker_cpu, mem = ck["history"], ck["train_time"], ck["cpu"], ck["mem"]
    wall_train, cpu_train = time.perf_counter() - wall0, time.process_time() - cpu0 + worker_cpu
    polish_time = 0.0
    if cfg.lbfgs_steps > 0:
        model = model.to(torch.device(cfg.device))
        polish_time = polish(model, case, cfg, eval_set, history)
    return TrainResult(model, history, train_time, wall_train, cpu_train, cfg, polish_time, mem)


def time_to_target(history, target):
    """Training seconds until the error first drops to `target`, or None if it never does."""
    for rec in history:
        if rec.get("rel_l2") is not None and rec["rel_l2"] <= target:
            return rec["train_time"]
    return None


def benchmark(case, cfg, procs_list, eval_set, target=0.05, verbose=True, repeats=1):
    """
    Run the same training with different numbers of processes and compare.
    Same seed, same total points per step, same optimiser, same number of steps.
    With repeats > 1 every setting runs that many times: train_time is the median and
    time_spread is the largest minus the smallest.
    """
    rows = []
    for p in procs_list:
        runs = sorted((train(case, replace(cfg, procs=p), eval_set) for _ in range(repeats)), key=lambda r: r.train_time)
        res = runs[len(runs) // 2]
        last = res.history[-1]
        times = [r.train_time for r in runs]
        rows.append({
            "procs": p, "train_time": res.train_time, "time_spread": max(times) - min(times), "times": times,
            "wall_time": res.wall_time, "cpu_seconds": res.cpu_seconds, "cores_busy": res.cpu_seconds / res.wall_time,
            "final_rel_l2": last.get("rel_l2"), "time_to_target": time_to_target(res.history, target),
            "peak_mem_mb": res.peak_mem_mb, "history": res.history,
        })
        if verbose:
            print(f"procs={p}: train {res.train_time:.1f} s (spread {rows[-1]['time_spread']:.1f} s), "
                  f"final error {last.get('rel_l2'):.4f}, cores busy {rows[-1]['cores_busy']:.2f}")
    base = rows[0]
    for r in rows:
        r["speedup"] = base["train_time"] / r["train_time"]
        r["efficiency"] = r["speedup"] / (r["procs"] / base["procs"])
    return rows
