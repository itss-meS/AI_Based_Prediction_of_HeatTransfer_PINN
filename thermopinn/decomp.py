"""
Domain decomposition: the body is cut into slabs along x, one network per slab.

Each network is trained on its own slab (heat equation and the outer edges). At every cut the two
neighbours are pulled together: same temperature, same heat flux, same equation residual (XPINN
interface conditions). Each network sees its neighbour's interface values as fixed numbers that are
exchanged once per step, so the slabs can be trained in separate processes.
"""

import os
import tempfile
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .case import SIDE_INFO, ic_values
from .model import MLP, dirichlet_factor
from .physics import _grad
from .train import _compatible_dirichlet_sides, _free_port, _peak_mem_mb

W_IF = (100.0, 100.0, 1.0)     # weights of: temperature, heat flux, equation residual at the cuts
N_IF = 256                     # points per cut


class SubNet(MLP):
    def __init__(self, case, a, b, hard, cfg):
        super().__init__(case.dim + 1, cfg.hidden, cfg.layers, case.tau_end, n_space=case.dim)
        self.case, self.a, self.b = case, a, b
        self.left = a == 0.0 and (0, 0.0) in hard
        self.right = b == 1.0 and (0, 1.0) in hard
        self.other = [h for h in hard if h[0] != 0]

    def forward(self, X):
        d = self.case.dim
        out = super().forward(X)
        s = (X[:, :1] - self.a) / (self.b - self.a)
        D = 4.0 * s * (1.0 - s) if self.left and self.right else s if self.left else 1.0 - s if self.right else 1.0
        if self.other:
            D = D * dirichlet_factor(X, self.other, torch)
        ic = ic_values(self.case, X[:, :d], torch).reshape(-1, 1)
        return ic + X[:, d:d + 1] / self.case.tau_end * D * out


def _pts(n, case, a, b, power, gen=None):
    X = torch.rand(n, case.dim + 1, generator=gen)
    X[:, 0] = a + (b - a) * X[:, 0]
    X[:, -1] = case.tau_end * X[:, -1] ** power
    return X


def _derivs(sub, X):
    d = sub.case.dim
    X = X.requires_grad_(True)
    u = sub(X)
    g = _grad(u, X)
    lap = sum(_grad(g[:, i:i + 1], X)[:, i:i + 1] for i in range(d))
    return u, g, g[:, d:d + 1] - lap


def _edge_loss(sub, case, hard, n, power):
    a, b = sub.a, sub.b
    total = torch.zeros(())
    for side in case.sides:
        kind, val = case.bc[side]
        axis, pos, sign = SIDE_INFO[side]
        if axis == 0 and not ((pos == 0.0 and a == 0.0) or (pos == 1.0 and b == 1.0)):
            continue
        if kind == "dirichlet" and (axis, pos) in hard:
            continue
        X = _pts(n, case, a, b, power)
        X[:, axis] = pos
        if kind == "dirichlet":
            r = sub(X) - val
        else:
            X.requires_grad_(True)
            u = sub(X)
            un = sign * _grad(u, X)[:, axis:axis + 1]
            r = un if kind == "neumann" else un + case.Bi * u
        total = total + (r ** 2).mean()
    return total / len(case.sides)


def _loop(case, cfg, n_sub, owned, ev, parallel):
    torch.set_num_threads(cfg.threads)
    hard = _compatible_dirichlet_sides(case) if cfg.hard_dirichlet else []
    edges = [i / n_sub for i in range(n_sub + 1)]
    torch.manual_seed(cfg.seed)
    subs = {i: SubNet(case, edges[i], edges[i + 1], hard, cfg) for i in range(n_sub)}
    subs = {i: subs[i] for i in owned}
    opt = torch.optim.Adam([p for s in subs.values() for p in s.parameters()], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, (cfg.lr_final / cfg.lr) ** (1.0 / max(cfg.steps, 1)))
    torch.manual_seed(cfg.seed + 1 + min(owned))
    n_pde = max(1, cfg.n_pde // n_sub)
    if ev is not None:
        Xe, ye = torch.as_tensor(ev[0], dtype=torch.float32), torch.as_tensor(ev[1], dtype=torch.float32).reshape(-1)
        cell = torch.clamp((Xe[:, 0] * n_sub).long(), max=n_sub - 1)
    history, train_time = [], 0.0
    for step in range(1, cfg.steps + 1):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        V = torch.zeros(n_sub, 2, N_IF, 3)
        live, loss = {}, torch.zeros(())
        for i, sub in subs.items():
            _, _, r = _derivs(sub, _pts(n_pde, case, sub.a, sub.b, cfg.time_power))
            loss = loss + (r ** 2).mean() + cfg.weights["bc"] * _edge_loss(sub, case, hard, cfg.n_bc, cfg.time_power)
            for side in (0, 1):
                if (side == 0 and i == 0) or (side == 1 and i == n_sub - 1):
                    continue
                cut = i + side
                gen = torch.Generator().manual_seed(cfg.seed * 100003 + step * 17 + cut)
                P = _pts(N_IF, case, 0.0, 1.0, cfg.time_power, gen)
                P[:, 0] = edges[cut]
                u, g, r = _derivs(sub, P)
                live[(i, side)] = torch.cat([u, g[:, :1], r], 1)
                V[i, side] = live[(i, side)].detach()
        if parallel:
            dist.all_reduce(V)
        for (i, side), own in live.items():
            nb = V[i - 1, 1] if side == 0 else V[i + 1, 0]
            diff = own - 0.5 * (own.detach() + nb)
            loss = loss + sum(w * (diff[:, k] ** 2).mean() for k, w in enumerate(W_IF))
        loss.backward()
        opt.step()
        sched.step()
        train_time += time.perf_counter() - t0
        if ev is not None and (step == 1 or step % cfg.eval_every == 0 or step == cfg.steps):
            num, den = torch.zeros(()), torch.zeros(())
            with torch.no_grad():
                for i, sub in subs.items():
                    m = cell == i
                    num = num + ((sub(Xe[m]).reshape(-1) - ye[m]) ** 2).sum()
                    den = den + (ye[m] ** 2).sum()
            if parallel:
                pair = torch.stack([num, den])
                dist.all_reduce(pair)
                num, den = pair
            history.append({"step": step, "train_time": train_time, "rel_l2": float(torch.sqrt(num / den))})
    return subs, history, train_time


def _worker(rank, n_sub, case, cfg, ev, port, out):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=n_sub)
    c0 = time.process_time()
    subs, history, train_time = _loop(case, cfg, n_sub, [rank], ev, True)
    cm = torch.tensor([time.process_time() - c0, _peak_mem_mb()], dtype=torch.float64)
    dist.all_reduce(cm)
    torch.save({"state": subs[rank].state_dict(), "history": history, "train_time": train_time,
                "cpu": float(cm[0]), "mem": float(cm[1])}, f"{out}.{rank}")
    dist.barrier()
    dist.destroy_process_group()


@dataclass
class DDResult:
    subs: list
    history: list
    train_time: float
    wall_time: float
    cpu_seconds: float
    peak_mem_mb: float


def train_decomposed(case, cfg, n_sub=2, eval_set=None, parallel=False):
    """Train one network per slab. parallel=True uses one process per slab. Same maths either way."""
    hard = _compatible_dirichlet_sides(case) if cfg.hard_dirichlet else []
    edges = [i / n_sub for i in range(n_sub + 1)]
    wall0, cpu0 = time.perf_counter(), time.process_time()
    if not parallel:
        subs, history, train_time = _loop(case, cfg, n_sub, list(range(n_sub)), eval_set, False)
        cpu, mem = time.process_time() - cpu0, _peak_mem_mb()
        out = [subs[i] for i in range(n_sub)]
    else:
        fd, base = tempfile.mkstemp()
        os.close(fd)
        mp.spawn(_worker, args=(n_sub, case, cfg, eval_set, _free_port(), base), nprocs=n_sub, join=True)
        ck = [torch.load(f"{base}.{r}") for r in range(n_sub)]
        for r in range(n_sub):
            os.remove(f"{base}.{r}")
        os.remove(base)
        out = []
        for r in range(n_sub):
            s = SubNet(case, edges[r], edges[r + 1], hard, cfg)
            s.load_state_dict(ck[r]["state"])
            out.append(s)
        history, train_time, cpu, mem = ck[0]["history"], ck[0]["train_time"], ck[0]["cpu"], ck[0]["mem"]
    return DDResult(out, history, train_time, time.perf_counter() - wall0, cpu, mem)


def predict(res, X):
    """Stitched prediction at points X (columns x..., tau). Each point is answered by the network of its slab."""
    n = len(res.subs)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    cell = torch.clamp((Xt[:, 0] * n).long(), max=n - 1)
    out = torch.zeros(len(Xt))
    with torch.no_grad():
        for i, sub in enumerate(res.subs):
            m = cell == i
            if m.any():
                out[m] = sub(Xt[m]).reshape(-1)
    return out.numpy()
