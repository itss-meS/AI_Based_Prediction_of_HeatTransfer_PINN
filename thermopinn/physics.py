"""Loss terms: heat equation, starting temperature, edge conditions, energy balance."""

import math

import torch

from .case import SIDE_INFO, ic_values

TIME_POWER = 1.0


def _dev(model):
    return next(model.parameters()).device


def _grad(u, X):
    return torch.autograd.grad(u, X, torch.ones_like(u), create_graph=True)[0]


def _sample_tau(n, case, dev):
    return case.tau_end * torch.rand(n, device=dev) ** TIME_POWER


def _sample_bi(n, case, dev):
    lo, hi = math.log10(case.bi_range[0]), math.log10(case.bi_range[1])
    return 10.0 ** (lo + (hi - lo) * torch.rand(n, device=dev))


def _points(n, case, dev, tau=None):
    X = torch.rand(n, case.n_in, device=dev)
    X[:, case.dim] = _sample_tau(n, case, dev) if tau is None else tau
    if case.parametric:
        X[:, case.dim + 1] = _sample_bi(n, case, dev)
    return X


def pde_loss(model, case, n):
    d = case.dim
    X = _points(n, case, _dev(model)).requires_grad_(True)
    u = model(X)
    g = _grad(u, X)
    lap = 0.0
    for i in range(d):
        lap = lap + _grad(g[:, i:i + 1], X)[:, i:i + 1]
    return ((g[:, d:d + 1] - lap) ** 2).mean()


def ic_loss(model, case, n):
    X = _points(n, case, _dev(model), tau=0.0)
    target = ic_values(case, X[:, :case.dim], torch).reshape(-1, 1)
    return ((model(X) - target) ** 2).mean()


def bc_loss(model, case, n):
    """Mean over all edges. Edges built into the network are skipped but still counted in the mean."""
    dev = _dev(model)
    total = torch.zeros((), device=dev)
    hard = {(a, p) for a, p in getattr(model, "hard_dirichlet", [])}
    for side in case.sides:
        kind, val = case.bc[side]
        axis, pos, sign = SIDE_INFO[side]
        if kind == "dirichlet" and (axis, pos) in hard:
            continue
        X = _points(n, case, dev)
        X[:, axis] = pos
        if kind == "dirichlet":
            r = model(X) - val
        else:
            bi = X[:, case.dim + 1:case.dim + 2].detach() if case.parametric else case.Bi
            X.requires_grad_(True)
            u = model(X)
            un = sign * _grad(u, X)[:, axis:axis + 1]
            r = un if kind == "neumann" else un + bi * u
        total = total + (r ** 2).mean()
    return total / len(case.sides)


def _side_points(case, side, S, dev):
    axis, pos, _ = SIDE_INFO[side]
    if case.dim == 1:
        return torch.full((1, 1), pos, device=dev)
    g = (torch.arange(S, device=dev) + 0.5) / S
    free = [a for a in range(case.dim) if a != axis]
    grids = torch.meshgrid(*([g] * len(free)), indexing="ij")
    pts = torch.zeros(g.numel() ** len(free), case.dim, device=dev)
    pts[:, axis] = pos
    for a, gr in zip(free, grids):
        pts[:, a] = gr.reshape(-1)
    return pts


def energy_terms(model, case, taus, G, bis=None):
    """
    Energy balance at the times in taus (K x 1, requires grad):
    d/dtau of the stored heat equals the slope pointing out through the edges.
    bis (K x 1) gives Bi per time for parametric cases (default case.Bi). Returns (dE, flux).
    """
    dev, d, K = _dev(model), case.dim, taus.shape[0]
    if case.parametric:
        bis = torch.full_like(taus, case.Bi).detach() if bis is None else bis.detach()
    g = (torch.arange(G, device=dev) + 0.5) / G
    grid = torch.stack([m.reshape(-1) for m in torch.meshgrid(*([g] * d), indexing="ij")], dim=1)
    M = grid.shape[0]

    def with_bi(cols, rep):
        return torch.cat(cols + ([bis.repeat_interleave(rep, 0)] if case.parametric else []), dim=1)

    Xi = with_bi([grid.repeat(K, 1), taus.repeat_interleave(M, 0)], M)
    E = model(Xi).view(K, M).mean(1)
    dE = torch.autograd.grad(E.sum(), taus, create_graph=True)[0].reshape(K)

    bi_k = bis.view(K) if case.parametric else case.Bi
    flux = torch.zeros(K, device=dev)
    for side in case.sides:
        kind = case.bc[side][0]
        if kind == "neumann":
            continue
        axis, _, sign = SIDE_INFO[side]
        pts = _side_points(case, side, G, dev)
        S = pts.shape[0]
        xs = pts.repeat(K, 1).clone().requires_grad_(True)
        u = model(with_bi([xs, taus.repeat_interleave(S, 0)], S))
        if kind == "dirichlet":
            du = torch.autograd.grad(u, xs, torch.ones_like(u), create_graph=True)[0]
            flux = flux + sign * du[:, axis].view(K, S).mean(1)
        else:
            flux = flux - bi_k * u.view(K, S).mean(1)
    return dE, flux


def default_quad(case):
    return {1: 64, 2: 24, 3: 10}[case.dim]


def energy_loss(model, case, K, G):
    dev = _dev(model)
    taus = _sample_tau(K, case, dev).reshape(-1, 1).requires_grad_(True)
    bis = _sample_bi(K, case, dev).reshape(-1, 1) if case.parametric else None
    dE, flux = energy_terms(model, case, taus, G, bis)
    return ((dE - flux) ** 2).mean()


def total_loss(model, case, batch, weights):
    parts = {"pde": pde_loss(model, case, batch["n_pde"])}
    if getattr(model, "ic_fn", None) is None:
        parts["ic"] = ic_loss(model, case, batch["n_ic"])
    parts["bc"] = bc_loss(model, case, batch["n_bc"])
    if weights.get("energy", 0.0) > 0:
        parts["energy"] = energy_loss(model, case, batch["n_time"], batch["n_quad"])
    total = sum(weights[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}
