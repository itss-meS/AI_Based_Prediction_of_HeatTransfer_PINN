"""The four loss terms: heat equation, starting temperature, edge conditions, energy balance."""

import torch

from .case import SIDE_INFO, ic_values


def _dev(model):
    return next(model.parameters()).device


def _grad(u, X):
    return torch.autograd.grad(u, X, torch.ones_like(u), create_graph=True)[0]


TIME_POWER = 1.0   # 1 = uniform times. Tried 2 (denser near tau=0): no gain over 3 seeds.


def _sample_tau(n, case, dev):
    """Random times in [0, tau_end], denser near the start (tau = tau_end * u**p)."""
    return case.tau_end * torch.rand(n, device=dev) ** TIME_POWER


def _points(n, case, dev, tau=None):
    """n random points (x[, y], tau) inside the plate and time range."""
    X = torch.rand(n, case.dim + 1, device=dev)
    X[:, -1] = _sample_tau(n, case, dev) if tau is None else tau
    return X


def pde_loss(model, case, n):
    """Heat equation:  theta_tau - (theta_xx + theta_yy) = 0 at random points."""
    d = case.dim
    X = _points(n, case, _dev(model)).requires_grad_(True)
    u = model(X)
    g = _grad(u, X)
    lap = 0.0
    for i in range(d):
        lap = lap + _grad(g[:, i:i + 1], X)[:, i:i + 1]
    res = g[:, d:d + 1] - lap
    return (res ** 2).mean()


def ic_loss(model, case, n):
    """Starting temperature at tau = 0."""
    X = _points(n, case, _dev(model), tau=0.0)
    target = ic_values(case, X[:, :case.dim], torch).reshape(-1, 1)
    return ((model(X) - target) ** 2).mean()


def bc_loss(model, case, n):
    """Edge conditions: fixed value, insulated (no slope) or convective (slope = -Bi * theta)."""
    dev, total = _dev(model), 0.0
    for side in case.sides:
        kind, val = case.bc[side]
        axis, pos, sign = SIDE_INFO[side]
        X = _points(n, case, dev)
        X[:, axis] = pos
        if kind == "dirichlet":
            r = model(X) - val
        else:
            X.requires_grad_(True)
            u = model(X)
            un = sign * _grad(u, X)[:, axis:axis + 1]          # slope pointing out of the plate
            r = un if kind == "neumann" else un + case.Bi * u
        total = total + (r ** 2).mean()
    return total / len(case.sides)


def _side_points(case, side, S, dev):
    """S evenly spaced points along one edge (a single point for a rod)."""
    axis, pos, _ = SIDE_INFO[side]
    if case.dim == 1:
        return torch.full((1, 1), pos, device=dev)
    g = (torch.arange(S, device=dev) + 0.5) / S
    pts = torch.zeros(S, 2, device=dev)
    pts[:, axis] = pos
    pts[:, 1 - axis] = g
    return pts


def energy_terms(model, case, taus, G):
    """
    Energy balance at each time in taus (shape K x 1, must require grad):
        d/dtau  integral(theta) dA   =   total slope pointing out through the edges
    Returns (dE, flux), both of length K. They are equal when energy is conserved.
    Insulated edges carry no flux. Convective edges carry -Bi * average theta.
    Fixed-temperature edges use the network's own slope.
    """
    dev, d, K = _dev(model), case.dim, taus.shape[0]
    g = (torch.arange(G, device=dev) + 0.5) / G
    if d == 1:
        grid = g[:, None]
    else:
        gx, gy = torch.meshgrid(g, g, indexing="ij")
        grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    M = grid.shape[0]
    Xi = torch.cat([grid.repeat(K, 1), taus.repeat_interleave(M, 0)], dim=1)
    E = model(Xi).view(K, M).mean(1)                              # stored heat (plate area is 1)
    dE = torch.autograd.grad(E.sum(), taus, create_graph=True)[0].reshape(K)

    flux = torch.zeros(K, device=dev)
    for side in case.sides:
        kind = case.bc[side][0]
        if kind == "neumann":
            continue
        axis, _, sign = SIDE_INFO[side]
        pts = _side_points(case, side, G, dev)
        S = pts.shape[0]
        xs = pts.repeat(K, 1).clone().requires_grad_(True)
        u = model(torch.cat([xs, taus.repeat_interleave(S, 0)], dim=1))
        if kind == "dirichlet":
            du = torch.autograd.grad(u, xs, torch.ones_like(u), create_graph=True)[0]
            flux = flux + sign * du[:, axis].view(K, S).mean(1)
        else:
            flux = flux - case.Bi * u.view(K, S).mean(1)
    return dE, flux


def default_quad(case):
    return 64 if case.dim == 1 else 24


def energy_loss(model, case, K, G):
    taus = _sample_tau(K, case, _dev(model)).reshape(-1, 1).requires_grad_(True)
    dE, flux = energy_terms(model, case, taus, G)
    return ((dE - flux) ** 2).mean()


def total_loss(model, case, batch, weights):
    """batch = dict(n_pde, n_ic, n_bc, n_time, n_quad). Returns (total, parts as floats)."""
    parts = {"pde": pde_loss(model, case, batch["n_pde"])}
    if getattr(model, "ic_fn", None) is None:        # with the starting temperature built in, this term is zero
        parts["ic"] = ic_loss(model, case, batch["n_ic"])
    parts["bc"] = bc_loss(model, case, batch["n_bc"])
    if weights.get("energy", 0.0) > 0:
        parts["energy"] = energy_loss(model, case, batch["n_time"], batch["n_quad"])
    total = sum(weights[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}
