"""Error measures and energy-balance check."""

import numpy as np
import torch

from .physics import default_quad, energy_terms


def predict(model, X, batch=100000):
    """Network output at points X (numpy array) as a flat numpy array."""
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=dev)).cpu().numpy().ravel())
    return np.concatenate(out)


def rel_l2(pred, ref):
    """Relative error: size of the difference divided by size of the reference (0.01 = 1 percent)."""
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def evaluate(model, X, y):
    pred = predict(model, X)
    return rel_l2(pred, y), float(np.max(np.abs(pred - y)))


def _with_bi(X, case, bi):
    if not case.parametric:
        return X
    return np.concatenate([X, np.full((len(X), 1), case.Bi if bi is None else bi)], axis=1)


def evaluate_by_bi(model, X, y, groups):
    """Relative error for each Biot number. groups = [(bi, slice), ...] from reference.make_eval_set_bi."""
    pred = predict(model, X)
    return {bi: rel_l2(pred[sl], y[sl]) for bi, sl in groups}


def predict_field(model, case, ref, bi=None):
    """Network answer on the same grid and times as a reference solution (same shape as ref['theta'])."""
    x, taus = ref["x"], ref["tau"]
    if case.dim == 1:
        TT, XX = np.meshgrid(taus, x, indexing="ij")
        X = np.stack([XX.ravel(), TT.ravel()], axis=1)
    else:
        TT, YY, XX = np.meshgrid(taus, x, x, indexing="ij")
        X = np.stack([XX.ravel(), YY.ravel(), TT.ravel()], axis=1)
    return predict(model, _with_bi(X, case, bi).astype(np.float32)).reshape(ref["theta"].shape)


def energy_balance_integral(model, case, K=101, bi=None):
    """
    Integral form of the energy check. Compares the heat stored since the start,
    E(tau) - E(0), with the heat that has left through the edges, the running integral of the flux.
    Returns (tau, stored_change, outflow, gap) with gap = largest difference / largest stored change.
    Smoother than the derivative form, which is dominated by the first instant after the start.
    """
    dev = next(model.parameters()).device
    G = default_quad(case)
    g = (torch.arange(G, device=dev) + 0.5) / G
    if case.dim == 1:
        grid = g[:, None]
    else:
        gx, gy = torch.meshgrid(g, g, indexing="ij")
        grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    M = grid.shape[0]
    with torch.enable_grad():
        taus = torch.linspace(0.0, case.tau_end, K, device=dev).reshape(-1, 1).requires_grad_(True)
        bis = torch.full_like(taus, case.Bi if bi is None else bi).detach()
        _, flux = energy_terms(model, case, taus, G, bis)
    with torch.no_grad():
        t = taus.detach()
        cols = [grid.repeat(K, 1), t.repeat_interleave(M, 0)]
        if case.parametric:
            cols.append(bis.repeat_interleave(M, 0))
        Xi = torch.cat(cols, dim=1)
        E = model(Xi).view(K, M).mean(1)
    t = t.cpu().numpy().ravel()
    flux = flux.detach().cpu().numpy()
    dE = (E - E[0]).cpu().numpy()
    out = np.concatenate([[0.0], np.cumsum(0.5 * (flux[1:] + flux[:-1]) * np.diff(t))])
    gap = float(np.max(np.abs(dE - out)) / np.max(np.abs(dE)))
    return t, dE, out, gap


def energy_balance(model, case, K=25, bi=None):
    """Rate of change of stored heat and heat flow out through the edges at K times. They should match."""
    dev = next(model.parameters()).device
    with torch.enable_grad():
        taus = torch.linspace(0.0, case.tau_end, K, device=dev).reshape(-1, 1).requires_grad_(True)
        bis = torch.full_like(taus, case.Bi if bi is None else bi).detach()
        dE, flux = energy_terms(model, case, taus, default_quad(case), bis)
    return taus.detach().cpu().numpy().ravel(), dE.detach().cpu().numpy(), flux.detach().cpu().numpy()
