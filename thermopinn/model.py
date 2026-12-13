"""Fully connected tanh network."""

import json
import math

import numpy as np
import torch
from torch import nn


def dirichlet_factor(X, hard, xp):
    """Product over axes: x (side at 0), 1-x (side at 1), or 4x(1-x) when both sides of an axis are built in. Peak value 1."""
    D = 1.0
    for axis in sorted({a for a, _ in hard}):
        c = X[:, axis:axis + 1]
        pos = [p for a, p in hard if a == axis]
        D = D * (4.0 * c * (1.0 - c) if len(pos) == 2 else (c if pos[0] == 0.0 else 1.0 - c))
    return D


class MLP(nn.Module):
    """Input columns: x[, y], tau[, Bi]. Output: theta."""

    def __init__(self, in_dim, hidden=64, layers=4, tau_end=1.0, n_space=None, bi_range=None):
        super().__init__()
        self.in_dim, self.hidden, self.layers, self.tau_end = in_dim, hidden, layers, tau_end
        self.n_space = in_dim - 1 - (bi_range is not None) if n_space is None else n_space
        self.bi_range = bi_range
        self.ic_fn = None
        self.hard_dirichlet = []
        self.meta = {}
        mods = [nn.Linear(in_dim, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            mods += [nn.Linear(hidden, hidden), nn.Tanh()]
        mods.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*mods)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, X):
        s = self.n_space
        cols = [2.0 * X[:, :s] - 1.0, 2.0 * X[:, s:s + 1] / self.tau_end - 1.0]
        if self.bi_range is not None:
            lo, hi = math.log10(self.bi_range[0]), math.log10(self.bi_range[1])
            cols.append(2.0 * (torch.log10(X[:, s + 1:s + 2]) - lo) / (hi - lo) - 1.0)
        out = self.net(torch.cat(cols, dim=1))
        if self.ic_fn is not None:
            D = dirichlet_factor(X, self.hard_dirichlet, torch)
            out = self.ic_fn(X[:, :s]).reshape(-1, 1) + (X[:, s:s + 1] / self.tau_end) * D * out
        return out


def export_weights_json(model, path):
    """Save weights and the output formula as JSON for C++ or JavaScript."""
    layers = [{"W": m.weight.detach().cpu().tolist(), "b": m.bias.detach().cpu().tolist()}
              for m in model.net if isinstance(m, nn.Linear)]
    input_map = "x -> 2x-1, tau -> 2 tau/tau_end - 1"
    if model.bi_range is not None:
        input_map += ", Bi -> 2 (log10 Bi - log10 lo) / (log10 hi - log10 lo) - 1 with [lo, hi] = meta.bi_range"
    spec = {"in_dim": model.in_dim, "n_space": model.n_space, "tau_end": model.tau_end, "activation": "tanh",
            "input_map": input_map, "meta": model.meta,
            "output_map": "theta = ic(x) + tau/tau_end * D(x) * net(z) if meta.hard_ic else net(z); "
                          "D = product over axes in meta.hard_dirichlet [axis, pos]: x_axis (pos 0), 1 - x_axis (pos 1), "
                          "or 4 x_axis (1 - x_axis) when both sides of that axis are listed",
            "layers": layers}
    with open(path, "w") as f:
        json.dump(spec, f)
    return path


def predict_from_json(spec, X, ic_fn=None):
    """numpy forward pass from an exported spec. ic_fn(X_space) gives the starting temperature."""
    X = np.asarray(X, dtype=np.float64)
    s = spec["n_space"]
    cols = [2.0 * X[:, :s] - 1.0, 2.0 * X[:, s:s + 1] / spec["tau_end"] - 1.0]
    rng = spec["meta"].get("bi_range")
    if rng:
        lo, hi = math.log10(rng[0]), math.log10(rng[1])
        cols.append(2.0 * (np.log10(X[:, s + 1:s + 2]) - lo) / (hi - lo) - 1.0)
    z = np.concatenate(cols, axis=1)
    L = spec["layers"]
    for i, layer in enumerate(L):
        z = z @ np.array(layer["W"]).T + np.array(layer["b"])
        if i < len(L) - 1:
            z = np.tanh(z)
    if spec["meta"].get("hard_ic"):
        D = dirichlet_factor(X, spec["meta"].get("hard_dirichlet", []), np)
        z = ic_fn(X[:, :s]).reshape(-1, 1) + (X[:, s:s + 1] / spec["tau_end"]) * D * z
    return z.ravel()
