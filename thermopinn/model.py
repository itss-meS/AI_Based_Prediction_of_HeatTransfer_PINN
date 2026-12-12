"""The neural network: a plain fully connected network with tanh activations."""

import json

import torch
from torch import nn


class MLP(nn.Module):
    """Input columns are (x[, y], tau) in scaled units. Output is theta."""

    def __init__(self, in_dim, hidden=64, layers=4, tau_end=1.0):
        super().__init__()
        self.in_dim, self.hidden, self.layers, self.tau_end = in_dim, hidden, layers, tau_end
        self.ic_fn = None      # if set, the starting temperature is built into the output (see forward)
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
        # move every input to the range -1..1 (derivatives stay exact because this is differentiable)
        z = torch.cat([2.0 * X[:, :-1] - 1.0, 2.0 * X[:, -1:] / self.tau_end - 1.0], dim=1)
        out = self.net(z)
        if self.ic_fn is not None:
            # theta = starting temperature + (tau / tau_end) * network, so tau = 0 is exact by construction
            out = self.ic_fn(X[:, :-1]).reshape(-1, 1) + (X[:, -1:] / self.tau_end) * out
        return out


def export_weights_json(model, path):
    """Save the weights as plain JSON so C++ or JavaScript can run the network later."""
    layers = []
    for m in model.net:
        if isinstance(m, nn.Linear):
            layers.append({"W": m.weight.detach().cpu().tolist(), "b": m.bias.detach().cpu().tolist()})
    spec = {"in_dim": model.in_dim, "tau_end": model.tau_end, "activation": "tanh",
            "input_map": "x -> 2x-1, tau -> 2 tau/tau_end - 1", "meta": model.meta,
            "output_map": "theta = ic(x) + tau/tau_end * net(...)  if meta.hard_ic else net(...)", "layers": layers}
    with open(path, "w") as f:
        json.dump(spec, f)
    return path
