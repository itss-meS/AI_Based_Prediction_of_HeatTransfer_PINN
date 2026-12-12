"""A Case describes one heat-conduction test problem in scaled form."""

import math
from dataclasses import dataclass

# For each side: (axis index, wall position, outward direction)
SIDE_INFO = {
    "left":   (0, 0.0, -1.0),
    "right":  (0, 1.0, +1.0),
    "bottom": (1, 0.0, -1.0),
    "top":    (1, 1.0, +1.0),
}
KINDS = ("dirichlet", "neumann", "robin")


@dataclass
class Case:
    """
    dim      1 (rod) or 2 (plate)
    bc       {side: (kind, value)}
             kind = "dirichlet" (fixed theta = value), "neumann" (insulated), "robin" (convective)
             Robin means  d(theta)/dn = -Bi * theta  (ambient is theta = 0)
    ic       {"type": "sine" | "gaussian" | "zero", ...}
    tau_end  last scaled time
    Bi       Biot number  h*L/k  (used by every convective side)
    """
    name: str
    dim: int
    bc: dict
    ic: dict
    tau_end: float = 0.1
    Bi: float = 5.0
    description: str = ""

    @property
    def sides(self):
        return ("left", "right") if self.dim == 1 else ("left", "right", "bottom", "top")

    def check(self):
        assert self.dim in (1, 2), "dim must be 1 or 2"
        for s in self.sides:
            assert s in self.bc, f"missing boundary condition for {s}"
            assert self.bc[s][0] in KINDS, f"unknown kind for {s}: {self.bc[s][0]}"
        return self


def ic_values(case, X, xp):
    """Starting temperature at points X (columns are x[, y]). xp is numpy or torch."""
    kind = case.ic["type"]
    d = case.dim
    if kind == "sine":
        out = 1.0
        for i in range(d):
            out = out * xp.sin(math.pi * X[:, i])
        return out
    if kind == "gaussian":
        c, s, a = case.ic["center"], case.ic["sigma"], case.ic.get("amp", 1.0)
        r2 = 0.0
        for i in range(d):
            r2 = r2 + (X[:, i] - c[i]) ** 2
        return a * xp.exp(-r2 / (2.0 * s * s))
    if kind == "zero":
        return X[:, 0] * 0.0
    raise ValueError(f"unknown initial condition {kind}")


def presets():
    """Three ready-made test problems, from easiest to most general."""
    cases = [
        Case(
            name="rod_sine", dim=1,
            bc={"left": ("dirichlet", 0.0), "right": ("dirichlet", 0.0)},
            ic={"type": "sine"}, tau_end=0.2,
            description="Rod, both ends held at ambient, sine starting profile. Exact answer: exp(-pi^2 tau) sin(pi x).",
        ),
        Case(
            name="rod_mixed", dim=1,
            bc={"left": ("neumann", 0.0), "right": ("robin", 0.0)},
            ic={"type": "gaussian", "center": [0.4], "sigma": 0.1, "amp": 1.0},
            tau_end=0.1, Bi=5.0,
            description="Rod, left end insulated, right end cooled by air, hot spot inside.",
        ),
        Case(
            name="plate_spot", dim=2,
            bc={"left": ("dirichlet", 0.0), "right": ("robin", 0.0),
                "bottom": ("neumann", 0.0), "top": ("neumann", 0.0)},
            ic={"type": "gaussian", "center": [0.5, 0.5], "sigma": 0.12, "amp": 1.0},
            tau_end=0.06, Bi=5.0,
            description="Plate with a hot spot in the middle: left edge fixed cold, right edge cooled by air, top and bottom insulated.",
        ),
    ]
    return {c.name: c.check() for c in cases}
