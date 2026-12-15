"""A Case describes one heat-conduction test problem in scaled form."""

import math
from dataclasses import dataclass

# For each side: (axis index, wall position, outward direction)
SIDE_INFO = {
    "left":   (0, 0.0, -1.0),
    "right":  (0, 1.0, +1.0),
    "bottom": (1, 0.0, -1.0),
    "top":    (1, 1.0, +1.0),
    "front":  (2, 0.0, -1.0),
    "back":   (2, 1.0, +1.0),
}
KINDS = ("dirichlet", "neumann", "robin")


@dataclass
class Case:
    """
    dim      1 (rod), 2 (plate) or 3 (block)
    bc       {side: (kind, value)}
             kind = "dirichlet" (fixed theta = value), "neumann" (insulated), "robin" (convective)
             Robin means  d(theta)/dn = -Bi * theta  (ambient is theta = 0)
    ic       {"type": "sine" | "gaussian" | "zero", ...}
    tau_end  last scaled time
    Bi       Biot number  h*L/k  (used by every convective side)
    bi_range (low, high): the network also takes Bi as an input, sampled log-uniformly in this range
    """
    name: str
    dim: int
    bc: dict
    ic: dict
    tau_end: float = 0.1
    Bi: float = 5.0
    description: str = ""
    bi_range: tuple = None

    @property
    def parametric(self):
        return self.bi_range is not None

    @property
    def n_in(self):
        return self.dim + 1 + int(self.parametric)

    @property
    def sides(self):
        return {1: ("left", "right"), 2: ("left", "right", "bottom", "top"),
                3: ("left", "right", "bottom", "top", "front", "back")}[self.dim]

    def check(self):
        assert self.dim in (1, 2, 3), "dim must be 1, 2 or 3"
        for s in self.sides:
            assert s in self.bc, f"missing boundary condition for {s}"
            assert self.bc[s][0] in KINDS, f"unknown kind for {s}: {self.bc[s][0]}"
        if self.parametric:
            assert 0 < self.bi_range[0] < self.bi_range[1], "bi_range must be 0 < low < high"
            assert any(self.bc[x][0] == "robin" for x in self.sides), "bi_range needs a convective side"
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
    """Ready-made test problems, from easiest to most general."""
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
        Case(
            name="rod_mixed_bi", dim=1,
            bc={"left": ("neumann", 0.0), "right": ("robin", 0.0)},
            ic={"type": "gaussian", "center": [0.4], "sigma": 0.1, "amp": 1.0},
            tau_end=0.1, Bi=5.0, bi_range=(0.01, 10.0),
            description="rod_mixed with the Biot number as an input, so one network covers copper to concrete.",
        ),
        Case(
            name="plate_spot_bi", dim=2,
            bc={"left": ("dirichlet", 0.0), "right": ("robin", 0.0),
                "bottom": ("neumann", 0.0), "top": ("neumann", 0.0)},
            ic={"type": "gaussian", "center": [0.5, 0.5], "sigma": 0.12, "amp": 1.0},
            tau_end=0.06, Bi=5.0, bi_range=(0.01, 10.0),
            description="plate_spot with the Biot number as an input.",
        ),
        Case(
            name="block_sine", dim=3,
            bc={s: ("dirichlet", 0.0) for s in ("left", "right", "bottom", "top", "front", "back")},
            ic={"type": "sine"}, tau_end=0.05,
            description="Cube, all faces held at ambient, sine starting profile. Exact answer: exp(-3 pi^2 tau) sin(pi x) sin(pi y) sin(pi z).",
        ),
        Case(
            name="block_center", dim=3,
            bc={s: ("dirichlet", 0.0) for s in ("left", "right", "bottom", "top", "front", "back")},
            ic={"type": "gaussian", "center": [0.5, 0.5, 0.5], "sigma": 0.12, "amp": 1.0},
            tau_end=0.05,
            description="Cube heated at its centre, all six faces held at room temperature. Any solid: the material only sets the time scale. Exact answer from a sine series.",
        ),
        Case(
            name="block_spot", dim=3,
            bc={"left": ("dirichlet", 0.0), "right": ("robin", 0.0), "bottom": ("neumann", 0.0),
                "top": ("neumann", 0.0), "front": ("neumann", 0.0), "back": ("neumann", 0.0)},
            ic={"type": "gaussian", "center": [0.5, 0.5, 0.5], "sigma": 0.12, "amp": 1.0},
            tau_end=0.05, Bi=5.0,
            description="Cube with a hot spot in the middle: left face fixed cold, right face cooled by air, the other four faces insulated.",
        ),
    ]
    return {c.name: c.check() for c in cases}
