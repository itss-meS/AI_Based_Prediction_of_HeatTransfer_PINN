"""ThermoPINN: a physics-informed neural network for heat conduction.

All variables are scaled (dimensionless):
    theta = (T - T_ambient) / (T_hot - T_ambient)
    x, y  = position divided by the plate length L (so 0 to 1)
    tau   = alpha * t / L**2
Material only changes how fast real time passes per unit of tau, so one
trained network works for every material.
"""

from .case import Case, presets
from .model import MLP
from .train import TrainConfig, train, benchmark, time_to_target
from . import materials, physics, reference, metrics, cpp_ref

__all__ = [
    "Case", "presets", "MLP", "TrainConfig", "train", "benchmark", "time_to_target",
    "materials", "physics", "reference", "metrics", "cpp_ref",
]
