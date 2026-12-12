"""Material table. Starter values only: the data task replaces them with checked, sourced numbers.

k   = thermal conductivity  [W/(m K)]
rho = density               [kg/m^3]
cp  = specific heat         [J/(kg K)]
alpha = k / (rho * cp)      thermal diffusivity [m^2/s]
"""

import csv
import os

MATERIALS = {
    "Copper":    {"k": 401.0, "rho": 8960.0, "cp": 385.0},
    "Aluminium": {"k": 237.0, "rho": 2700.0, "cp": 897.0},
    "Steel":     {"k": 50.0,  "rho": 7850.0, "cp": 490.0},
    "Concrete":  {"k": 1.7,   "rho": 2400.0, "cp": 880.0},
    "Glass":     {"k": 1.0,   "rho": 2500.0, "cp": 840.0},
    "Water":     {"k": 0.6,   "rho": 998.0,  "cp": 4182.0},
    "Air":       {"k": 0.026, "rho": 1.2,    "cp": 1005.0},
}


def alpha(name):
    m = MATERIALS[name]
    return m["k"] / (m["rho"] * m["cp"])


def load_csv(path):
    """Load a table with columns material,k,rho,cp (extra columns are ignored)."""
    table = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["material"]] = {"k": float(row["k"]), "rho": float(row["rho"]), "cp": float(row["cp"])}
    return table


def write_csv(path, table=None):
    table = table or MATERIALS
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["material", "k", "rho", "cp", "alpha", "source"])
        for name, m in table.items():
            w.writerow([name, m["k"], m["rho"], m["cp"], f'{m["k"] / (m["rho"] * m["cp"]):.4e}', "starter value, to be checked"])


def seconds_per_tau(name, L):
    """Real seconds that one unit of tau lasts for a plate of length L (metres)."""
    return L * L / alpha(name)


def tau_to_seconds(tau, name, L):
    return tau * seconds_per_tau(name, L)
