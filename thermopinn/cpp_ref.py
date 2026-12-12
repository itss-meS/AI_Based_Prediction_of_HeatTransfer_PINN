"""Build and run the C++ (OpenMP) reference solver from Python."""

import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "cpp", "fd_solver.cpp")
EXE = os.path.join(ROOT, "build", "fd_solver" + (".exe" if os.name == "nt" else ""))
_BC = {"dirichlet": 0, "neumann": 1, "robin": 2}


def compiler_available():
    return shutil.which("g++") is not None


def has_openmp():
    """True if the built solver uses OpenMP (False: it was built without it and runs on one thread)."""
    try:
        return open(EXE + ".openmp").read().strip() == "1"
    except OSError:
        return False


def build(force=False):
    """
    Compile the solver with g++. Tries OpenMP first, then plain single-thread if the compiler has no OpenMP.
    Returns the path of the program. If both fail, raises RuntimeError with the compiler's own message.
    """
    if not force and os.path.exists(EXE) and os.path.exists(EXE + ".openmp") \
            and os.path.getmtime(EXE) >= os.path.getmtime(SRC):
        return EXE
    os.makedirs(os.path.dirname(EXE), exist_ok=True)
    messages = []
    for flags, omp in ((["-fopenmp"], "1"), ([], "0")):
        res = subprocess.run(["g++", "-O2", *flags, "-o", EXE, SRC], capture_output=True, text=True)
        if res.returncode == 0:
            with open(EXE + ".openmp", "w") as f:
                f.write(omp)
            return EXE
        messages.append(f"g++ {' '.join(flags) or '(no OpenMP)'} failed:\n{res.stderr.strip() or res.stdout.strip()}")
    raise RuntimeError("could not build the C++ solver.\n" + "\n\n".join(messages))


def try_build():
    """Like build(), but never raises. Returns (ok, message)."""
    try:
        build()
        return True, "" if has_openmp() else "built without OpenMP (this compiler has none), so it runs on one thread"
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def run(case, n=201, n_out=6, threads=1):
    """Run the solver. Returns (theta array of shape (n_out, n, n), solver seconds, steps)."""
    if case.dim != 2:
        raise ValueError("the C++ solver handles 2D plates only")
    ic = case.ic
    ic_code = {"sine": 0, "gaussian": 1, "zero": 2}[ic["type"]]
    cx, cy = (ic["center"] if ic["type"] == "gaussian" else (0.5, 0.5))
    order = ["left", "right", "bottom", "top"]
    codes = [_BC[case.bc[s][0]] for s in order]
    vals = [case.bc[s][1] for s in order]
    fd, out = tempfile.mkstemp(suffix=".bin")
    os.close(fd)
    args = [build(), n, case.tau_end, n_out, ic_code, cx, cy, ic.get("sigma", 0.1), ic.get("amp", 1.0),
            *codes, *vals, case.Bi, out]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    res = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, check=True)
    theta = np.fromfile(out, dtype=np.float32).reshape(n_out, n, n)
    os.remove(out)
    m = re.search(r"time_s=([\d.eE+-]+) steps=(\d+)", res.stdout)
    return theta, float(m.group(1)), int(m.group(2))
