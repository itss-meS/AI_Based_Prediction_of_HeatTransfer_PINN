"""Reference answers to check the network against: an exact formula and a finite-difference solver."""

import numpy as np

from .case import ic_values


def analytic_rod_sine(x, tau):
    """Exact answer for the case 'rod_sine': theta = exp(-pi^2 tau) sin(pi x)."""
    return np.exp(-np.pi ** 2 * tau) * np.sin(np.pi * x)


def _out_steps(steps, n_out):
    return [int(np.floor(k * steps / (n_out - 1) + 0.5)) for k in range(1, n_out)]


def fd_solve(case, n=101, n_out=6, bi=None):
    """
    Explicit finite-difference solution on an n-point (n x n) grid.
    Returns {"x": grid, "tau": times, "theta": array (n_out, n) or (n_out, n, n)}.
    bi overrides case.Bi. The C++ solver in cpp/fd_solver.cpp uses exactly the same scheme.
    """
    d = case.dim
    Bi = case.Bi if bi is None else bi
    x = np.linspace(0.0, 1.0, n)
    dx = x[1] - x[0]
    steps = int(np.ceil(case.tau_end / (0.2 * dx * dx)))
    dt = case.tau_end / steps
    lam = dt / dx ** 2

    if d == 1:
        U = ic_values(case, x[:, None], np).astype(float)
    else:
        XX, YY = np.meshgrid(x, x, indexing="xy")
        pts = np.stack([XX.ravel(), YY.ravel()], axis=1)
        U = ic_values(case, pts, np).reshape(n, n).astype(float)

    def edge(U, side):
        """(value next to the edge, value on the edge)"""
        if d == 1:
            return (U[1], U[0]) if side == "left" else (U[-2], U[-1])
        return {"left": (U[:, 1], U[:, 0]), "right": (U[:, -2], U[:, -1]),
                "bottom": (U[1, :], U[0, :]), "top": (U[-2, :], U[-1, :])}[side]

    def ghost(U, side):
        inner, b = edge(U, side)
        return inner - 2.0 * dx * Bi * b if case.bc[side][0] == "robin" else inner

    def fix(U):
        for side in case.sides:
            kind, val = case.bc[side]
            if kind != "dirichlet":
                continue
            if d == 1:
                U[0 if side == "left" else -1] = val
            elif side == "left":
                U[:, 0] = val
            elif side == "right":
                U[:, -1] = val
            elif side == "bottom":
                U[0, :] = val
            else:
                U[-1, :] = val

    fix(U)
    frames = [U.copy()]
    targets = _out_steps(steps, n_out)
    nxt = 0
    for s in range(1, steps + 1):
        if d == 1:
            P = np.empty(n + 2)
            P[1:-1] = U
            P[0], P[-1] = ghost(U, "left"), ghost(U, "right")
            U = U + lam * (P[2:] - 2.0 * U + P[:-2])
        else:
            P = np.zeros((n + 2, n + 2))
            P[1:-1, 1:-1] = U
            P[1:-1, 0], P[1:-1, -1] = ghost(U, "left"), ghost(U, "right")
            P[0, 1:-1], P[-1, 1:-1] = ghost(U, "bottom"), ghost(U, "top")
            lap = P[1:-1, 2:] + P[1:-1, :-2] + P[2:, 1:-1] + P[:-2, 1:-1] - 4.0 * U
            U = U + lam * lap
        fix(U)
        while nxt < len(targets) and s == targets[nxt]:
            frames.append(U.copy())
            nxt += 1
    while len(frames) < n_out:
        frames.append(U.copy())
    taus = np.linspace(0.0, case.tau_end, n_out)
    return {"x": x, "tau": taus, "theta": np.array(frames), "source": f"finite difference, {n} points"}


def reference_solution(case, n=101, n_out=6):
    """Exact formula where one exists, otherwise the finite-difference solver."""
    if case.name == "rod_sine":
        x = np.linspace(0.0, 1.0, n)
        taus = np.linspace(0.0, case.tau_end, n_out)
        theta = np.array([analytic_rod_sine(x, t) for t in taus])
        return {"x": x, "tau": taus, "theta": theta, "source": "exact formula"}
    return fd_solve(case, n, n_out)


def make_eval_set(ref, case, stride=1):
    """Turn a reference solution into test points X (columns x[, y], tau) and values y."""
    xs, taus = ref["x"][::stride], ref["tau"]
    if case.dim == 1:
        TT, XX = np.meshgrid(taus, xs, indexing="ij")
        X = np.stack([XX.ravel(), TT.ravel()], axis=1)
        y = ref["theta"][:, ::stride].ravel()
    else:
        TT, YY, XX = np.meshgrid(taus, xs, xs, indexing="ij")
        X = np.stack([XX.ravel(), YY.ravel(), TT.ravel()], axis=1)
        y = ref["theta"][:, ::stride, ::stride].ravel()
    return X.astype(np.float32), y.astype(np.float32)


def make_eval_set_bi(case, bis, n=101, n_out=6, stride=1):
    """Test points for a Biot-number network: finite difference at each Bi. Returns X (last column Bi), y, [(bi, slice)]."""
    Xs, ys, groups, start = [], [], [], 0
    for bi in bis:
        ref = fd_solve(case, n, n_out, bi=bi)
        X, y = make_eval_set(ref, case, stride)
        Xs.append(np.concatenate([X, np.full((len(X), 1), bi, dtype=np.float32)], axis=1))
        ys.append(y)
        groups.append((bi, slice(start, start + len(y))))
        start += len(y)
    return np.concatenate(Xs), np.concatenate(ys), groups
