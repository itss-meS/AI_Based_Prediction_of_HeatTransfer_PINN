"""Reference answers to check the network against: an exact formula and a finite-difference solver."""

import numpy as np

from .case import SIDE_INFO, ic_values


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
    if case.dim == 3:
        return fd_solve_3d(case, n, n_out, bi)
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


def analytic_sine(case, n, n_out):
    """Exact answer when every face is held at ambient and the start is the sine profile: exp(-d pi^2 tau) prod sin(pi x_i)."""
    d = case.dim
    x = np.linspace(0.0, 1.0, n)
    taus = np.linspace(0.0, case.tau_end, n_out)
    s = np.sin(np.pi * x)
    shape = np.ones(1)
    for _ in range(d):
        shape = np.multiply.outer(shape, s) if shape.ndim > 1 or shape.size > 1 else s
    theta = np.array([np.exp(-d * np.pi ** 2 * t) * shape for t in taus])
    return {"x": x, "tau": taus, "theta": theta, "source": "exact formula"}


_trapz = getattr(np, "trapezoid", None) or np.trapz


def analytic_gaussian_dirichlet(case, n, n_out, modes=400):
    """
    Exact answer when every face is held at 0 and the start is the Gaussian blob: the problem separates into one
    1D problem per axis, theta = prod_i g_i(x_i, tau) with g_i = sum_m b_m exp(-m^2 pi^2 tau) sin(m pi x).
    """
    d, sig = case.dim, case.ic["sigma"]
    x = np.linspace(0.0, 1.0, n)
    taus = np.linspace(0.0, case.tau_end, n_out)
    xq = np.linspace(0.0, 1.0, 4001)
    m = np.arange(1, modes + 1)
    prof = []
    for c in case.ic["center"]:
        g = case.ic.get("amp", 1.0) ** (1.0 / d) * np.exp(-((xq - c) ** 2) / (2.0 * sig * sig))
        sin_q = np.sin(np.pi * np.outer(m, xq))
        b = 2.0 * _trapz(sin_q * g, xq, axis=1)
        sin_x = np.sin(np.pi * np.outer(m, x))
        prof.append(np.array([(b * np.exp(-(m * np.pi) ** 2 * t)) @ sin_x for t in taus]))   # [t, x]
    letters = "zyx"[-d:]
    theta = np.einsum(",".join("t" + c for c in letters) + "->t" + letters, *prof[::-1])
    return {"x": x, "tau": taus, "theta": theta, "source": "exact series"}


def fd_solve_3d(case, n=41, n_out=6, bi=None):
    """Explicit finite-difference solution on an n x n x n grid, theta[t, z, y, x]. Same scheme as fd_solve, time step 0.1 dx^2."""
    Bi = case.Bi if bi is None else bi
    x = np.linspace(0.0, 1.0, n)
    dx = x[1] - x[0]
    steps = int(np.ceil(case.tau_end / (0.1 * dx * dx)))
    lam = case.tau_end / steps / dx ** 2
    ZZ, YY, XX = np.meshgrid(x, x, x, indexing="ij")
    U = ic_values(case, np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1), np).reshape(n, n, n).astype(float)

    def face(ax, i):
        idx = [slice(None)] * 3
        idx[ax] = i
        return tuple(idx)

    def fix(U):
        for side in case.sides:
            kind, val = case.bc[side]
            if kind == "dirichlet":
                axis, pos, _ = SIDE_INFO[side]
                U[face(2 - axis, 0 if pos == 0.0 else -1)] = val

    fix(U)
    frames = [U.copy()]
    targets = _out_steps(steps, n_out)
    nxt = 0
    for s in range(1, steps + 1):
        P = np.zeros((n + 2,) * 3)
        P[1:-1, 1:-1, 1:-1] = U
        for side in case.sides:
            axis, pos, _ = SIDE_INFO[side]
            ax = 2 - axis
            lo = pos == 0.0
            b, inner = U[face(ax, 0 if lo else -1)], U[face(ax, 1 if lo else -2)]
            g = inner - 2.0 * dx * Bi * b if case.bc[side][0] == "robin" else inner
            idx = [slice(1, -1)] * 3
            idx[ax] = 0 if lo else -1
            P[tuple(idx)] = g
        lap = -6.0 * U
        for ax in range(3):
            hi, lo_ = [slice(1, -1)] * 3, [slice(1, -1)] * 3
            hi[ax], lo_[ax] = slice(2, None), slice(0, -2)
            lap = lap + P[tuple(hi)] + P[tuple(lo_)]
        U = U + lam * lap
        fix(U)
        while nxt < len(targets) and s == targets[nxt]:
            frames.append(U.copy())
            nxt += 1
    while len(frames) < n_out:
        frames.append(U.copy())
    return {"x": x, "tau": np.linspace(0.0, case.tau_end, n_out), "theta": np.array(frames),
            "source": f"finite difference, {n}^3 points"}


def reference_solution(case, n=101, n_out=6):
    """Exact formula where one exists, otherwise the finite-difference solver."""
    if case.name in ("rod_sine", "block_sine"):
        return analytic_sine(case, n, n_out)
    if case.name == "block_center":
        return analytic_gaussian_dirichlet(case, n, n_out)
    return fd_solve_3d(case, n, n_out) if case.dim == 3 else fd_solve(case, n, n_out)


def make_eval_set(ref, case, stride=1):
    """Turn a reference solution into test points X (columns x[, y], tau) and values y."""
    from .metrics import _space_time_points
    xs, taus = ref["x"][::stride], ref["tau"]
    X = _space_time_points(case, xs, taus)
    y = ref["theta"][(slice(None),) + (slice(None, None, stride),) * case.dim].ravel()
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
