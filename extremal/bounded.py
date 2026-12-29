"""Largest Kbar/N over chains with couplings in [1/R, 1], no smoothness assumed (local search, several starts)."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize


def value(logb):
    """-Kbar/N and its gradient, by first-order perturbation theory"""
    b = np.exp(logb)
    N = len(b) + 1
    E, V = eigh_tridiagonal(np.zeros(N), b)
    pos = np.arange(N, dtype=float)
    U = V ** 2
    f = float(pos @ (U @ U[0]))
    # f = sum_j V[0,j]^2 X_j with X_j = <j|pos|j>;  dV_j = sum_{k!=j} |k> <k|dH|j> / (E_j - E_k)
    X = pos @ U
    M = (V * pos[:, None]).T @ V                   # <k|pos|j>
    with np.errstate(divide="ignore"):
        G = 1.0 / (E[None, :] - E[:, None])        # G[k, j] = 1/(E_j - E_k)
    np.fill_diagonal(G, 0.0)
    C = G * (2 * X[None, :] * V[0][None, :] * V[0][:, None] + 2 * V[0][None, :] ** 2 * M)
    W = V @ C @ V.T                                # df = sum_{k,j} C[k,j] <k|dH|j>
    grad = np.array([W[n, n + 1] + W[n + 1, n] for n in range(N - 1)]) * b
    return -f / N, -grad / N


rng = np.random.default_rng(11)
for R in (2.0, 10.0, 100.0):
    for N in (16, 32, 64):
        bounds = [(-np.log(R), 0.0)] * (N - 1)
        x = np.arange(1, N) / N
        starts = [np.log(np.clip(np.sqrt(1 - x ** 4), 1 / R, 1)), np.zeros(N - 1) - 1e-3]
        starts += [rng.uniform(-np.log(R), 0, N - 1) for _ in range(30 if N < 64 else 12)]
        best, arg = 0.0, None
        for s in starts:
            res = minimize(value, s, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
            if -res.fun > best:
                best, arg = -res.fun, np.exp(res.x)
        print("R=%6g N=%3d best Kbar/N %.4f   first couplings %s" % (R, N, best, np.round(arg[:8], 2)), flush=True)
