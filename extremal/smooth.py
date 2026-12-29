"""Largest Kbar/N for chains with slowly varying couplings b(n/N) <= b(0) = 1 and no on-site energy.

WKB: the level E = 2c sits where b > |c|, with density 1/sqrt(b^2 - c^2); the start site gives it the semicircle
weight.  A decreasing profile is described by the length m_k which it spends near the value u_k.
The last part compares with exact diagonalisation of long chains."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize

K = 160
u = (np.arange(K) + 0.5) / K                      # coupling values
nt = 400
th = (np.arange(nt) + 0.5) / nt * (np.pi / 2)
cw = (4 / np.pi) * np.sin(th) ** 2 * (np.pi / 2 / nt)
c = np.cos(th)
# integral of db/sqrt(b^2-c^2) over each value bin, divided by the bin width: smooth near the turning point
edges = np.arange(K + 1) / K
A = np.array([np.diff(np.arccosh(np.maximum(edges / x, 1.0))) * K for x in c])


def value(z):
    m = np.exp(z - z.max())
    m /= m.sum()
    X = np.cumsum(m[::-1])[::-1] - m / 2           # position of the value u_k (large values first)
    den = A @ m
    num = A @ (m * X)
    f = float(cw @ (num / den))
    g_m = A.T @ (cw / den) * X - A.T @ (cw * num / den ** 2)
    part = A.T @ (cw / den)                        # d f / d (m X) summed
    dX = part * m
    g_m += np.cumsum(dX) - dX / 2
    g = m * (g_m - m @ g_m)
    return -f, -g


best = None
rng = np.random.default_rng(3)
for start in [np.zeros(K), np.log(u), np.log(1 - u + 1e-3), -np.log(u)] + [rng.normal(0, 2, K) for _ in range(4)]:
    res = minimize(value, start, jac=True, method="L-BFGS-B", options={"maxiter": 20000, "ftol": 1e-14, "gtol": 1e-10})
    print("start value %.6f -> %.6f" % (-value(start)[0], -res.fun), flush=True)
    if best is None or res.fun < best.fun:
        best = res
m = np.exp(best.x - best.x.max())
m /= m.sum()
print("best WKB fraction %.6f" % -best.fun)
cum = np.cumsum(m[::-1])
for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
    print("   position %.2f has coupling %.3f" % (q, u[::-1][np.searchsorted(cum, q)]))


def exact(b):
    E, V = eigh_tridiagonal(np.zeros(len(b) + 1), b)
    U = V ** 2
    return float(np.arange(len(E)) @ (U @ U[0])) / len(E)


N = 2000
X = np.concatenate(([0.0], np.cumsum(m[::-1])))
vals = np.concatenate(([1.0], u[::-1]))
x = np.arange(1, N) / N
print("exact, optimised profile      %.4f" % exact(np.interp(x, X, vals)))
for g in (0.25, 0.5, 1.0, 2.0, 4.0):
    print("exact, b=(1-x)^%-4g           %.4f" % (g, exact((1 - x) ** g)))
for slope in (0.5, 1.0, 3.0):
    print("exact, b=1+%g x                %.4f" % (slope, exact(1 + slope * x)))
