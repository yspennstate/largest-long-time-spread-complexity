"""Symmetric geometric spectra (zero on-site energies) and rooted trees.

1. levels +-eta^(k-1), pair weights W_k: exact Lanczos in decimals against the eta->0 formula
   Kbar = sum_n n P^pair_n + sum_k (k-1/2) W_k
2. the shortfall (N-1-Kbar)/sqrt N of the formula for large N
3. a small spherically symmetric tree: adjacency matrix against its chain with couplings sqrt(k_n)
4. rounding s^2 b_n^2 to integers reproduces a given zero-diagonal chain
"""
import pathlib
import sys
from decimal import Decimal as D
from decimal import getcontext

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sharp import limit_kbar  # noqa: E402


def pair_weights(m, L, delta):
    c = 2.0 / (L * (L + 1))
    return [delta / (m - L)] * (m - L) + [(1 - delta) * c * i for i in range(1, L + 1)]


def formula(W):
    return limit_kbar(list(W)) + sum((k + 0.5) * x for k, x in enumerate(W))


def chain_dec(E, w):
    """Lanczos in decimals: a_n, b_n and the long-time average"""
    N = len(E)
    s = sum(w)
    w = [x / s for x in w]
    basis, a, b = [[D(1)] * N], [], []
    for n in range(N):
        v = [E[j] * basis[n][j] for j in range(N)]
        a.append(sum(w[j] * basis[n][j] * v[j] for j in range(N)))
        for _ in range(2):
            for q in basis:
                c = sum(w[j] * q[j] * v[j] for j in range(N))
                v = [v[j] - c * q[j] for j in range(N)]
        if n < N - 1:
            norm = sum(w[j] * v[j] * v[j] for j in range(N)).sqrt()
            b.append(norm)
            basis.append([x / norm for x in v])
    kbar = sum(n * sum(w[j] * w[j] * basis[n][j] ** 2 for j in range(N)) for n in range(N))
    return a, b, kbar


def kbar_double(H):
    """long-time average distance for a zero-diagonal chain given by its couplings"""
    E, V = np.linalg.eigh(np.diag(H, 1) + np.diag(H, -1))
    U = V ** 2
    return float(np.arange(len(E)) @ (U @ U[0]))


print("1. exact Lanczos against the limit formula")
getcontext().prec = 500
for m, eta in ((6, "1e-7"), (8, "1e-7"), (12, "1e-7")):
    L = int(round((2 * m) ** 0.5))
    W = pair_weights(m, L, 1e-9)
    E, w = [], []
    for k in range(m):
        level = D(eta) ** k
        E += [level, -level]
        w += [D(float(W[k])) / 2] * 2
    a, b, kbar = chain_dec(E, w)
    print("   N=%3d L=%2d exact %.8f formula %.8f  max|a_n| %.1e" % (2 * m, L, float(kbar), formula(W),
                                                               float(max(abs(x) for x in a))))

print("2. shortfall of the formula")
for m in (50, 500, 5000, 50000, 500000):
    N = 2 * m
    L = int(round(N ** 0.5))
    W = pair_weights(m, L, 1e-12)
    print("   N=%8d L=%5d (N-1-Kbar)/sqrt N = %.4f   4/3 = 1.3333" % (N, L, (N - 1 - formula(W)) / N ** 0.5))

print("3. a tree and its chain")
branch = [3, 2, 4]
sizes = [1]
for k in branch:
    sizes.append(sizes[-1] * k)
start = np.cumsum([0] + sizes)
A = np.zeros((start[-1], start[-1]))
for n, k in enumerate(branch):
    for p in range(sizes[n]):
        for c in range(k):
            i, j = start[n] + p, start[n + 1] + p * k + c
            A[i, j] = A[j, i] = 1
E, V = np.linalg.eigh(A)
depth = np.concatenate([np.full(s, n) for n, s in enumerate(sizes)])
tol, total, j = 1e-8, 0.0, 0
root = V[0]
while j < len(E):
    h = j + 1
    while h < len(E) and E[h] - E[j] < tol:
        h += 1
    amp = V[:, j:h] @ root[j:h]
    total += float(depth @ (amp ** 2))
    j = h
print("   tree with %d vertices: %.10f   chain: %.10f" % (start[-1], total, kbar_double(np.sqrt(branch))))

print("4. rounding to integers")
rng = np.random.default_rng(7)
b = np.exp(rng.uniform(-3, 3, 9))
for s in (10, 100, 1000, 10000):
    k = np.maximum(1, np.rint((s * b) ** 2))
    print("   s=%6d difference %.2e  largest branching %d" % (s, abs(kbar_double(np.sqrt(k)) - kbar_double(b)), k.max()))
