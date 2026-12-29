"""Geometric spectrum E_j = eta^(j-1) (j < N), E_N = 0, weights resolved from smallest to largest.

As eta -> 0 the n-th Krylov vector tends to the function on the levels which separates level n from all later
ones, and P_n -> a (T^2 + S) / (T (T + a)) with a = w_n, T = sum of the later weights, S = sum of their squares.

    python sharp.py
"""
from decimal import Decimal as D
from decimal import getcontext

from check import kbar, upper_deficit


def limit_kbar(w):
    """w in the order of resolution, floats, sum one"""
    N = len(w)
    T, S, total = w[-1], w[-1] ** 2, 0.0
    for n in range(N - 1, 0, -1):
        a = w[n - 1]
        total += n * a * (T * T + S) / (T * (T + a))
        T += a
        S += a * a
    return total


def triangular(N, delta=1e-12):
    """about 2 sqrt(N) levels with linearly increasing weights, the rest with total weight delta"""
    L = min(N, max(1, round(2 * N ** 0.5)))
    heavy = [2 * i / (L * (L + 1)) * (1 - delta) for i in range(1, L + 1)]
    return [delta / max(N - L, 1)] * (N - L) + heavy


if __name__ == "__main__":
    getcontext().prec = 2600
    print("Lanczos in high precision against the eta -> 0 formula")
    for N in (8, 12, 20):
        w = triangular(N)
        eta = D("1e-10")
        E = [eta ** j for j in range(N - 1)] + [D(0)]
        exact = float(kbar(E, [D(x) for x in w]))
        print("N=%-3d Lanczos %.8f  formula %.8f  upper bound %.6f" % (
            N, exact, limit_kbar(w), N - 1 - float(upper_deficit(N))), flush=True)
    print("deficit (N-1-Kbar)/sqrt(N) from the formula, and the upper bound's")
    for N in (100, 1000, 10000, 100000, 1000000):
        k = limit_kbar(triangular(N))
        m = int(2 * N ** 0.5)
        bound = max(M - M * (M + 1) * (2 * M + 1) / (24 * (N - 1 - M)) for M in range(max(0, m - 50), min(m + 50, N - 1)))
        print("N=%-8d construction %.4f   bound %.4f" % (N, (N - 1 - k) / N ** 0.5, bound / N ** 0.5), flush=True)
