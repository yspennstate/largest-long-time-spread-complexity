"""Spread (Krylov) complexity from a list of levels and weights, in order N^2 operations.

The Krylov basis of a state with weights w_a on levels E_a turns the Hamiltonian into the Jacobi
matrix of the measure sum_a w_a delta(E - E_a). That matrix is found here by the Rutishauser-Kahan-
Pal-Walker algorithm (W. B. Gragg and W. J. Harrod, Numer. Math. 44 (1984) 317), which needs no
basis vectors and no reorthogonalisation. Its two nested loops are run along anti-diagonals, so that
the work is done by about 2N numpy operations of length at most N.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal


def jacobi_from_spectrum(E, w):
    """Diagonal a (length N) and off-diagonal b (length N-1) of the Jacobi matrix.

    E: distinct levels. w: positive weights; they are normalised to sum to one.
    """
    E = np.asarray(E, dtype=float)
    w = np.asarray(w, dtype=float)
    N = len(E)
    if N != len(w) or np.any(w <= 0):
        raise ValueError("need one positive weight for each level")
    w = w / w.sum()
    p0 = E.copy()                 # diagonal being built
    p1 = np.zeros(N)              # squared off-diagonal; p1[0] is the total mass
    p1[0] = w[0]
    # state of the sweep which adds level n, for n = 1 .. N-1
    pn = w.copy()
    gam = np.ones(N)
    sig = np.zeros(N)
    t = np.zeros(N)
    lam = E
    # sweep n visits k = 0 .. n; entry (n, k) needs (n, k-1) and (n-1, k): take n + k = d in turn
    for d in range(1, 2 * N - 1):
        lo = max(1, (d + 1) // 2)          # n >= k means n >= d/2
        hi = min(N - 1, d)
        if lo > hi:
            continue
        n = np.arange(lo, hi + 1)
        k = d - n
        p1k, p0k = p1[k], p0[k]
        rho = p1k + pn[n]
        tmp = gam[n] * rho
        tsig = sig[n]
        pos = rho > 0
        safe = np.where(pos, rho, 1.0)
        g = np.where(pos, p1k / safe, 1.0)
        s = np.where(pos, pn[n] / safe, 0.0)
        tk = s * (p0k - lam[n]) - g * t[n]
        p0[k] = p0k - (tk - t[n])
        pn[n] = np.where(s > 0, tk * tk / np.where(s > 0, s, 1.0), tsig * p1k)
        gam[n], sig[n], t[n], p1[k] = g, s, tk, tmp
    return p0, np.sqrt(p1[1:])


class Chain:
    """The Krylov chain of a state: complexity at any time and its long time average."""

    def __init__(self, E, w):
        self.a, self.b = jacobi_from_spectrum(E, w)
        self.theta, self.V = eigh_tridiagonal(self.a, self.b)
        self.site = np.arange(len(self.a), dtype=float)

    def complexity(self, times):
        """K(t) = sum_n n |psi_n(t)|^2 for an array of times."""
        times = np.atleast_1d(np.asarray(times, dtype=float))
        x = np.outer(self.theta, times)
        c0 = self.V[0][:, None]
        re = self.V @ (c0 * np.cos(x))
        im = self.V @ (c0 * np.sin(x))
        return self.site @ (re * re + im * im)

    def long_time_average(self):
        V2 = self.V * self.V
        return float(V2[0] @ (self.site @ V2))


def large_sieve_bound(E, w, T):
    """Lower bound for the average of the mean position over [0, T], in any orthonormal basis.

    Uses the Montgomery-Vaughan inequality: the averaged state is at most q = w_max (1 + 2 pi/(gap T)).
    """
    E = np.sort(np.asarray(E, dtype=float))
    w = np.asarray(w, dtype=float)
    q = w.max() / w.sum() * (1 + 2 * np.pi / (np.min(np.diff(E)) * np.asarray(T, dtype=float)))
    return np.maximum(1 / (2 * q) - 0.5, 0.0)
