"""Couplings bounded between r and 1 which carry the long-time distribution far beyond what smooth profiles do.

Zero on-site energies.  The chain is a sequence of segments "weak strong weak ... weak", so that the two ends and the
sites between segments carry nearly zero modes.  The first segment is long: strongly dimerised pieces at both its ends, which
puts weight 1 - r^2 of the first zero mode on the start site, and then a long weakly dimerised stretch.  It is
followed by L short segments.  The dimerisation of the long stretch is tuned so that its effective coupling equals
that of the short segments."""
import numpy as np
from scipy.linalg import eigh_tridiagonal


def segment(weak, q):
    """2q+1 links: weak, 1, weak, ..., weak"""
    s = np.full(2 * q + 1, 1.0)
    s[::2] = weak
    return s


def measure(b):
    E, V = eigh_tridiagonal(np.zeros(len(b) + 1), b)
    U = V ** 2
    P = U @ U[0]
    return float(np.arange(len(E)) @ P) / len(E), P


def run(r, q, L, m, Q):
    short = segment(r, q)
    target = r ** (q + 1) * (1 - r * r) / (1 + r * r)
    norm = np.sqrt((1 - r * r) * (1 - r * r) / (1 + r * r))
    r1 = (target / (norm * r ** (2 * m))) ** (1.0 / (Q - 2 * m + 1))
    assert r < r1 < 1, r1
    best = None
    for f in np.exp(np.linspace(np.log(0.4), np.log(2.5), 25)):
        x = 1 - (1 - r1) * f
        first = segment(x, Q)
        first[: 2 * m: 2] = r                          # the prefix
        first[-2 * m + 1:: 2] = r                      # the suffix
        b = np.concatenate([first] + [short] * L)
        val, P = measure(b)
        if best is None or val > best[0]:
            best = (val, x, P, len(b) + 1)
    return best


print("r, N, L, Kbar/N, weight in the last tenth of the chain")
for r, q, L, m, Q in ((0.5, 22, 6, 8, 700), (0.5, 24, 10, 9, 1600), (0.5, 24, 20, 9, 2600),
                      (0.25, 12, 10, 4, 1500), (0.1, 8, 10, 3, 1500)):
    val, x, P, N = run(r, q, L, m, Q)
    print("r=%.2f N=%5d L=%2d  Kbar/N=%.4f  last tenth %.3f  first tenth %.3f  1-r^2=%.3f  stretch %.5f"
          % (r, N, L, val, P[-N // 10:].sum(), P[: N // 10].sum(), 1 - r * r, x), flush=True)
