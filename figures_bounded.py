"""Figures of the section on bounded couplings.  python figures_bounded.py  writes figs/*.tex"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "extremal"))
from figures import figure  # noqa: E402


def couplings(r, q, L, m, Q):
    """the chain of the construction; q, m, Q and L as in the text"""
    x = (r ** (q + 1 - 2 * m) / np.sqrt(1 + r * r)) ** (1.0 / (Q + 1 - 2 * m))
    first = np.full(2 * Q + 1, 1.0)
    first[::2] = x
    first[: 2 * m: 2] = r
    first[-2 * m + 1:: 2] = r
    short = np.full(2 * q + 1, 1.0)
    short[::2] = r
    tail = np.full(2 * q, 1.0)
    tail[::2] = r
    return np.concatenate([first] + [short] * L + [tail]), x


def profile(b):
    from scipy.linalg import eigh_tridiagonal
    E, V = eigh_tridiagonal(np.zeros(len(b) + 1), b)
    U = V ** 2
    return U @ U[0]


def make():
    r = 0.5
    b, x = couplings(r, 6, 3, 2, 30)
    figure("pattern", "The couplings of the construction for $r=\\frac12$, $h=6$, $L=3$, $d=2$ (chosen freely for the picture), $h_1=30$: a long "
           "stretch with a weak contrast between two strongly dimerised ends, three short segments and a tail.",
           [("const plot,thick", np.arange(1, len(b) + 1), b)], "xlabel={$n$},ylabel={$b_n$},ymin=0,ymax=1.1")
    fractions, sizes, labels = [], [], []
    for q, L, m, Q in ((22, 6, 8, 700), (24, 10, 9, 1600)):
        b, x = couplings(r, q, L, m, Q)
        P = profile(b)
        N = len(P)
        cum = np.cumsum(P)
        idx = np.unique(np.concatenate([np.arange(0, N, max(1, N // 150)),
                                        np.arange(int(0.8 * N), N, max(1, N // 600)), [N - 1]]))
        sizes.append((idx / (N - 1), cum[idx]))
        fractions.append(float(np.arange(N) @ P) / N)
        labels.append("$N=%d$, $L=%d$" % (N, L))
    xs = np.linspace(0, 1, 2)
    figure("bounded", "Couplings in $[\\frac12,1]$: the long-time probability to be at a site at most $n$. The average "
           "positions are $%.3f\\,N$ and $%.3f\\,N$. The two chains have $h=22$, $d=8$, $h_1=700$ and $h=24$, $d=9$, "
           "$h_1=1600$, chosen freely and not by the rules of the proof. The dashed line is equal occupation."
           % tuple(fractions),
           [("thick", *sizes[0]), ("thick,densely dotted", *sizes[1]), ("dashed", xs, xs)],
           "xlabel={$n/N$},ylabel={$\\sum_{m\\le n}P_m$},ymin=0,ymax=1.02,legend pos=north west",
           labels + ["equal"])
    print("fractions", ["%.4f" % f for f in fractions])


if __name__ == "__main__":
    make()
