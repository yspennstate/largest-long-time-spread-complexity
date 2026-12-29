"""Data and pgfplots code for the figures of paper 4.  python figures.py  writes figs/*.tex

Geometric spectra are computed in high-precision decimals, everything else in double precision.
"""
import pathlib
import sys
from decimal import Decimal as D
from decimal import getcontext

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "extremal"))
sys.path.insert(0, str(HERE.parent / "tools" / "fastkrylov"))
from fastkrylov import Chain  # noqa: E402
from sharp import limit_kbar, triangular  # noqa: E402

OUT = HERE / "figs"
RNG = np.random.default_rng(20261225)


# ---------------------------------------------------------------- numbers
def lanczos_dec(E, w):
    """Jacobi coefficients and the matrix O[n][j] = <E_j|K_n> in decimals"""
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
    root = [x.sqrt() for x in w]
    O = [[float(root[j] * basis[n][j]) for j in range(N)] for n in range(N)]
    return np.array([float(x) for x in a]), np.array([float(x) for x in b]), np.array(O), np.array([float(x) for x in w])


def geometric(N, eta, w, prec=600):
    getcontext().prec = prec
    E = [D(str(eta)) ** j for j in range(N - 1)] + [D(0)]
    a, b, O, wn = lanczos_dec(E, [D(float(x)) for x in w])
    return np.array([float(x) for x in E]), a, b, O, wn


def profile(O):
    U = O ** 2
    return U @ U[0], U


def helmert_P(w):
    """the eta -> 0 profile P_n, weights in order of resolution"""
    N = len(w)
    P = np.zeros(N)
    T, S = w[-1], w[-1] ** 2
    for n in range(N - 1, 0, -1):
        a = w[n - 1]
        P[n] = a * (T * T + S) / (T * (T + a))
        T += a
        S += a * a
    P[0] = S
    return P


def bound(N, M):
    return M - M * (M + 1) * (2 * M + 1) / (24.0 * (N - 1 - M))


def best_bound(N):
    m = int(2 * N ** 0.5)
    return max(bound(N, M) for M in range(max(0, m - 60), min(m + 60, N - 1)))


def random_chain(N, beta=1.0):
    G = RNG.standard_normal((N, N))
    E = np.linalg.eigvalsh((G + G.T) / np.sqrt(2 * N))
    w = RNG.standard_normal(N) ** 2
    return E, w / w.sum()


# ---------------------------------------------------------------- pgfplots
def coords(x, y):
    return "coordinates{" + "".join("(%.6g,%.6g)" % (p, q) for p, q in zip(x, y)) + "}"


def figure(name, caption, plots, opts="", legend=None, width="0.80\\textwidth", height="0.45\\textwidth"):
    lines = ["\\begin{figure}[htbp]\\centering", "\\begin{tikzpicture}",
             "\\begin{axis}[width=%s,height=%s,%s]" % (width, height, opts)]
    for style, x, y in plots:
        lines.append("\\addplot[%s] %s;" % (style, coords(x, y)))
    if legend:
        lines.append("\\legend{%s}" % ",".join("{%s}" % t for t in legend))
    lines += ["\\end{axis}", "\\end{tikzpicture}", "\\caption{%s}\\label{fig:%s}" % (caption, name), "\\end{figure}"]
    (OUT / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def heat(name, caption, matrices, titles):
    """one or two matrices as log-shaded squares"""
    lines = ["\\begin{figure}[htbp]\\centering"]
    for M, title in zip(matrices, titles):
        N = len(M)
        size = 6.2 / N
        lines.append("\\begin{tikzpicture}[x=%.4fcm,y=%.4fcm]" % (size, size))
        for n in range(N):
            for j in range(N):
                level = max(0.0, 1 + np.log10(M[n, j] + 1e-30) / 3)
                if level > 0.02:
                    lines.append("\\fill[black!%d] (%d,%d) rectangle ++(1,1);" % (round(100 * min(level, 1)), j, n))
        lines.append("\\draw (0,0) rectangle (%d,%d);" % (N, N))
        lines.append("\\node[below] at (%.1f,0) {\\small %s};" % (N / 2, title))
        lines.append("\\end{tikzpicture}\\hfill" if title != titles[-1] else "\\end{tikzpicture}")
    lines += ["\\caption{%s}\\label{fig:%s}" % (caption, name), "\\end{figure}"]
    (OUT / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def make():
    OUT.mkdir(exist_ok=True)
    bars = "ybar,bar width=1.2pt,fill=black!60,draw=none"
    N = 100
    n = np.arange(N)
    w = np.array(triangular(N))
    P = helmert_P(w)
    figure("profile", "Long-time probability $P_n$ of the Krylov sites for the extremal state with $N=100$.",
           [(bars, n, P)], "xlabel={$n$},ylabel={$P_n$},ymin=0")
    E, wr = random_chain(N)
    V2 = Chain(E, wr).V ** 2
    Pr = V2 @ V2[0]
    figure("profilerandom", "The same for a random real state of a random real symmetric matrix, $N=100$.",
           [(bars, n, Pr)], "xlabel={$n$},ylabel={$P_n$},ymin=0")
    figure("cumulative", "Probability to be found at a site at most $n$, $N=100$.",
           [("thick", n, np.cumsum(P)), ("thick,dashed", n, np.cumsum(Pr)), ("thick,dotted", n, (n + 1) / N)],
           "xlabel={$n$},ylabel={$\\sum_{m\\le n}P_m$},ymin=0,ymax=1.02,legend pos=north west",
           ["extremal state", "random state", "equal weights"])
    j = np.arange(1, N + 1)
    figure("weights", "Weights of the extremal state in the order of resolution, $N=100$: the first $N-L$ levels are "
           "empty and the last $L=20$ grow linearly.", [(bars, j, w)], "xlabel={$j$},ylabel={$w_j$},ymin=0")
    Ns = [int(x) for x in np.unique(np.round(np.logspace(1, 6, 26)))]
    built = [(N_ - 1 - limit_kbar(triangular(N_))) / N_ ** 0.5 for N_ in Ns]
    low = [best_bound(N_) / N_ ** 0.5 for N_ in Ns]
    figure("constant", "The shortfall $(N-1-\\bar K)/\\sqrt N$ of the construction and the lower bound of "
           "\\cref{thm:upper}.", [("mark=*,thick", Ns, built), ("mark=o,thick,dashed", Ns, low),
                                  ("dotted,thick", [10, 1e6], [4 / 3, 4 / 3])],
           "xmode=log,xlabel={$N$},legend pos=south east", ["construction", "bound", "$4/3$"])
    share = [limit_kbar(triangular(N_)) / N_ for N_ in Ns]
    eq = [(N_ - 1) / (2 * N_) for N_ in Ns]
    figure("fraction", "$\\bar K/N$ for the extremal state tends to one; equal weights give $(N-1)/2N$ for every "
           "spectrum.", [("mark=*,thick", Ns, share), ("thick,dashed", Ns, eq)],
           "xmode=log,xlabel={$N$},ylabel={$\\bar K/N$},ymin=0,ymax=1,legend pos=south east",
           ["extremal state", "equal weights"])
    for N_, tag in [(100, "a"), (10000, "b")]:
        M = np.arange(0, min(N_ - 1, int(5 * N_ ** 0.5)))
        figure("boundM" + tag, "The bound of \\cref{thm:upper} as a function of $M$ for $N=%d$; the maximum is near "
               "$M=2\\sqrt N$." % N_, [("thick", M, [bound(N_, int(m)) for m in M])],
               "xlabel={$M$},ylabel={lower bound for $N-1-\\bar K$},ymin=0")
    lam = 2 * N ** 0.5
    figure("ordered", "Ordered weights: the linear profile which minimises the bound, and the weights of a random "
           "state, $N=100$.", [("thick", j, np.maximum(lam - j, 0) / (2 * N)), ("thick,dashed", j, np.sort(wr)[::-1])],
           "xlabel={rank},ylabel={weight},xmax=50", ["minimiser", "random state"])
    # small N: matrices
    N = 24
    w = np.array(triangular(N, 1e-9))
    Eg, a, b, O, wn = geometric(N, 1e-6, w, prec=2200)
    Pg, U = profile(O)
    Er, wr = random_chain(N)
    Vr = Chain(Er, wr).V
    Ur = Vr ** 2
    heat("overlaps", "The squared overlaps $U_{nj}=|\\langle E_j|K_n\\rangle|^2$, $N=24$, shaded on a logarithmic "
         "scale (row $n$ upwards, level $j$ to the right).", [U, Ur], ["geometric spectrum", "random matrix"])
    heat("mixing", "The average mixing matrix $UU^{\\mathsf T}$ of the two chains; its bottom row is $P_n$.",
         [U @ U.T, Ur @ Ur.T], ["geometric spectrum", "random matrix"])
    figure("kvec", "Three Krylov vectors of the geometric spectrum, $N=24$, on the levels.",
           [("mark=*", np.arange(1, N + 1), O[8]), ("mark=square*", np.arange(1, N + 1), O[14]),
            ("mark=triangle*", np.arange(1, N + 1), O[20])],
           "xlabel={level $j$},ylabel={$\\langle E_j|K_n\\rangle$},legend pos=north west",
           ["$n=8$", "$n=14$", "$n=20$"])
    # experiments: finite spacing ratio
    N = 12
    w = np.array(triangular(N, 1e-6))
    limit = helmert_P(w)
    for eta, tag in [(0.3, "c"), (0.1, "d")]:
        Eg, a, b, O, wn = geometric(N, eta, w)
        figure("couplings" + tag, "Couplings $b_n$ of the chain for $N=12$ and spacing ratio $\\eta=%g$." % eta,
               [("mark=*,thick", np.arange(1, N), b)], "ymode=log,xlabel={$n$},ylabel={$b_n$}")
        figure("onsite" + tag, "On-site energies $a_n$ for $N=12$, $\\eta=%g$." % eta,
               [("mark=*,thick", np.arange(N), a)], "xlabel={$n$},ylabel={$a_n$}")
        Pg, U = profile(O)
        figure("finite" + tag, "Profile at $\\eta=%g$ compared with its limit, $N=12$." % eta,
               [("mark=*,thick", np.arange(N), Pg), ("mark=o,thick,dashed", np.arange(N), limit)],
               "xlabel={$n$},ylabel={$P_n$},ymin=0,legend pos=north west", ["finite ratio", "limit"])
    etas = [0.8, 0.65, 0.5, 0.4, 0.3, 0.2, 0.14, 0.1, 0.05, 0.02, 0.01]
    curves = []
    for N_ in (8, 12, 16):
        w_ = np.array(triangular(N_, 1e-6))
        vals = []
        for eta in etas:
            _, _, _, O, _ = geometric(N_, eta, w_)
            vals.append(float(np.arange(N_) @ profile(O)[0]) / N_)
        curves.append(vals)
    figure("eta", "$\\bar K/N$ against the spacing ratio $\\eta$.",
           [("mark=*,thick", etas, curves[0]), ("mark=square*,thick", etas, curves[1]),
            ("mark=triangle*,thick", etas, curves[2])],
           "xmode=log,xlabel={$\\eta$},ylabel={$\\bar K/N$},x dir=reverse,legend pos=south east",
           ["$N=8$", "$N=12$", "$N=16$"])
    # finite time
    N = 8
    w = np.array(triangular(N, 1e-6))
    times = np.logspace(0, 7, 90)
    series = []
    for eta in (0.3, 0.15):
        Eg, a, b, O, wn = geometric(N, eta, w)
        amp = (O * np.sqrt(wn)) @ np.exp(-1j * np.outer(Eg, times))
        K = np.arange(N) @ (np.abs(amp) ** 2)
        avg = np.concatenate(([K[0]], np.cumsum((K[1:] + K[:-1]) / 2 * np.diff(times)) / (times[1:] - times[0])))
        figure("time" + ("e" if eta == 0.3 else "f"), "Complexity $K(t)$ for $N=8$, $\\eta=%g$, on a logarithmic "
               "time axis, with the infinite-time value." % eta,
               [("thin", times, K), ("thick,dashed", times, np.full_like(times, float(np.arange(N) @ profile(O)[0])))],
               "xmode=log,xlabel={$t$},ylabel={$K(t)$}")
        series.append(avg)
    figure("running", "Time average of $K$ over $[1,T]$, $N=8$, sampled on a logarithmic grid.",
           [("thick", times[1:], series[0][1:]), ("thick,dashed", times[1:], series[1][1:])],
           "xmode=log,xlabel={$T$},ylabel={average},legend pos=north west", ["ratio 0.3", "ratio 0.15"])
    # spectra
    Eg = [np.log10(0.3) * k for k in range(11)]
    figure("spectrum", "The geometric levels $E_j=\\eta^{j-1}$, $\\eta=0.3$, $N=12$ (the twelfth level is zero).",
           [("only marks,mark=*", np.arange(1, 12), [0.3 ** k for k in range(11)])],
           "ymode=log,xlabel={$j$},ylabel={$E_j$}")
    N = 100
    w = np.array(triangular(N))
    Ls = np.arange(2, 71)
    vals = []
    for L in Ls:
        heavy = 2 * np.arange(1, L + 1) / (L * (L + 1))
        ww = np.concatenate((np.full(N - L, 1e-12), heavy))
        vals.append(limit_kbar(list(ww)) / N)
    figure("width", "$\\bar K/N$ against the number $L$ of occupied levels, $N=100$.", [("thick", Ls, vals)],
           "xlabel={$L$},ylabel={$\\bar K/N$}")
    flat = []
    for L in Ls:
        ww = np.concatenate((np.full(N - L, 1e-12), np.full(L, 1.0 / L)))
        flat.append(limit_kbar(list(ww)) / N)
    figure("shape", "Linearly increasing against equal weights on the $L$ occupied levels, $N=100$.",
           [("thick", Ls, vals), ("thick,dashed", Ls, flat)],
           "xlabel={$L$},ylabel={$\\bar K/N$},legend pos=south east", ["linear", "equal"])
    order = []
    base = triangular(N)
    order.append(helmert_P(np.array(base)))
    order.append(helmert_P(np.array(base[::-1])))
    mixed = np.array(base)
    RNG.shuffle(mixed)
    order.append(helmert_P(mixed))
    figure("order", "The order of resolution matters: cumulative probability for the same weights resolved lightest "
           "first, heaviest first and in random order, $N=100$.",
           [("thick", np.arange(N), np.cumsum(order[0])), ("thick,dashed", np.arange(N), np.cumsum(order[1])),
            ("thick,dotted", np.arange(N), np.cumsum(order[2]))],
           "xlabel={$n$},ylabel={$\\sum_{m\\le n}P_m$},ymin=0,legend style={at={(0.5,1.03)},anchor=south},legend columns=3",
           ["lightest first", "heaviest first", "random order"])
    print("figures written:", len(list(OUT.glob("*.tex"))))


if __name__ == "__main__":
    make()
