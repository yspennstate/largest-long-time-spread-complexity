"""Test of the mechanism in NOTE_limit.md: copies of a resonator behave as an effective chain.

K = 3 resonators, one resonance energy e > 0.  Walls are dimer chains; the two walls differ in length and in the
middle part, so the resonator energies are shifted unless one coupling of each resonator is tuned.
The effective 3-site chain predicts, for the three eigenvalues near e:
    energies e - t, e, e + t  with t^2 = t1^2 + t2^2,  site-0 weights  w a/2, w (1-a), w a/2,  a = t1^2/t^2,
where w is the site-0 weight of the resonator state and t1, t2 are the Wronskians of neighbouring resonator states.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

U, V = 0.3, 1.0            # wall medium Q: couplings U, V, U, V, ...
U1 = 0.36                  # middle medium Q1: couplings U1, V
R = [0.55, 0.45]           # resonator couplings (zero diagonal)
C = 0.6                    # the two couplings at a centre site


def q(m, u=U):
    return [u, V] * m


def eig(b, window):
    ev, vec = eigh_tridiagonal(np.zeros(len(b) + 1), np.array(b), select="v", select_range=window)
    return ev, vec


def bound(b, centre, e0, half=0.04):
    """Eigenpair of the chain b near e0 with the largest weight at the site `centre` and its neighbours."""
    ev, vec = eig(b, (e0 - half, e0 + half))
    lo, hi = max(centre - 3, 0), min(centre + 4, len(b) + 1)
    k = int(np.argmax((vec[lo:hi] ** 2).sum(axis=0)))
    return ev[k], vec[:, k]


# the resonance of H' = R followed by Q repeated
ev, vec = eig(R + q(200), (0.05, V - U - 0.02))
k = int(np.argmax(vec[0] ** 2))
e, w = ev[k], vec[0, k] ** 2
print("resonance e = %.10f, site-0 weight w = %.4f, gap edge %.2f" % (e, w, V - U))


def tuned_R(p):
    return [R[0] + p] + R[1:]


def chain(M, m1, m2, p):
    """Couplings of the whole chain and the sites of the resonators.  p[n] tunes the n-th resonator."""
    w1 = q(M) + q(m1, U1) + q(M)[::-1]
    w2 = q(M) + q(m2, U1) + q(M)[::-1]
    r0, r1, r2 = tuned_R(p[0]), tuned_R(p[1]), tuned_R(p[2])
    b = r0 + w1 + r1[::-1] + [C]
    c1 = len(b)                 # centre site of the middle resonator
    b += [C] + r1 + w2 + r2[::-1]
    return b, [0, c1, len(b)]


def well(M, m1, m2, p, n):
    """Resonator n with its own walls, continued by the wall medium far beyond the neighbours."""
    far = 60
    w1 = q(M) + q(m1, U1) + q(M)[::-1]
    w2 = q(M) + q(m2, U1) + q(M)[::-1]
    r = tuned_R(p)
    if n == 0:
        return r + w1 + q(far)[::-1], 0
    if n == 2:
        left = q(far) + w2 + r[::-1]
        return left, len(left)
    left = q(far) + w1 + r[::-1] + [C]
    return left + [C] + r + w2 + q(far)[::-1], len(left)


for M, m1, m2 in ((3, 1, 2), (4, 1, 2), (5, 1, 2)):
    for tune in (False, True):
        p = [0.0, 0.0, 0.0]
        if tune:
            for n in range(3):
                def f(x, n=n):
                    b, c = well(M, m1, m2, x, n)
                    return bound(b, c, e)[0] - e
                p[n] = brentq(f, -0.05, 0.05, xtol=1e-15)
        chis, energies = [], []
        b, sites = chain(M, m1, m2, p)
        N = len(b) + 1
        for n in range(3):                       # one-well states, restricted to the sites of the whole chain
            bw, c = well(M, m1, m2, p[n], n)
            en, v = bound(bw, c, e)
            chi = np.zeros(N)
            lo = sites[n - 1] + 1 if n > 0 else 0
            hi = sites[n + 1] if n < 2 else N
            shift = c - sites[n]
            chi[lo:hi] = v[lo + shift:hi + shift]
            chis.append(chi / np.linalg.norm(chi))
            energies.append(en)
        t = []
        for n in range(2):
            x = (sites[n] + sites[n + 1]) // 2
            t.append(b[x] * (chis[n][x] * chis[n + 1][x + 1] - chis[n][x + 1] * chis[n + 1][x]))
        a = t[0] ** 2 / (t[0] ** 2 + t[1] ** 2)
        ev, vec = eig(b, (e - 0.02, e + 0.02))
        order = np.argsort(np.abs(ev - e))[:3]
        order = order[np.argsort(ev[order])]
        ev, vec = ev[order], vec[:, order]
        pos = (np.arange(N)[:, None] * vec ** 2).sum(axis=0)
        print("M=%d m=(%d,%d) N=%d %s shifts %s" % (M, m1, m2, N, "tuned  " if tune else "untuned",
              " ".join("%+.1e" % (x - e) for x in energies)))
        print("   |t1| %.3e |t2| %.3e  predicted splitting %.4e, found %.4e %.4e" % (
            abs(t[0]), abs(t[1]), np.hypot(*t), ev[1] - ev[0], ev[2] - ev[1]))
        print("   site-0 weights/w predicted %.4f %.4f %.4f  found %s" % (
            a / 2, 1 - a, a / 2, " ".join("%.4f" % x for x in vec[0] ** 2 / w)))
        print("   cluster sum of weight*position/(w*L) predicted %.4f found %.4f" % (
            3.5 * a - 3 * a * a, (vec[0] ** 2 * pos).sum() / w / (N / 2)))
