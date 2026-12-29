"""Two resonances at once (J = 2): two tuned couplings per resonator, K = 3.  Run from this folder."""
import io
import itertools

import numpy as np
from scipy.optimize import root

src = io.open("limit_check.py", encoding="utf-8").read().split("# the resonance of H'")[0]
exec(src)                                    # media, walls' alphabet, eig() and bound()

# a resonator with two positive resonances in the gap, well separated, both seen from site 0
best = None
for cand in itertools.product((0.3, 0.45, 0.6, 0.8, 1.0), repeat=4):
    ev, vec = eig(list(cand) + q(150), (0.06, V - U - 0.05))
    idx = [k for k in range(len(ev)) if vec[0, k] ** 2 > 0.04]
    if len(idx) == 2 and ev[idx[1]] - ev[idx[0]] > 0.15:
        score = min(vec[0, k] ** 2 for k in idx)
        if best is None or score > best[0]:
            best = (score, list(cand), [ev[k] for k in idx], [vec[0, k] ** 2 for k in idx])
_, R, es, ws = best
print("R =", R, " resonances", ["%.6f" % x for x in es], " site-0 weights", ["%.4f" % x for x in ws])


def tuned(p):
    return [R[0] + p[0], R[1] + p[1]] + R[2:]


def walls(M, m1, m2):
    return q(M) + q(m1, U1) + q(M)[::-1], q(M) + q(m2, U1) + q(M)[::-1]


def well(w1, w2, p, n):
    far, r = 60, tuned(p)
    if n == 0:
        return r + w1 + q(far)[::-1], 0
    if n == 2:
        left = q(far) + w2 + r[::-1]
        return left, len(left)
    left = q(far) + w1 + r[::-1] + [C]
    return left + [C] + r + w2 + q(far)[::-1], len(left)


def test(M, m1, m2, tune):
    w1, w2 = walls(M, m1, m2)
    ps = []
    for n in range(3):
        if not tune:
            ps.append(np.zeros(2))
            continue

        def f(p, n=n):
            b, c = well(w1, w2, p, n)
            return [bound(b, c, e)[0] - e for e in es]
        sol = root(f, [0.0, 0.0], tol=1e-14)
        assert max(abs(np.array(f(sol.x)))) < 1e-12, sol.message
        ps.append(sol.x)
    r0, r1, r2 = tuned(ps[0]), tuned(ps[1]), tuned(ps[2])
    b = r0 + w1 + r1[::-1] + [C]
    sites = [0, len(b)]
    b += [C] + r1 + w2 + r2[::-1]
    sites.append(len(b))
    N = len(b) + 1
    pos = np.arange(N)
    print("M=%d N=%d %s largest tuning %.1e" % (M, N, "tuned  " if tune else "untuned", max(abs(p).max() for p in ps)))
    for e, w in zip(es, ws):
        chis = []
        for n in range(3):
            bw, c = well(w1, w2, ps[n], n)
            v = bound(bw, c, e)[1]
            chi = np.zeros(N)
            lo = sites[n - 1] + 1 if n > 0 else 0
            hi = sites[n + 1] if n < 2 else N
            chi[lo:hi] = v[lo + c - sites[n]:hi + c - sites[n]]
            chis.append(chi / np.linalg.norm(chi))
        t = [b[x] * (chis[n][x] * chis[n + 1][x + 1] - chis[n][x + 1] * chis[n + 1][x])
             for n, x in ((0, sites[1] // 2), (1, (sites[1] + sites[2]) // 2))]
        a = t[0] ** 2 / (t[0] ** 2 + t[1] ** 2)
        ev, vec = eig(b, (e - 0.05, e + 0.05))
        order = np.argsort(np.abs(ev - e))[:3]
        order = order[np.argsort(ev[order])]
        ev, vec = ev[order], vec[:, order]
        print("   e=%.4f weights/w predicted %.3f %.3f %.3f found %s | weight*position predicted %.3f found %.3f" % (
            e, a / 2, 1 - a, a / 2, " ".join("%.3f" % x for x in vec[0] ** 2 / w), 3.5 * a - 3 * a * a,
            (vec[0] ** 2 * (pos[:, None] * vec ** 2).sum(axis=0)).sum() / w / (N / 2)))


for M in (4, 6, 8):
    for tune in (False, True):
        test(M, 1, 2, tune)
