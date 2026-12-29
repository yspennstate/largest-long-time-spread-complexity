"""Section 5 of NOTE_limit.md: choose wall compositions so that BOTH resonances see the same three-site chain.

Target a = t1^2/(t1^2+t2^2) = 0.85 at both energies, i.e. log|t1/t2| = 0.867 (weights .425/.150/.425).
Walls use three media in different numbers.  Run from this folder.
"""
import io
import itertools

import numpy as np

src = io.open("limit_check2.py", encoding="utf-8").read().split("for M in (4, 6, 8):")[0]
exec(src)

MEDIA = ((0.3, 1.0), (0.36, 1.0), (0.3, 0.9))


def cells(m, u, v):
    return [u, v] * m


def wall(M, ms):
    middle = []
    for m, (u, v) in zip(ms, MEDIA):
        middle += cells(m, u, v)
    return q(M) + middle + q(M)[::-1]


def walls(M, m1, m2):
    return wall(M, m1), wall(M, m2)


def tunnel(w, e):
    """|Wronskian| of the two resonator states across the wall w (untuned)."""
    r = tuned([0.0, 0.0])
    left = r + w + q(60)[::-1]
    v = bound(left, 0, e)[1]
    n = len(r + w + r[::-1]) + 1
    chi = v[:n]
    other = chi[::-1]
    b = r + w + r[::-1]
    x = n // 2
    y = len(r) + len(w) // 2
    other = np.zeros(n)
    right = q(60) + w + r[::-1]
    u = bound(right, len(right), e)[1]
    other[:] = u[-n:]
    return abs(b[y] * (chi[y] * other[y + 1] - chi[y + 1] * other[y]))


M, target = 3, 0.5 * np.log(0.85 / 0.15)
combos = list(itertools.product(range(6), repeat=3))
logs = np.array([[np.log(tunnel(wall(M, ms), e)) for e in es] for ms in combos])
diff = logs[:, None, :] - logs[None, :, :] - target            # wall 1 minus wall 2, both energies
err = np.abs(diff).max(axis=2)
size = np.array([sum(c) for c in combos])
err_pen = err + 0.002 * (size[:, None] + size[None, :])        # prefer short walls
i, j = np.unravel_index(np.argmin(err_pen), err.shape)
print("wall 1 cells", combos[i], " wall 2 cells", combos[j], " log ratio error per energy", np.round(diff[i, j], 3))
for M in (3, 4, 5):
    test(M, combos[i], combos[j], True)
