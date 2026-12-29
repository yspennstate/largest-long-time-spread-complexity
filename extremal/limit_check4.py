"""Section 2 of NOTE_limit.md: H' = random word R then a random cell Q repeated; how much of the site-0 weight
lies on the bands of Q?  Couplings uniform on [0.3, 1].  Weight on eigenvalues with |tr T_Q(E)| <= 2, averaged over
draws, for growing period p; also the weight with |E| <= 0.05.  Seed 1."""
import numpy as np
from scipy.linalg import eigh_tridiagonal

rng = np.random.default_rng(1)
L, total, draws = 40, 2400, 12
for p in (4, 16, 64, 256):
    band, low = [], []
    for _ in range(draws):
        R, Q = rng.uniform(0.3, 1, L), rng.uniform(0.3, 1, p)
        b = np.concatenate([R, np.tile(Q, (total - L) // p + 1)])[:total]
        E, v = eigh_tridiagonal(np.zeros(total + 1), b)
        w = v[0] ** 2
        T = np.zeros((2, 2, len(E)))
        T[0, 0] = T[1, 1] = 1
        big = np.zeros(len(E))                      # log of the scale taken out of T
        for n in range(p):
            c = Q[n]
            T = np.stack([(E * T[0] - T[1]) / c, c * T[0]])
            s = np.abs(T).max(axis=(0, 1))
            T /= s
            big += np.log(s)
        tr = np.abs(T[0, 0] + T[1, 1])
        inside = np.log(np.maximum(tr, 1e-300)) + big <= np.log(2)
        near = np.abs(E) <= 0.05
        band.append(w[inside & ~near].sum())
        low.append(w[near].sum())
    print("p=%4d  mean weight on bands %.4f (largest draw %.4f)  near zero %.4f" % (
        p, np.mean(band), max(band), np.mean(low)))
