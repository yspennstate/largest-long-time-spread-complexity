"""Check of the two bounds on the long-time average of spread complexity, in 1500-digit arithmetic.

    N levels, weights w_j.  P_n = sum_j w_j^2 p_n(E_j)^2,  Kbar = sum_n n P_n.
    upper:  N-1-Kbar >= M - M(M+1)(2M+1) / (24 (N-1-M))   for every integer 0 <= M < N-1
    lower:  k levels within eps of each other with weight 1/k each, the other N-k with total weight delta,
            eps much smaller than delta: Kbar -> (1-1/k)(N-k/2)

    python check.py
"""
import random
from decimal import Decimal as D
from decimal import getcontext

getcontext().prec = 1500


def kbar(E, w):
    """Lanczos on functions over the levels, two passes of Gram-Schmidt, then sum_n n P_n"""
    N = len(E)
    s = sum(w)
    w = [x / s for x in w]
    basis = [[D(1)] * N]
    for n in range(1, N):
        v = [E[j] * basis[n - 1][j] for j in range(N)]
        for _ in range(2):
            for q in basis:
                c = sum(w[j] * q[j] * v[j] for j in range(N))
                v = [v[j] - c * q[j] for j in range(N)]
        norm = sum(w[j] * v[j] * v[j] for j in range(N)).sqrt()
        basis.append([x / norm for x in v])
    P = [sum(w[j] * w[j] * q[j] * q[j] for j in range(N)) for q in basis]
    assert abs(sum(P) - 1) < D("1e-100"), sum(P)
    return sum(n * p for n, p in enumerate(P))


def upper_deficit(N):
    return max(D(M) - D(M * (M + 1) * (2 * M + 1)) / D(24 * (N - 1 - M)) for M in range(N - 1))


def cluster(N, k, delta, eps):
    E = [eps * i for i in range(k)] + [(-1) ** j * (D("0.5") + D(j) / (2 * N)) for j in range(N - k)]
    w = [(1 - delta) / k] * k + [delta / (N - k)] * (N - k)
    return E, w


if __name__ == "__main__":
    print("cluster construction")
    for N, k in [(12, 4), (20, 6), (32, 8), (50, 10)]:
        value = kbar(*cluster(N, k, D("1e-12"), D("1e-60")))
        target = (1 - 1 / D(k)) * (N - D(k) / 2)
        print("N=%-3d k=%-3d Kbar=%.8f  (1-1/k)(N-k/2)=%.8f  Kbar/N=%.3f  deficit N-1-Kbar=%.4f >= bound %.4f"
              % (N, k, value, target, value / N, N - 1 - value, upper_deficit(N)))
    print("random levels and weights against the upper bound")
    rng = random.Random(5)
    worst = None
    for trial in range(300):
        N = rng.randrange(3, 14)
        E = sorted(D(rng.random()) for _ in range(N))
        w = [D(rng.random()) ** rng.choice([1, 3, 10]) + D("1e-12") for _ in range(N)]
        slack = (N - 1 - kbar(E, w)) - upper_deficit(N)
        assert slack >= 0, (N, slack)
        worst = slack if worst is None else min(worst, slack)
    print("300 cases, no violation, smallest slack %.4f" % worst)
    print("bound on the deficit over sqrt(N): " + ", ".join(
        "N=%d %.4f" % (N, upper_deficit(N) / D(N).sqrt()) for N in (100, 10000, 1000000 // 1000)))
