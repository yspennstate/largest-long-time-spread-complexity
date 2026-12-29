"""Compare the order N^2 construction with Lanczos using full reorthogonalisation; bench.py times them."""
import numpy as np

from fastkrylov import Chain, jacobi_from_spectrum, large_sieve_bound


def reference(E, w):
    """Lanczos in the eigenbasis with two full reorthogonalisation passes (order N^3)."""
    N = len(E)
    w = w / w.sum()
    Q = np.zeros((N, N))
    Q[:, 0] = np.sqrt(w)
    a, b = np.zeros(N), np.zeros(N - 1)
    for n in range(N):
        v = E * Q[:, n]
        a[n] = Q[:, n] @ v
        if n == N - 1:
            break
        for _ in range(2):
            v -= Q[:, :n + 1] @ (Q[:, :n + 1].T @ v)
        b[n] = np.linalg.norm(v)
        Q[:, n + 1] = v / b[n]
    return a, b, Q


def spectra(N, rng):
    g = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    gue = np.linalg.eigvalsh((g + g.conj().T) / 2) / np.sqrt(N)
    yield "unitary ensemble, equal weights", gue, np.ones(N)
    yield "unitary ensemble, random state", gue, rng.exponential(size=N)
    yield "independent levels", np.sort(rng.uniform(-2, 2, N)), np.ones(N)
    yield "equally spaced", np.linspace(-2, 2, N), np.ones(N)


def main():
    rng = np.random.default_rng(3)
    print("agreement at N = 300: largest difference from the order N^3 method")
    for name, E, w in spectra(300, rng):
        a0, b0, Q = reference(E, w)
        a1, b1 = jacobi_from_spectrum(E, w)
        times = np.array([1.0, 10.0, 100.0, 1000.0])
        chain = Chain(E, w)
        phase = np.exp(-1j * np.outer(E, times))
        psi = Q.T @ (np.sqrt(w / w.sum())[:, None] * phase)
        K0 = np.arange(len(E)) @ (np.abs(psi) ** 2)
        print(f"  {name:32s} a {np.max(np.abs(a0 - a1)):.1e}  b {np.max(np.abs(b0 - b1)):.1e}  "
              f"K {np.max(np.abs(K0 - chain.complexity(times))):.1e}")

    print("large sieve bound against the Krylov basis (equally spaced, N = 200)")
    E = np.linspace(-2, 2, 200)
    w = np.ones(200)
    chain = Chain(E, w)
    for T in (100.0, 1000.0, 100000.0):
        ts = np.linspace(0, T, 4001 if T < 1e4 else 20001)
        avg = np.trapezoid(chain.complexity(ts), ts) / T
        print(f"  T = {T:8.0f}  average {avg:7.2f}  bound {float(large_sieve_bound(E, w, T)):7.2f}")


if __name__ == "__main__":
    main()
