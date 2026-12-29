"""CPU seconds (best of three) for the two constructions of the Jacobi matrix."""
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from fastkrylov import jacobi_from_spectrum
from test_fastkrylov import reference


def cpu(f, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.process_time()
        f(*args)
        best = min(best, time.process_time() - t)
    return best


rng = np.random.default_rng(3)
print("CPU seconds, one thread, best of three")
for N in (500, 1000, 2000, 4000):
    E = np.sort(rng.uniform(-2, 2, N))
    w = rng.exponential(size=N)
    line = f"  N = {N:5d}  order N^2: {cpu(jacobi_from_spectrum, E, w):6.2f}"
    if N <= 2000:
        line += f"  order N^3: {cpu(reference, E, w, repeat=3 if N < 2000 else 1):7.2f}"
    print(line, flush=True)
