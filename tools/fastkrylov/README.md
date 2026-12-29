# Spread complexity from levels and weights in order N^2

The Krylov basis of a state with weights `w_a` on levels `E_a` turns the Hamiltonian into the Jacobi
matrix of the measure `sum_a w_a delta(E - E_a)`. So the Lanczos coefficients need only the levels and
the weights, not the matrix and not the basis vectors. `fastkrylov.py` finds them with the
Rutishauser-Kahan-Pal-Walker algorithm (W. B. Gragg and W. J. Harrod, *Numer. Math.* 44 (1984) 317),
running its two nested loops along anti-diagonals so that numpy does the inner work.

```python
import numpy as np
from fastkrylov import Chain

levels = np.sort(np.random.default_rng(0).uniform(-2, 2, 1000))
chain = Chain(levels, np.ones(1000))          # equal weights
K = chain.complexity(np.linspace(0, 500, 200))
plateau = chain.long_time_average()
```

Needs numpy and scipy.

## Measured

CPU seconds, one thread, best of three, for the Jacobi coefficients (`bench.py`, output in `bench.out`).
The comparison is Lanczos in the eigenbasis with two full reorthogonalisation passes.

| N    | this code | full reorthogonalisation |
|------|-----------|--------------------------|
| 500  | 0.12      | 0.19                     |
| 1000 | 0.41      | 2.44                     |
| 2000 | 0.77      | 17.17                    |
| 4000 | 2.91      | not run                  |

At N = 300 the two agree to `6e-14` in the coefficients and `2e-12` in `K(t)` on four kinds of
spectrum (`test_fastkrylov.py`, output in `test_fastkrylov.out`).

## Limits

Levels must be distinct and weights positive. The complexity itself still needs the eigenvectors of the
Jacobi matrix, which scipy finds in order N^2, and one N by N matrix product per block of times.
`large_sieve_bound` is a lower bound for the time average in every orthonormal basis; it is weak when
two levels are very close.
