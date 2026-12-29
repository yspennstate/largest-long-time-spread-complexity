# How large can the long-time spread complexity be?

Yitzchak Shmalo

[largest-long-time-spread-complexity.pdf](largest-long-time-spread-complexity.pdf) is the paper and
[largest-long-time-spread-complexity.tex](largest-long-time-spread-complexity.tex) its source.

## Abstract

A quantum state which starts at one end of its Krylov chain has a mean position, the spread
complexity, whose long-time average is often found near half the dimension N of the chain or below.
We show that over all Hamiltonians with N levels and all states the largest value of this average is
N - (4/3) sqrt(N) + O(1). The upper bound holds for the mean position in every orthonormal basis
which begins with the state. It is reached by the Krylov basis of a geometrically spaced spectrum,
with the weight of the state spread linearly over about 2 sqrt(N) levels. In the language of quantum
walks, a walker released at the end of a weighted path can on average be found almost at the other
end. The same value is approached without any weights: on rooted trees in which all vertices of a
generation have the same number of children. If instead the couplings of the chain are confined to
[r,1] with r < 1 and there are no on-site energies, the largest average is still (1-o(1))N, although
it equals (N-1)/2 when all couplings are equal.

## Running

Python 3 with numpy and scipy. The figures are TikZ files written into `figs/`.

| run | from | makes |
|---|---|---|
| `python figures.py` | this folder | the figures of the first sections |
| `python figures_bounded.py` | this folder | the figures of the section on bounded couplings |
| `python extremal/<name>.py` | this folder | numerical checks; the printed output is in the `.out` file of the same name |

`tools/fastkrylov/` computes the Krylov basis from levels and weights in order N^2 operations.
