# A normalization correction and joint root limits for triangles in negative-offset preferential attachment

Zenodo: [doi:10.5281/zenodo.24727432](https://doi.org/10.5281/zenodo.24727432) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

For the sequential affine preferential attachment multigraph started from two vertices joined by $m \ge 2$ parallel edges with negative offset $\delta \in (-m, 0)$, the printed root-triangle normalization omits the explicit Gamma factor
$$C = \frac{\Gamma(2\beta)\Gamma(2\beta + 1/c)}{\Gamma(\beta)\Gamma(\beta + 1/c)}, \qquad a = m + \delta,\; c = 2m + \delta,\; \beta = \frac{a}{c}.$$
This paper establishes a counterexample to the unadjusted normalization at $m = 2$, $\delta = -1$ ($C = 1/\Gamma(1/3) < 4/9 < 1$) without assuming uniform integrability, proves full $L^1(\ell^1)$ convergence of the root-resolved triangle vector after restoring $C$ (yielding joint convergence in probability of the root count, all root ratios, and the total count), and shows that ratio convergence cannot in general be strengthened to $L^1$ and that the limiting root variable and ratio sequence are dependent.

## Contents

- `main.tex` / [`main.pdf`](main.pdf): Full paper in `amsart` format.
- `figures/`: Vector PDF figures (`fig1_gamma_scale_factor_surface.pdf`, `fig2_finite_n_root_triangle_ratios.pdf`, `fig3_ell1_tail_decay_and_joint_convergence.pdf`).
- `verify_exact.py`: Standalone exact-rational and arbitrary-precision Python verification suite (2,160 exact sequential histories, 70-digit Gamma-product checks, conditional overlap variance checks, and deterministic mean evaluations through $n = 10^6$).

## Reproducing checks

```bash
python verify_exact.py
pdflatex main.tex && pdflatex main.tex
```
