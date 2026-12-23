# StrongCoulombFourier3D

Three-dimensional proton–proton correlation functions $C(Q_{\rm out},Q_{\rm side},Q_{\rm long})$ with Coulomb and $s$-wave strong final-state interactions for Lévy-stable sources.

The source is a 3D Lévy distribution in the LCMS with an arbitrary symmetric scale matrix $\mathbf R^2$ (including the cross terms $R_{\rm os}^2$, $R_{\rm ol}^2$, $R_{\rm sl}^2$), Lévy index $0<\alpha\le2$, intercept $\lambda$, transverse pair velocity $\beta_T$ (LCMS → PCMS boost) and an optional LCMS emission duration $\tau$.
The Coulomb interaction is exact in all partial waves; the strong interaction acts in the singlet $s$-wave (effective-range expansion, default $f_0=7.82$ fm, $d_0=2.77$ fm), with the finite-range correction.

This is the three-dimensional companion of the one-dimensional code [StrongCoulombFourier](https://github.com/csanadm/StrongCoulombFourier).
If you use it, please cite the papers listed under [Citation](#citation).

## The library

`include/pp_fsi_3d.hpp` is a single-header C++17 library with no external dependencies (OpenMP is optional: compiled with `-fopenmp`, the kernel tabulation, `prepare_source()` and the binned evaluator use all cores, with the same results as the serial code). It provides:

- `pp3d::PP3DMultipole` (method B): the source is expanded in spherical harmonics in its principal-axis frame, and every master integral becomes a one-dimensional integral with source-independent kernels. Kernels are tabulated once (about 0.2 s on 4 cores), a source is prepared in about 1.5 ms, and `evaluate_lcms()` takes about 1 µs per bin.
- `pp3d::PP3DBinnedEvaluator`: method B on a fixed list of bins, for fits (see [Fitting](#fitting)).
- `pp3d::PP3DExact` (method A): direct two-dimensional Fourier-space integrals, without multipole truncation; about 0.05 s per point. Use it as a reference.

```cpp
#include "pp_fsi_3d.hpp"

pp3d::PP3DMultipole calc(2.0, 160.0, 40, 8, 32);   // k* range [MeV/c], N_k, l_max, N_x (the defaults); kernels tabulated once
pp3d::PPParams pp;                                  // f0 = 7.82 fm, d0 = 2.77 fm, finite-range term on
// (R_out, R_side, R_long) [fm], (R_os^2, R_ol^2, R_sl^2) [fm^2], alpha, lambda, beta_T
auto src   = pp3d::Source3D::with_cross_terms(4.5, 3.5, 4.2, 0.0, -4.0, 0.0, 1.45, 0.72, 0.65);
auto cache = calc.prepare_source(src, pp);          // once per parameter set
double C   = calc.evaluate_lcms({Q_out, Q_side, Q_long}, cache).C;   // LCMS Q in MeV/c
```

## Example correlation functions

<img width="720" alt="3D pp correlation function along the out, side and long axes for three Lévy indices" src="paper/figures/pp3d_slices_alpha.png" />

*Output of `make study` and `make figures`: $C$ along the out, side and long axes of the LCMS for $(R_{\rm out},R_{\rm side},R_{\rm long}) = (4.5, 3.5, 4.0)$ fm, $\beta_T = 0.7$, $\lambda = 0.7$ and $\alpha = 1.2$, 1.6, 2.0 (dotted: Coulomb and quantum statistics only, $\alpha = 1.6$). Along the out axis the peak sits at a larger $Q$, mostly because $k^\ast = Q_{\rm out}/(2\gamma_T)$.*

<img width="480" alt="Effect of the cross terms in the out-long and out-side planes" src="paper/figures/pp3d_crossterms_2d.png" />

*Cross terms: $C$ for a source with $R_{\rm os}^2 = 4$ fm² and $R_{\rm ol}^2 = -6$ fm² in the $(Q_{\rm out},Q_{\rm long})$ plane at $Q_{\rm side} = 0$ (a) and in the $(Q_{\rm out},Q_{\rm side})$ plane at $Q_{\rm long} = 0$ (c), and its difference from the same source without cross terms (b, d). Diagonal radii $(4.5, 3.5, 4.0)$ fm, $\alpha = 1.4$, $\lambda = 0.7$, $\beta_T = 0.65$.*

## Fitting

`pp3d::PP3DBinnedEvaluator` takes the list of LCMS bin centres and $\beta_T$ once, and then returns $C$ at all bins for one source per call, which is what a $\chi^2$ or likelihood function needs:

```cpp
pp3d::PP3DMultipole calc(2.0, 160.0, 40, 8, 32);   // k* range must cover all bins (checked)
std::vector<pp3d::Vec3> Q = ...;                    // bin centres (Q_out, Q_side, Q_long) [MeV/c], LCMS
pp3d::PP3DBinnedEvaluator ev(calc, Q, beta_T);      // once per fit

// inside the chi^2 function:
auto src = pp3d::Source3D::with_cross_terms(Ro, Rs, Rl, Ros2, Rol2, Rsl2, alpha, lambda, beta_T);
pp3d::PPParams pp;                                  // f0 and d0 may be fit parameters too
std::vector<double> C = ev.evaluate(src, pp);       // C at every bin, in the order of Q
double chi2 = ev.chi2(src, pp, data, err, norm);    // or this, for a plain chi^2
```

What does not depend on the source is computed in the constructor ($k^\ast$ of each bin, the Coulomb factors, and $Y_{\ell m}(\hat k)$ for sources without cross terms). Bins are folded with $C(-\mathbf Q)=C(\mathbf Q)$, and, when the source has no cross terms, to $(|Q_{\rm out}|,|Q_{\rm side}|,|Q_{\rm long}|)$; the radial sums are done once per distinct $k^\ast$. The result agrees with `evaluate_lcms()` at every bin to $\sim10^{-13}$ (rounding). `make bench` checks this on $46^3 = 97\,336$ bins spanning $\pm150$ MeV/c and times it; on a 4-core machine (defaults $\ell_{\max}=8$, $N_k=40$, $N_x=32$), one call takes:

| source | 1 thread | 4 threads | `evaluate_lcms()` loop, 1 thread |
|---|---|---|---|
| diagonal $\mathbf R^2$ | 5.6 ms | 2.2 ms | 114 ms |
| with cross terms | 9.7 ms | 3.1 ms | 118 ms |

These times include `prepare_source()`. A fit with a few thousand $\chi^2$ calls on $10^5$ bins thus takes seconds.

**Number of threads.** A call is only about a millisecond of work, split evenly among the threads, and it ends when the slowest thread finishes. Using every logical CPU can therefore be slower than using fewer: hyperthreads share a core, efficiency cores are slower, and any other load on the machine stalls one thread and with it the whole call. On a machine with 20 logical CPUs, the fit example below took 2.9 ms per call on 1 thread, 0.74 ms on 12 threads, and 2.3–7 ms on all 20. Try a few values: set `threads` in the fit config, or `OMP_NUM_THREADS` for any program, e.g.

```
for n in 1 4 8 12 16; do OMP_NUM_THREADS=$n ./build/fit3d_minuit2 examples/configs/pp3d.cfg | grep "per call"; done
```

`examples/fit3d_minuit2.cpp` is a complete Minuit2 fit driven by a small config file (`examples/configs/pp3d.cfg`): norm, $\lambda$, $\alpha$, $R_{\rm out}$, $R_{\rm side}$, $R_{\rm long}$, the cross terms, $\tau$, $f_0$ and $d_0$ can each be free or fixed. `make fit_example` makes synthetic data ($40^3$ bins with noise, `examples/make_example_data_3d.cpp`) and fits it; with $R_{\rm os}^2$ free on 27 000 bins, Migrad and Hesse take 452 calls and 1.1 s on 4 cores (5 ms per call on one), and recover the input parameters within their errors. With $\ell_{\max}=6$ and $N_k=28$ (config keys `lmax`, `n_k`) a call costs about half as much, at the accuracy given below. The fitter writes data and model at every bin to `build/fit_pp3d_bins.csv`.

## Layout

```
include/pp_fsi_3d.hpp          the library
tests/test_pp3d.cpp            method A vs. method B accuracy checks and timing benchmark
tests/test_w4_kernel.cpp       W4^(l) kernel of method B vs. a brute-force evaluation of its two-dimensional form
tests/test_binned.cpp          binned evaluator vs. evaluate_lcms() on ~10^5 bins, and timing
examples/fit3d_minuit2.cpp     3D Minuit2 fit (config: examples/configs/pp3d.cfg)
examples/make_example_data_3d.cpp  synthetic 3D data for the fit example
paper/                         everything behind the figures and tables of the paper
  pp3d_physics_study.cpp       slices, approximations, cross-term maps, 3D fit test  -> data/*.csv
  run_validation_table.cpp     3D values for the coordinate-space validation        -> data/validation_cpp.csv
  validate_coord_table.py      independent coordinate-space reference (mpmath)
  finiterange_3d_scan.py       exact 3D Schrödinger-equation finite-range scan      -> data/fr_lge2_3d.csv, fr_limits_3d.csv
  plot_pp3d.py                 figures/*.pdf, *.png from data/
  data/, figures/              the outputs used in the paper
  checks/                      further cross-checks (see checks/README.md)
```

## Building and reproducing

Run from the repository root (needs `g++` or another C++17 compiler; the Python scripts need numpy, matplotlib, mpmath, and scipy for the finite-range scan). The Makefile compiles with OpenMP (`-fopenmp`); `make OMPFLAGS=` builds without it, e.g. with a compiler that lacks it.

```
make            # build into build/
make test       # method A vs. B and benchmark; W4^(l) kernel check (about 10 s)
make bench      # binned evaluator: agreement with evaluate_lcms() and timing
make fit_example                 # synthetic data and its 3D Minuit2 fit (Minuit2 from ROOT: root-config on PATH)
make fit_example MINUIT2_DIR=/path/to/standalone/minuit2   # the same with a standalone Minuit2
make study      # paper/data/*.csv and the 3D fit test
make validate   # coordinate-space validation (slow, a few minutes)
make figures    # paper/figures/
make finiterange
make checks SCF_DIR=/path/to/StrongCoulombFourier   # cross-checks against the 1D code (see below)
make clean
```

`make checks` needs a clone of the one-dimensional code: `git clone https://github.com/csanadm/StrongCoulombFourier` and pass its path as `SCF_DIR` (default: `../StrongCoulombFourier`, next to this repository).

## Accuracy and known limitations

- Method A agrees with an independent coordinate-space calculation to $3\times10^{-5}$ in $C$ for Gaussian sources (with boost and cross terms), and with the converged 1D code to $10^{-5}$ for spherical sources. Its average over the direction of $\mathbf k$ agrees with the 1D code to $10^{-5}$ (`paper/checks/`).
- Method B is exact apart from the truncation of the multipole series at $\ell_{\max}$, which matters for strongly anisotropic sources. Largest $|C_B-C_A|$ at $k^\ast=5$–150 MeV/c along the axes and the diagonal, with the default grid ($N_k=40$, $N_x=32$), $\lambda=1$ and method A with refined quadrature nodes:

  | source (ratio of largest to smallest PCMS principal radius) | $\ell_{\max}=6$ | 8 | 10 | 12 |
  |---|---|---|---|---|
  | spherical, Cauchy | $5\times10^{-6}$ | $5\times10^{-6}$ | $5\times10^{-6}$ | $5\times10^{-6}$ |
  | $(5.0,2.5,3.8)$ fm, cross terms $(3,-2.5,1.5)$ fm², $\beta_T=0.65$, $\alpha=1.4$ (2.8) | $6\times10^{-4}$ | $1.5\times10^{-4}$ | $3\times10^{-5}$ | $4\times10^{-6}$ |
  | $(4.5,3.5,4.0)$ fm, $\beta_T=0.9$, $\alpha=1.4$ (2.9) | $2\times10^{-3}$ | $9\times10^{-4}$ | $4\times10^{-4}$ | $2\times10^{-4}$ |
  | the same with $\alpha=2$ (2.9) | $3\times10^{-3}$ | $1.7\times10^{-3}$ | $9\times10^{-4}$ | $4\times10^{-4}$ |

  The default $\ell_{\max}=8$ gives about $10^{-4}$ for typical sources; for $\beta_T\gtrsim0.8$, where the boosted out radius dominates, raise $\ell_{\max}$ to 10–12. The cost grows with the number of modes, $(\ell_{\max}/2+1)(\ell_{\max}/2+2)/2$: 10, 15, 21, 28 for $\ell_{\max}=6$, 8, 10, 12.
- The kernels $W_4^{(\ell)}$ of method B are computed from a single integral, with the angular integral done in closed form (Legendre functions of the second kind; `eval_W4_multipole()`). They agree with a brute-force evaluation of the two-dimensional form to $3\times10^{-11}$ for $\ell\le12$ (`tests/test_w4_kernel.cpp`, part of `make test`). Until 14 Dec 2026 they were tabulated with a 16-node quadrature in $\mu$, which was inaccurate at the nodes closest to $\xi=1$; with the new tables $C$ changed by at most $3\times10^{-6}$.
- The constructor of `PP3DMultipole` accepts even $\ell_{\max}\le16$ and $2\le N_k\le64$, and throws otherwise. The $12\times12$ angular quadrature of `prepare_source()` does not resolve higher source multipoles: without this limit the error of $C$ would grow to $5\times10^{-4}$ at $\ell_{\max}=20$ and to $O(0.1)$ at 32.
- With an emission duration ($\tau>0$) the source is even in each principal axis only if $\mathbf R^2$ is diagonal. `PP3DMultipole` (and so `PP3DBinnedEvaluator` and the fit example) therefore throws when $\tau>0$ is combined with cross terms. `PP3DExact` handles this case (slowly): there, $f_s$ and $D(\mathbf 0)$ are averaged over the full sphere of directions. Since the $\tau$ term $|\gamma_T\beta_T\tau q_{\rm out}|^\alpha$ has a kink, both methods converge more slowly for $\tau>0$: expect a few $10^{-4}$.
- `PP3DMultipole` clamps $k^\ast$ to the range given in the constructor; choose the range to cover all bins. `PP3DBinnedEvaluator` refuses bins above the range.
- The finite-range term is reliable only above a minimal source size that depends on $\alpha$ (see the paper). Its direction-dependent ($\ell\ge2$) parts are neglected; they are at most $3.1\times10^{-5}$ for a Cauchy source with radii $(4.5,3.0,3.8)$ fm and reach $2.5\times10^{-4}$ only for a compact one, $(3.0,1.5,2.0)$ fm (`paper/data/fr_lge2_3d.csv`).

## Citation

If you use this code, please cite these two papers:

- M. Nagy, M. Csanád, *Three-dimensional proton–proton femtoscopy: direction dependence of final-state-interaction effects*, [arXiv:2612.36996](https://arxiv.org/abs/2612.36996): the three-dimensional calculation (this code); supplementary material with the derivations: [doi:10.5281/zenodo.25201669](https://doi.org/10.5281/zenodo.25201669)
- M. Nagy, F. Fejes, D. Kincses, M. Csanád, *Coulomb and strong interactions in femtoscopy: a Fourier-space calculation for identical and non-identical pairs*, [arXiv:2612.35081](https://arxiv.org/abs/2612.35081): the one-dimensional calculation with the strong interaction, which this code extends (code: [StrongCoulombFourier](https://github.com/csanadm/StrongCoulombFourier))

## Previous papers

The method builds on these earlier papers and codes:

- D. Kincses, M. Nagy, M. Csanád, [*Phys. Rev. C* **102**, 064912 (2020)](https://doi.org/10.1103/PhysRevC.102.064912), [arXiv:1912.01381](https://arxiv.org/abs/1912.01381): Coulomb and strong interactions for Lévy sources, numerical ("brute-force") calculation (code: [StrongCoulombLevyBEC](https://github.com/csanadm/StrongCoulombLevyBEC))
- M. Nagy, A. Purzsa, M. Csanád, D. Kincses, [*Eur. Phys. J. C* **83**, 1015 (2023)](https://doi.org/10.1140/epjc/s10052-023-12161-y), [arXiv:2308.10745](https://arxiv.org/abs/2308.10745): the Fourier-space method, one-dimensional, Coulomb interaction only (code: [CoulCorrLevyIntegral](https://github.com/csanadm/CoulCorrLevyIntegral))
- M. Nagy, M. Csanád, D. Kincses, [*Eur. Phys. J. C* **86**, 560 (2026)](https://doi.org/10.1140/epjc/s10052-026-15776-z), [arXiv:2601.19626](https://arxiv.org/abs/2601.19626): the Fourier-space method for non-spherical sources in three dimensions, Coulomb interaction only (code: [FemtoLevy3D](https://github.com/csanadm/FemtoLevy3D))

## License

MIT, see [LICENSE](LICENSE).
