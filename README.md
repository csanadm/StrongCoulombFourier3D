# StrongCoulombFourier3D

Three-dimensional proton–proton correlation functions $C(Q_{\rm out},Q_{\rm side},Q_{\rm long})$ with Coulomb and $s$-wave strong final-state interactions for Lévy-stable sources.

The source is a 3D Lévy distribution in the LCMS with an arbitrary symmetric scale matrix $\mathbf R^2$ (including the cross terms $R_{\rm os}^2$, $R_{\rm ol}^2$, $R_{\rm sl}^2$), Lévy index $0<\alpha\le2$, intercept $\lambda$, transverse pair velocity $\beta_T$ (LCMS → PCMS boost) and an optional LCMS emission duration $\tau$.
The Coulomb interaction is exact in all partial waves; the strong interaction acts in the singlet $s$-wave (effective-range expansion, default $f_0=7.82$ fm, $d_0=2.77$ fm), with the finite-range correction.

This is the three-dimensional companion of the one-dimensional code [StrongCoulombFourier](https://github.com/csanadm/StrongCoulombFourier).
If you use it, please cite the papers listed under [Papers to cite](#papers-to-cite).

## The library

`include/pp_fsi_3d.hpp` is a single-header C++17 library with no external dependencies (OpenMP is optional: compiled with `-fopenmp`, the kernel tabulation, `prepare_source()` and the binned evaluator use all cores, with the same results as the serial code). It provides:

- `pp3d::PP3DMultipole` (method B): the source is expanded in spherical harmonics in its principal-axis frame, and every master integral becomes a one-dimensional integral with source-independent kernels. Kernels are tabulated once (about 0.5 s on 4 cores), a source is prepared in 1–2 ms, and `evaluate_lcms()` takes about 1 µs per bin.
- `pp3d::PP3DBinnedEvaluator`: method B on a fixed list of bins, for fits (see [Fitting](#fitting)).
- `pp3d::PP3DExact` (method A): direct two-dimensional Fourier-space integrals, without multipole truncation; about 0.05 s per point. Use it as a reference.

```cpp
#include "pp_fsi_3d.hpp"

pp3d::PP3DMultipole calc(2.0, 160.0, 28, 6, 32);   // k* range [MeV/c], N_k, l_max, N_x; kernels tabulated once
pp3d::PPParams pp;                                  // f0 = 7.82 fm, d0 = 2.77 fm, finite-range term on
// (R_out, R_side, R_long) [fm], (R_os^2, R_ol^2, R_sl^2) [fm^2], alpha, lambda, beta_T
auto src   = pp3d::Source3D::with_cross_terms(4.5, 3.5, 4.2, 0.0, -4.0, 0.0, 1.45, 0.72, 0.65);
auto cache = calc.prepare_source(src, pp);          // once per parameter set
double C   = calc.evaluate_lcms({Q_out, Q_side, Q_long}, cache).C;   // LCMS Q in MeV/c
```

## Example correlation functions

<img width="720" alt="3D pp correlation function along the out, side and long axes for three Lévy indices" src="paper/figures/pp3d_slices_alpha.png" />

*Output of `make study` and `make figures`: $C$ along the out, side and long axes of the LCMS for $(R_{\rm out},R_{\rm side},R_{\rm long}) = (4.5, 3.5, 4.0)$ fm, $\beta_T = 0.7$, $\lambda = 0.7$ and $\alpha = 1.2$, 1.6, 2.0 (dotted: Coulomb and quantum statistics only, $\alpha = 1.6$). Along the out axis the peak sits at a larger $q$, because $k^\ast = q_{\rm out}/(2\gamma_T)$.*

<img width="480" alt="Effect of the cross terms in the out-long and out-side planes" src="paper/figures/pp3d_crossterms_2d.png" />

*Cross terms: $C$ for a source with $R_{\rm os}^2 = 4$ fm² and $R_{\rm ol}^2 = -6$ fm² in the $(q_{\rm out},q_{\rm long})$ plane at $q_{\rm side} = 0$ (a) and in the $(q_{\rm out},q_{\rm side})$ plane at $q_{\rm long} = 0$ (c), and its difference from the same source without cross terms (b, d). Diagonal radii $(4.5, 3.5, 4.0)$ fm, $\alpha = 1.4$, $\lambda = 0.7$, $\beta_T = 0.65$.*

## Fitting

`pp3d::PP3DBinnedEvaluator` takes the list of LCMS bin centres and $\beta_T$ once, and then returns $C$ at all bins for one source per call, which is what a $\chi^2$ or likelihood function needs:

```cpp
pp3d::PP3DMultipole calc(2.0, 160.0, 28, 6, 32);   // k* range must cover all bins (checked)
std::vector<pp3d::Vec3> Q = ...;                    // bin centres (Q_out, Q_side, Q_long) [MeV/c], LCMS
pp3d::PP3DBinnedEvaluator ev(calc, Q, beta_T);      // once per fit

// inside the chi^2 function:
auto src = pp3d::Source3D::with_cross_terms(Ro, Rs, Rl, Ros2, Rol2, Rsl2, alpha, lambda, beta_T);
pp3d::PPParams pp;                                  // f0 and d0 may be fit parameters too
std::vector<double> C = ev.evaluate(src, pp);       // C at every bin, in the order of Q
double chi2 = ev.chi2(src, pp, data, err, norm);    // or this, for a plain chi^2
```

What does not depend on the source is computed in the constructor ($k^\ast$ of each bin, the Coulomb factors, and $Y_{\ell m}(\hat k)$ for sources without cross terms). Bins are folded with $C(-\mathbf Q)=C(\mathbf Q)$, and, when the source has no cross terms, to $(|Q_{\rm out}|,|Q_{\rm side}|,|Q_{\rm long}|)$; the radial sums are done once per distinct $k^\ast$. The result agrees with `evaluate_lcms()` at every bin to $\sim10^{-13}$ (rounding). `make bench` checks this on $46^3 = 97\,336$ bins spanning $\pm150$ MeV/c and times it; on a 4-core machine, one call takes:

| source | 1 thread | 4 threads | `evaluate_lcms()` loop, 1 thread |
|---|---|---|---|
| diagonal $\mathbf R^2$ | 3.1 ms | 1.1 ms | 73 ms |
| with cross terms | 6.2 ms | 1.8 ms | 73 ms |

These times include `prepare_source()`. A fit with a few thousand $\chi^2$ calls on $10^5$ bins thus takes seconds.

**Number of threads.** A call is only about a millisecond of work, split evenly among the threads, and it ends when the slowest thread finishes. Using every logical CPU can therefore be slower than using fewer: hyperthreads share a core, efficiency cores are slower, and any other load on the machine stalls one thread and with it the whole call. On a machine with 20 logical CPUs, the fit example below took 2.9 ms per call on 1 thread, 0.74 ms on 12 threads, and 2.3–7 ms on all 20. Try a few values: set `threads` in the fit config, or `OMP_NUM_THREADS` for any program, e.g.

```
for n in 1 4 8 12 16; do OMP_NUM_THREADS=$n ./build/fit3d_minuit2 examples/configs/pp3d.cfg | grep "per call"; done
```

`examples/fit3d_minuit2.cpp` is a complete Minuit2 fit driven by a small config file (`examples/configs/pp3d.cfg`): norm, $\lambda$, $\alpha$, $R_{\rm out}$, $R_{\rm side}$, $R_{\rm long}$, the cross terms, $\tau$, $f_0$ and $d_0$ can each be free or fixed. `make fit_example` makes synthetic data ($40^3$ bins with noise, `examples/make_example_data_3d.cpp`) and fits it; with $R_{\rm os}^2$ free on 27 000 bins, Migrad and Hesse take 436 calls and 0.5 s on 4 cores (3 ms per call on one), and recover the input parameters within their errors. The fitter writes data and model at every bin to `build/fit_pp3d_bins.csv`.

## Layout

```
include/pp_fsi_3d.hpp          the library
tests/test_pp3d.cpp            method A vs. method B accuracy checks and timing benchmark
tests/test_binned.cpp          binned evaluator vs. evaluate_lcms() on ~10^5 bins, and timing
examples/fit3d_minuit2.cpp     3D Minuit2 fit (config: examples/configs/pp3d.cfg)
examples/make_example_data_3d.cpp  synthetic 3D data for the fit example
paper/                         everything behind the figures and tables of the paper
  pp3d_physics_study.cpp       slices, approximations, cross-term maps, 3D fit test  -> data/*.csv
  run_validation_table.cpp     3D values for the coordinate-space validation        -> data/validation_cpp.csv
  validate_coord_table.py      independent coordinate-space reference (mpmath)
  finiterange_3d_scan.py       exact 3D Schrödinger-equation finite-range scan      -> data/fr_limits_3d.csv
  plot_pp3d.py                 figures/*.pdf, *.png from data/
  data/, figures/              the outputs used in the paper
  checks/                      further cross-checks (see checks/README.md)
```

## Building and reproducing

Run from the repository root (needs `g++` or another C++17 compiler; the Python scripts need numpy, matplotlib, mpmath, and scipy for the finite-range scan). The Makefile compiles with OpenMP (`-fopenmp`); `make OMPFLAGS=` builds without it, e.g. with a compiler that lacks it.

```
make            # build into build/
make test       # method A vs. B and benchmark
make bench      # binned evaluator: agreement with evaluate_lcms() and timing
make fit_example                 # synthetic data and its 3D Minuit2 fit (Minuit2 from ROOT: root-config on PATH)
make fit_example MINUIT2_DIR=/path/to/standalone/minuit2   # the same with a standalone Minuit2
make study      # paper/data/*.csv and the 3D fit test
make validate   # coordinate-space validation (slow, a few minutes)
make figures    # paper/figures/
make finiterange
make checks SCF_DIR=/path/to/StrongCoulombFourier   # cross-checks against the 1D code
make clean
```

## Accuracy and known limitations

- The calculation agrees with an independent coordinate-space calculation, and its average over the direction of the relative momentum agrees with the 1D code, to a few $10^{-4}$ in $C$.
- Near the peak of $C$ ($k^\ast\approx20$ MeV/c), the accuracy is limited to about $3\times10^{-4}$ by the quadrature of the kernels $W_3$ and $W_4$. Using the kernels of the 1D code would bring it to about $10^{-4}$.
- `PP3DMultipole` assumes that the source is even in each principal axis. With an emission duration ($\tau>0$) **and** cross terms this does not hold, and the result is not correct; use diagonal $\mathbf R^2$ with $\tau>0$, or `PP3DExact`.
- `PP3DMultipole` clamps $k^\ast$ to the range given in the constructor; choose the range to cover all bins. `PP3DBinnedEvaluator` refuses bins above the range.
- The finite-range term is reliable only above a minimal source size that depends on $\alpha$ (see the paper).

## Papers to cite

If you use this code, please cite:

- D. Kincses, M. Nagy, M. Csanád, *Phys. Rev. C* **102**, 064912 (2020), arXiv:1912.01381
- M. Nagy, A. Purzsa, M. Csanád, D. Kincses, *Eur. Phys. J. C* **83**, 1015 (2023), arXiv:2308.10745
- M. Nagy, M. Csanád, D. Kincses, *Eur. Phys. J. C* **86**, 560 (2026), arXiv:2601.19626
- M. Nagy, F. Fejes, D. Kincses, M. Csanád, arXiv:XXXX.XXXXX (one-dimensional code, [StrongCoulombFourier](https://github.com/csanadm/StrongCoulombFourier))
- M. Nagy, M. Csanád, arXiv:XXXX.XXXXX (this code)

## License

To be decided.
