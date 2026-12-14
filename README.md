# StrongCoulombFourier3D

Three-dimensional proton–proton correlation functions $C(Q_{\rm out},Q_{\rm side},Q_{\rm long})$ with Coulomb and $s$-wave strong final-state interactions for Lévy-stable sources.

The source is a 3D Lévy distribution in the LCMS with an arbitrary symmetric scale matrix $\mathbf R^2$ (including the cross terms $R_{\rm os}^2$, $R_{\rm ol}^2$, $R_{\rm sl}^2$), Lévy index $0<\alpha\le2$, intercept $\lambda$, transverse pair velocity $\beta_T$ (LCMS → PCMS boost) and an optional LCMS emission duration $\tau$.
The Coulomb interaction is exact in all partial waves; the strong interaction acts in the singlet $s$-wave (effective-range expansion, default $f_0=7.82$ fm, $d_0=2.77$ fm), with the finite-range correction.

This is the three-dimensional companion of the one-dimensional code [StrongCoulombFourier](https://github.com/csanadm/StrongCoulombFourier).
Paper: M. Nagy, M. Csanád, *Three-dimensional proton–proton femtoscopy with Lévy sources: direction dependence of the final-state interaction*, in preparation.

## The library

`include/pp_fsi_3d.hpp` is a single-header C++17 library with no external dependencies. It provides two calculators:

- `pp3d::PP3DMultipole` (method B): the source is expanded in spherical harmonics in its principal-axis frame, and every master integral becomes a one-dimensional integral with source-independent kernels. Use this one for fits: kernels are tabulated once, a source is prepared in a few ms, and $C$ on 8000 bins takes about 13 ms on one CPU core.
- `pp3d::PP3DExact` (method A): direct two-dimensional Fourier-space integrals, without multipole truncation; about 0.1 s per point. Use it as a reference.

```cpp
#include "pp_fsi_3d.hpp"

pp3d::PP3DMultipole calc(2.0, 160.0, 28, 6, 32);   // k* range [MeV/c], N_k, l_max, N_x; kernels tabulated once
pp3d::PPParams pp;                                  // f0 = 7.82 fm, d0 = 2.77 fm, finite-range term on
// (R_out, R_side, R_long) [fm], (R_os^2, R_ol^2, R_sl^2) [fm^2], alpha, lambda, beta_T
auto src   = pp3d::Source3D::with_cross_terms(4.5, 3.5, 4.2, 0.0, -4.0, 0.0, 1.45, 0.72, 0.65);
auto cache = calc.prepare_source(src, pp);          // once per parameter set
double C   = calc.evaluate_lcms({Q_out, Q_side, Q_long}, cache).C;   // LCMS Q in MeV/c
```

## Layout

```
include/pp_fsi_3d.hpp          the library
tests/test_pp3d.cpp            method A vs. method B accuracy checks and timing benchmark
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

Run from the repository root (needs `g++` or another C++17 compiler; the Python scripts need numpy, matplotlib, mpmath, and scipy for the finite-range scan):

```
make            # build into build/
make test       # method A vs. B and benchmark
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
- `PP3DMultipole` clamps $k^\ast$ to the range given in the constructor; choose the range to cover all bins.
- The finite-range term is reliable only above a minimal source size that depends on $\alpha$ (see the paper).

## License

To be decided.
