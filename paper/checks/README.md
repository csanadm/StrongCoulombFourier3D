# Cross-checks behind the numbers of the paper

Build with `make checks SCF_DIR=/path/to/StrongCoulombFourier` from the repository root (the 1D code is needed for
`avg_vs_1d`, `sph1d` and `i3cmp`). The Python checks run from `paper/` and need numpy, mpmath (and scipy for `kernel_checks.py`).

| File | What it checks | PLB draft |
|---|---|---|
| `avg_vs_1d.cpp` | Direction average of the 3D C(k) (method B, and A on a coarse grid) vs the 1D code with f_s | Table 1 |
| `sph1d.cpp`, `i3cmp.cpp` | Spherical sources: 3D code vs converged 1D code (C, and I1..I4) | Sect. 5, footnote of Table 1 |
| `decomp.cpp` | Term-by-term out/side values of the master formula, method A | Table 2 |
| `kernel_checks.py` | W3 Nicholson form, radial W4^(l), Eq. (pw), Eq. (U0) | Sects. 3-4 |
| `run_coord_one.py`, `run_coord_c.py` | Coordinate-space reference (validate_coord_table.py) per case / Cauchy rows at k = 20, 40 MeV/c | Table 1 |

`run_coord_one.py` and `run_coord_c.py` need `data/validation_cpp.csv` (from `make validate`, or
`../build/run_validation_table > data/validation_cpp.csv` in `paper/`).
`avg_vs_1d_output.txt` and `decomp_output.txt` are the outputs of the 13 Dec 2026 runs.
Not re-run since the first version: `finiterange_3d_scan.py` (Sect. 6.4 of the PLB draft).
