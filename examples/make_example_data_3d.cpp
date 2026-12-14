// Synthetic 3D pp correlation function for the fit example: C(Q_out, Q_side, Q_long) of a
// known Levy source on a regular LCMS grid, with Gaussian noise.
//
// Build and run:  make example_data      (writes build/example_pp3d.txt)
//                 ./build/make_example_data_3d <output file>
//
// Output columns: Q_out  Q_side  Q_long [MeV/c]  C  err; '#' lines give the true parameters.

#include "pp_fsi_3d.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace pp3d;

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "example_pp3d.txt";

    // True source and binning
    const double norm = 1.0, lambda = 0.8, alpha = 1.5;
    const double Ro = 3.5, Rs = 3.0, Rl = 4.0, Ros2 = 1.5, Rol2 = 0.0, Rsl2 = 0.0;  // fm, fm^2
    const double beta_T = 0.6;
    const int nb = 40;             // bins per direction
    const double qmax = 160.0;     // MeV/c, bins cover [-qmax, qmax] in each direction
    const unsigned seed = 12345;

    Source3D src = Source3D::with_cross_terms(Ro, Rs, Rl, Ros2, Rol2, Rsl2, alpha, lambda, beta_T);
    PPParams pp;   // f0 = 7.82 fm, d0 = 2.77 fm, finite-range term on

    const double w = 2.0 * qmax / nb;
    std::vector<Vec3> Q;
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < nb; ++j)
            for (int l = 0; l < nb; ++l)
                Q.push_back({-qmax + (i + 0.5) * w, -qmax + (j + 0.5) * w, -qmax + (l + 0.5) * w});

    PP3DMultipole mp(2.0, 160.0, 28, 6, 32);
    PP3DBinnedEvaluator ev(mp, Q, beta_T);
    const std::vector<double> C = ev.evaluate(src, pp);

    // Statistical error falling with |Q| roughly as the pair phase space grows
    std::mt19937 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    FILE* f = std::fopen(out, "w");
    if (!f) { std::perror(out); return 1; }
    std::fprintf(f, "# Synthetic pp C(Q_out, Q_side, Q_long), made by make_example_data_3d (seed %u)\n", seed);
    std::fprintf(f, "# true: norm=%g lambda=%g alpha=%g Ro=%g Rs=%g Rl=%g fm Ros2=%g Rol2=%g Rsl2=%g fm^2 beta_T=%g\n",
                 norm, lambda, alpha, Ro, Rs, Rl, Ros2, Rol2, Rsl2, beta_T);
    std::fprintf(f, "# f0=%g fm d0=%g fm, finite-range term on\n", pp.f0, pp.d0);
    std::fprintf(f, "# Q_out Q_side Q_long [MeV/c]  C  err\n");
    for (size_t b = 0; b < Q.size(); ++b) {
        const double q = std::sqrt(Q[b][0] * Q[b][0] + Q[b][1] * Q[b][1] + Q[b][2] * Q[b][2]);
        const double err = 0.004 * std::sqrt(1.0 + (60.0 / q) * (60.0 / q));
        const double val = norm * C[b] + err * gauss(rng);
        std::fprintf(f, "%.4f %.4f %.4f %.6f %.6f\n", Q[b][0], Q[b][1], Q[b][2], val, err);
    }
    std::fclose(f);
    std::printf("wrote %zu bins to %s\n", Q.size(), out);
    return 0;
}
