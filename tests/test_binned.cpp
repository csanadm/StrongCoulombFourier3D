// PP3DBinnedEvaluator: agreement with PP3DMultipole::evaluate_lcms() at every bin, and timing.
// Build and run: make bench
#include "pp_fsi_3d.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace pp3d;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main() {
#ifdef _OPENMP
    const int n_threads = omp_get_max_threads();
#else
    const int n_threads = 1;
#endif
    std::printf("Threads available: %d%s\n", n_threads,
#ifdef _OPENMP
                ""
#else
                " (built without OpenMP)"
#endif
    );

    auto t0 = Clock::now();
    PP3DMultipole mp(2.0, 160.0, 28, 6, 32);
    std::printf("PP3DMultipole precomputation (Lmax=6, n_k=28, n_x=32): %.0f ms\n\n", ms_since(t0));

    // 46^3 = 97336 bins, centres symmetric in [-150, 150] MeV/c in each LCMS direction
    const int nb = 46;
    const double w = 300.0 / nb;
    std::vector<Vec3> Q;
    Q.reserve(size_t(nb) * nb * nb);
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < nb; ++j)
            for (int l = 0; l < nb; ++l)
                Q.push_back({(i - 0.5 * (nb - 1)) * w, (j - 0.5 * (nb - 1)) * w, (l - 0.5 * (nb - 1)) * w});

    const double beta_T = 0.6;
    t0 = Clock::now();
    PP3DBinnedEvaluator ev(mp, Q, beta_T);
    std::printf("Evaluator for %zu bins: set up in %.0f ms; %zu points evaluated per call with cross terms,"
                " %zu without; k* up to %.1f MeV/c, %zu bins below k_min; distinct k*: %zu / %zu\n\n",
                ev.n_bins(), ms_since(t0), ev.n_points_with_cross_terms(), ev.n_points_without_cross_terms(),
                ev.kstar_max_mev(), ev.n_below_kmin(), ev.n_distinct_kstar_with_cross_terms(), ev.n_distinct_kstar_without_cross_terms());

    struct Case { std::string name; Source3D src; PPParams pp; };
    std::vector<Case> cases;
    {
        PPParams pp;
        Source3D d = Source3D::diagonal(3.5, 3.0, 4.0, 1.5, 0.8, beta_T);
        cases.push_back({"diagonal R^2, alpha=1.5", d, pp});
        Source3D c = Source3D::with_cross_terms(3.5, 3.0, 4.0, 2.0, -1.0, 0.5, 1.5, 0.8, beta_T);
        cases.push_back({"cross terms (Ros2, Rol2, Rsl2) = (2, -1, 0.5) fm^2", c, pp});
        Source3D t = Source3D::diagonal(3.0, 2.6, 3.4, 1.2, 0.7, beta_T);
        t.tau_lcms = 2.0;
        cases.push_back({"diagonal R^2, alpha=1.2, tau=2 fm", t, pp});
        PPParams pp2;
        pp2.f0 = 5.0; pp2.d0 = 2.0; pp2.include_finite_range = false;
        Source3D g = Source3D::with_cross_terms(2.0, 1.8, 2.4, 0.8, 0.0, 0.0, 1.9, 0.9, beta_T);
        cases.push_back({"cross term Ros2 only, f0=5, d0=2, no finite-range term", g, pp2});
    }

    bool all_ok = true;
    std::printf("%-56s %12s %10s %10s %10s %10s\n", "source", "max|dC|", "prep[ms]", "1 thr[ms]",
                (std::to_string(n_threads) + " thr[ms]").c_str(), "lcms[ms]");
    for (const auto& cs : cases) {
        // reference: evaluate_lcms bin by bin
        auto tr = Clock::now();
        auto cache = mp.prepare_source(cs.src, cs.pp);
        std::vector<double> Cref(Q.size());
        for (size_t b = 0; b < Q.size(); ++b) Cref[b] = mp.evaluate_lcms(Q[b], cache).C;
        double t_lcms = ms_since(tr);

        const int reps = 10;
        double t_prep = 0.0;
        for (int r = 0; r < reps; ++r) {
            auto tp = Clock::now();
            auto c2 = mp.prepare_source(cs.src, cs.pp);
            t_prep += ms_since(tp) / reps;
        }

        std::vector<double> C;
        double t_thr[2] = {0.0, 0.0};
        double maxdiff = 0.0;
        for (int mode = 0; mode < 2; ++mode) {
#ifdef _OPENMP
            omp_set_num_threads(mode == 0 ? 1 : n_threads);
#endif
            ev.evaluate(cs.src, cs.pp, C);   // warm-up
            auto te = Clock::now();
            for (int r = 0; r < reps; ++r) ev.evaluate(cs.src, cs.pp, C);
            t_thr[mode] = ms_since(te) / reps;
            for (size_t b = 0; b < Q.size(); ++b) maxdiff = std::max(maxdiff, std::abs(C[b] - Cref[b]));
        }
#ifdef _OPENMP
        omp_set_num_threads(n_threads);
#endif
        const bool ok = maxdiff < 1e-11;
        all_ok = all_ok && ok;
        std::printf("%-56s %12.2e %10.2f %10.2f %10.2f %10.1f %s\n", cs.name.c_str(), maxdiff, t_prep,
                    t_thr[0], t_thr[1], t_lcms, ok ? "OK" : "FAIL");
    }

    // chi^2 helper on the same bins: a model compared with itself gives 0
    {
        const auto& cs = cases[1];
        std::vector<double> C = ev.evaluate(cs.src, cs.pp), err(C.size(), 0.01);
        const double c2 = ev.chi2(cs.src, cs.pp, C, err);
        std::printf("\nchi2 of the model against itself: %.3e %s\n", c2, c2 < 1e-18 ? "OK" : "FAIL");
        all_ok = all_ok && c2 < 1e-18;
    }

    // A bin beyond k_max must be refused
    {
        bool thrown = false;
        try {
            PP3DBinnedEvaluator bad(mp, {{400.0, 0.0, 0.0}}, 0.0);
        } catch (const std::invalid_argument&) {
            thrown = true;
        }
        std::printf("bin above k_max refused: %s\n", thrown ? "OK" : "FAIL");
        all_ok = all_ok && thrown;
    }

    std::printf("\nprep = prepare_source() alone (included in the evaluator times); lcms = prepare_source()"
                " + evaluate_lcms() at every bin, single thread.\n");
    std::printf("%s\n", all_ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return all_ok ? 0 : 1;
}
