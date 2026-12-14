#include "pp_fsi_3d.hpp"
#include <chrono>
#include <cstdio>
#include <iomanip>
#include <iostream>

using namespace pp3d;

int main() {
    std::cout << std::fixed << std::setprecision(7);

    // 1. Precompute Method B (Lmax=6, n_k=40, n_x=32) and time it.
    auto tp0 = std::chrono::high_resolution_clock::now();
    PP3DMultipole mult6(2.0, 160.0, 40, 6, 32);
    auto tp1 = std::chrono::high_resolution_clock::now();
    double precomp6_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    std::cout << "=== Precomputation (Lmax=6, n_k=40, n_x=32): " << std::setprecision(2)
              << precomp6_ms << " ms ===\n";

    auto tp2 = std::chrono::high_resolution_clock::now();
    PP3DMultipole mult8(2.0, 160.0, 40, 8, 32);
    auto tp3 = std::chrono::high_resolution_clock::now();
    double precomp8_ms = std::chrono::duration<double, std::milli>(tp3 - tp2).count();
    std::cout << "=== Precomputation (Lmax=8, n_k=40, n_x=32): "
              << precomp8_ms << " ms ===\n\n";

    PP3DExact exact;
    PPParams pp;
    pp.f0 = 7.82;
    pp.d0 = 2.77;
    pp.include_finite_range = true;

    std::cout << std::setprecision(7);

    // 2. Test case 1: strongly anisotropic source with all three cross terms
    // R2 = [[25, 3, -2.5], [3, 6.25, 1.5], [-2.5, 1.5, 14.44]], beta_T = 0
    Source3D src_cross_g = Source3D::with_cross_terms(5.0, 2.5, 3.8, 3.0, -2.5, 1.5, 2.0, 1.0, 0.0);
    Source3D src_cross_c = Source3D::with_cross_terms(5.0, 2.5, 3.8, 3.0, -2.5, 1.5, 1.0, 1.0, 0.0);
    Source3D src_cross_l = Source3D::with_cross_terms(5.0, 2.5, 3.8, 3.0, -2.5, 1.5, 1.4, 0.7, 0.65);

    auto cache_cg6 = mult6.prepare_source(src_cross_g, pp);
    auto cache_cg8 = mult8.prepare_source(src_cross_g, pp);
    auto cache_cc6 = mult6.prepare_source(src_cross_c, pp);
    auto cache_cc8 = mult8.prepare_source(src_cross_c, pp);
    auto cache_cl6 = mult6.prepare_source(src_cross_l, pp);
    auto cache_cl8 = mult8.prepare_source(src_cross_l, pp);

    std::cout << "=== TEST 1: Cross-term source at k=20 MeV/c, dir=(1,2,-1.5) (compare with the mpmath coordinate-space reference) ===\n";
    double norm_d = std::sqrt(1.0 + 4.0 + 2.25);
    Vec3 kvec_ref = {
        (20.0 / HBARC) * 1.0 / norm_d,
        (20.0 / HBARC) * 2.0 / norm_d,
        (20.0 / HBARC) * (-1.5) / norm_d
    };
    for (int alpha : {2, 1}) {
        const Source3D& s = (alpha == 2) ? src_cross_g : src_cross_c;
        const auto& c6 = (alpha == 2) ? cache_cg6 : cache_cc6;
        const auto& c8 = (alpha == 2) ? cache_cg8 : cache_cc8;
        auto ex = exact.evaluate_pcms(kvec_ref, s, pp);
        auto m6 = mult6.evaluate_pcms(kvec_ref, c6);
        auto m8 = mult8.evaluate_pcms(kvec_ref, c8);
        std::cout << "alpha=" << alpha << ":\n";
        std::cout << "  Exact A : I1=" << ex.I1 << " I2=" << ex.I2 << " I3=" << ex.I3
                  << " I4=(" << ex.I4.real() << "," << ex.I4.imag() << ") C=" << ex.C << "\n";
        std::cout << "  Mult L6 : I1=" << m6.I1 << " I2=" << m6.I2 << " I3=" << m6.I3
                  << " I4=(" << m6.I4.real() << "," << m6.I4.imag() << ") C=" << m6.C
                  << " |dC|=" << std::scientific << std::setprecision(2) << std::abs(m6.C - ex.C) << std::fixed << std::setprecision(7) << "\n";
        std::cout << "  Mult L8 : I1=" << m8.I1 << " I2=" << m8.I2 << " I3=" << m8.I3
                  << " I4=(" << m8.I4.real() << "," << m8.I4.imag() << ") C=" << m8.C
                  << " |dC|=" << std::scientific << std::setprecision(2) << std::abs(m8.C - ex.C) << std::fixed << std::setprecision(7) << "\n";
    }

    // 3. Test Case 2: Scan across k = 5, 10, 20, 40, 80, 150 MeV/c and 4 directions for boosted cross-term Levy source (alpha=1.4, lambda=0.7, beta_T=0.65)
    std::cout << "\n=== TEST 2: Boosted cross-term Levy source (alpha=1.4, lam=0.7, beta_T=0.65) ===\n";
    std::vector<std::pair<std::string, Vec3>> dirs = {
        {"out ", {1, 0, 0}},
        {"side", {0, 1, 0}},
        {"long", {0, 0, 1}},
        {"diag", {1/std::sqrt(3.0), 1/std::sqrt(3.0), -1/std::sqrt(3.0)}}
    };
    double max_diff_L6 = 0.0, max_diff_L8 = 0.0;
    for (double k_mev : {5.0, 10.0, 20.0, 40.0, 80.0, 150.0}) {
        double d6_k = 0.0, d8_k = 0.0;
        for (const auto& [name, d] : dirs) {
            Vec3 kv = {d[0]*k_mev/HBARC, d[1]*k_mev/HBARC, d[2]*k_mev/HBARC};
            auto ex = exact.evaluate_pcms(kv, src_cross_l, pp);
            auto m6 = mult6.evaluate_pcms(kv, cache_cl6);
            auto m8 = mult8.evaluate_pcms(kv, cache_cl8);
            d6_k = std::max(d6_k, std::abs(m6.C - ex.C));
            d8_k = std::max(d8_k, std::abs(m8.C - ex.C));
            if (k_mev == 20.0 || k_mev == 40.0) {
                std::cout << "  k=" << std::setw(4) << (int)k_mev << " " << name
                          << ": C_exact=" << ex.C << " C_L6=" << m6.C << " C_L8=" << m8.C
                          << " |d6|=" << std::scientific << std::setprecision(2) << std::abs(m6.C - ex.C)
                          << " |d8|=" << std::abs(m8.C - ex.C) << std::fixed << std::setprecision(7) << "\n";
            }
        }
        max_diff_L6 = std::max(max_diff_L6, d6_k);
        max_diff_L8 = std::max(max_diff_L8, d8_k);
        std::cout << "  [k=" << std::setw(3) << (int)k_mev << " MeV/c] max |C_L6 - C_exact|="
                  << std::scientific << std::setprecision(2) << d6_k
                  << ", max |C_L8 - C_exact|=" << d8_k << std::fixed << std::setprecision(7) << "\n";
    }
    std::cout << "Overall max |C_L6 - C_exact| = " << std::scientific << std::setprecision(2) << max_diff_L6
              << ", max |C_L8 - C_exact| = " << max_diff_L8 << std::fixed << "\n";

    // 4. Test Case 3: Finite LCMS emission duration tau_lcms = 2.0 fm (non-elliptical Levy)
    Source3D src_tau = Source3D::diagonal(4.0, 3.5, 4.5, 1.4, 0.8, 0.70);
    src_tau.tau_lcms = 2.0;
    auto cache_tau6 = mult6.prepare_source(src_tau, pp);
    std::cout << "\n=== TEST 3: Non-elliptical source with LCMS duration tau=2.0 fm (alpha=1.4, beta_T=0.7) ===\n";
    for (const auto& [name, d] : dirs) {
        Vec3 kv = {d[0]*25.0/HBARC, d[1]*25.0/HBARC, d[2]*25.0/HBARC};
        auto ex = exact.evaluate_pcms(kv, src_tau, pp);
        auto m6 = mult6.evaluate_pcms(kv, cache_tau6);
        std::cout << "  " << name << ": C_exact=" << std::setprecision(7) << ex.C
                  << " C_L6=" << m6.C << " |diff|=" << std::scientific << std::setprecision(2)
                  << std::abs(m6.C - ex.C) << std::fixed << "\n";
    }

    // 5. Speed Benchmarks.
    std::cout << "\n=== SPEED BENCHMARKS (per-bin evaluation on 1 core; precompute and prepare_source on all OpenMP threads) ===\n";
    // Method A: 10 points
    auto tb0 = std::chrono::high_resolution_clock::now();
    volatile double sink = 0.0;
    for (int i = 0; i < 10; ++i) {
        Vec3 Q = {20.0 + 4.0*i, 15.0 + 2.0*i, 10.0 + 3.0*i};
        sink += exact.evaluate_lcms(Q, src_cross_l, pp).C;
    }
    auto tb1 = std::chrono::high_resolution_clock::now();
    double exact_per_pt_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / 10.0;

    // Method B: prepare_source + 20x20x20 = 8,000-bin 3D histogram.
    auto tb2 = std::chrono::high_resolution_clock::now();
    auto fit_cache = mult8.prepare_source(src_cross_l, pp);
    auto tb3 = std::chrono::high_resolution_clock::now();
    double prep_ms = std::chrono::duration<double, std::milli>(tb3 - tb2).count();

    int nbins = 0;
    for (int io = 0; io < 20; ++io) {
        double qo = 5.0 + 10.0 * io;
        for (int is = 0; is < 20; ++is) {
            double qs = 5.0 + 10.0 * is;
            for (int il = 0; il < 20; ++il) {
                double ql = 5.0 + 10.0 * il;
                sink += mult8.evaluate_lcms({qo, qs, ql}, fit_cache).C;
                ++nbins;
            }
        }
    }
    auto tb4 = std::chrono::high_resolution_clock::now();
    double eval_8k_ms = std::chrono::duration<double, std::milli>(tb4 - tb3).count();

    std::cout << std::setprecision(3);
    std::cout << "  Method A (Exact 3D Fourier):      " << exact_per_pt_ms << " ms / 3D point\n";
    std::cout << "  Method B (Lmax=8) precompute:     " << precomp8_ms << " ms (once per fit)\n";
    std::cout << "  Method B (Lmax=8) prepare_source: " << prep_ms << " ms (per Minuit step)\n";
    std::cout << "  Method B (Lmax=8) " << nbins << " bins:      " << eval_8k_ms << " ms ("
              << (eval_8k_ms * 1000.0 / nbins) << " us / bin)\n";
    std::cout << "  Method B TOTAL per 8000-bin fit step: " << (prep_ms + eval_8k_ms) << " ms\n";
    std::cout << "  (for fits, PP3DBinnedEvaluator is faster: see make bench)\n";
    (void)sink;
    return 0;
}
