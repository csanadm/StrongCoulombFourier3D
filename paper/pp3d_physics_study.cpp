#include "pp_fsi_3d.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace pp3d;

// Helper: spherical-FSI approximation at given R_eff, alpha, lambda
struct SphericalApprox {
    const PP3DMultipole& mult;
    PP3DMultipole::SourceFitCache cache_sph;
    Source3D src_sph;

    SphericalApprox(const PP3DMultipole& m, double R_eff, double alpha, double lambda, const PPParams& pp)
        : mult(m), src_sph(Source3D::diagonal(R_eff, R_eff, R_eff, alpha, lambda, 0.0)) {
        cache_sph = mult.prepare_source(src_sph, pp);
    }

    // Approx A: purely 1D C(k_PCMS; R_eff)
    double eval_A(const Vec3& k_pcms) const {
        return mult.evaluate_pcms(k_pcms, cache_sph).C;
    }

    // Approx B: replace free exchange term f_sph(2k) with exact 3D f(2k)
    double eval_B(const Vec3& k_pcms, const Source3D& src3d, const PPParams& pp) const {
        auto r = mult.evaluate_pcms(k_pcms, cache_sph);
        double k = std::sqrt(k_pcms[0]*k_pcms[0] + k_pcms[1]*k_pcms[1] + k_pcms[2]*k_pcms[2]);
        PPScattering sc(k, pp);
        double f_sph_2k = std::exp(-std::pow(2.0 * k * std::sqrt(src_sph.R2_lcms[0][0]), src3d.alpha));
        double f_3d_2k = src3d.f_pcms({2.0*k_pcms[0], 2.0*k_pcms[1], 2.0*k_pcms[2]});
        double I2_hyb = r.I2 - f_sph_2k + f_3d_2k;
        return sc.assemble_C(r.I1, I2_hyb, r.I3, r.I4, src3d.D0_pcms(), src3d.lambda, pp);
    }
};

// Simple dense linear solver (Gaussian elimination with partial pivoting) for 6x6 LM step
static bool solve_linear(std::vector<std::vector<double>> A, std::vector<double> b, std::vector<double>& x) {
    int n = (int)b.size();
    x.assign(n, 0.0);
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r)
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        if (std::abs(A[piv][col]) < 1e-18) return false;
        std::swap(A[col], A[piv]);
        std::swap(b[col], b[piv]);
        for (int r = col + 1; r < n; ++r) {
            double f = A[r][col] / A[col][col];
            for (int c = col; c < n; ++c) A[r][c] -= f * A[col][c];
            b[r] -= f * b[col];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double s = b[r];
        for (int c = r + 1; c < n; ++c) s -= A[r][c] * x[c];
        x[r] = s / A[r][r];
    }
    return true;
}

int main() {
    auto t_start = std::chrono::high_resolution_clock::now();
    PP3DMultipole mult(2.0, 200.0, 32, 6, 36);
    auto t_pre = std::chrono::high_resolution_clock::now();
    std::cout << "Kernel precompute (Lmax=6, n_k=32, n_x=36): "
              << std::chrono::duration<double, std::milli>(t_pre - t_start).count() << " ms\n";

    PPParams pp;
    pp.f0 = 7.82;
    pp.d0 = 2.77;
    pp.include_finite_range = true;

    PPParams pp_coul_only;
    pp_coul_only.f0 = 1e-12;
    pp_coul_only.d0 = 0.0;
    pp_coul_only.include_finite_range = false;

    // =========================================================================
    // STUDY 1: 1D slices along q_out, q_side, q_long (LCMS) for alpha=1.2, 1.6, 2.0
    // =========================================================================
    {
        std::ofstream out("data/slices_alpha.csv");
        out << "alpha,mode,q_mev,C_out,C_side,C_long\n";
        out << std::fixed << std::setprecision(7);
        for (double alpha : {1.2, 1.6, 2.0}) {
            Source3D src = Source3D::diagonal(4.5, 3.5, 4.0, alpha, 0.7, 0.70);
            auto cache = mult.prepare_source(src, pp);
            for (int iq = 0; iq <= 96; ++iq) {
                double q = 8.0 + 2.0 * iq; // 8 to 200 MeV/c in LCMS
                double co = mult.evaluate_lcms({q, 0, 0}, cache).C;
                double cs = mult.evaluate_lcms({0, q, 0}, cache).C;
                double cl = mult.evaluate_lcms({0, 0, q}, cache).C;
                out << alpha << ",full," << q << "," << co << "," << cs << "," << cl << "\n";
            }
            if (std::abs(alpha - 1.6) < 0.01) {
                auto cache_c = mult.prepare_source(src, pp_coul_only);
                for (int iq = 0; iq <= 96; ++iq) {
                    double q = 8.0 + 2.0 * iq;
                    double co = mult.evaluate_lcms({q, 0, 0}, cache_c).C;
                    double cs = mult.evaluate_lcms({0, q, 0}, cache_c).C;
                    double cl = mult.evaluate_lcms({0, 0, q}, cache_c).C;
                    out << alpha << ",coul_only," << q << "," << co << "," << cs << "," << cl << "\n";
                }
            }
        }
        std::cout << "Wrote slices_alpha.csv\n";
    }

    // =========================================================================
    // STUDY 2: Full 3D vs Spherical-FSI Approximations (slices + beta_T scan)
    // =========================================================================
    {
        double Ro = 4.5, Rs = 3.5, Rl = 4.0, alpha = 1.4, lam = 0.7, betaT = 0.75;
        Source3D src = Source3D::diagonal(Ro, Rs, Rl, alpha, lam, betaT);
        auto cache3d = mult.prepare_source(src, pp);

        double gT = src.gamma_T();
        double R_pcms_rms = std::sqrt((gT*gT*Ro*Ro + Rs*Rs + Rl*Rl) / 3.0);
        double R_pcms_geom = std::cbrt(gT * Ro * Rs * Rl);
        SphericalApprox sph_rms(mult, R_pcms_rms, alpha, lam, pp);
        SphericalApprox sph_geom(mult, R_pcms_geom, alpha, lam, pp);

        // Also Approx C: exact l=0 (angle-averaged f_s) for I1, dI2, I3, I4 + exact 3D f(2k)
        PP3DMultipole mult0(2.0, 200.0, 32, 0, 36);
        auto cache_l0 = mult0.prepare_source(src, pp);

        std::ofstream out("data/approx_slices.csv");
        out << "axis,q_mev,C_full,C_sphRMS,C_sphRMS_hyb,C_sphGeom_hyb,C_l0_hyb\n";
        out << std::fixed << std::setprecision(7);
        for (int iax = 0; iax < 3; ++iax) {
            std::string aname = (iax == 0 ? "out" : (iax == 1 ? "side" : "long"));
            for (int iq = 0; iq <= 86; ++iq) {
                double q = 8.0 + 2.0 * iq;
                Vec3 Q = {iax == 0 ? q : 0.0, iax == 1 ? q : 0.0, iax == 2 ? q : 0.0};
                Vec3 kv = src.k_pcms_from_Q_lcms(Q);
                double c_full = mult.evaluate_pcms(kv, cache3d).C;
                double c_rms = sph_rms.eval_A(kv);
                double c_rms_h = sph_rms.eval_B(kv, src, pp);
                double c_geom_h = sph_geom.eval_B(kv, src, pp);
                double c_l0_h = mult0.evaluate_pcms(kv, cache_l0).C;
                out << aname << "," << q << "," << c_full << "," << c_rms << ","
                    << c_rms_h << "," << c_geom_h << "," << c_l0_h << "\n";
            }
        }
        std::cout << "Wrote approx_slices.csv\n";

        // beta_T scan (0.0 to 0.90) on 3D grid Q_i in [10, 150] MeV/c (12x12x12)
        std::ofstream bout("data/approx_beta_scan.csv");
        bout << "beta_T,rms_A,max_A,rms_B_rms,max_B_rms,rms_B_geom,max_B_geom,rms_l0,max_l0\n";
        bout << std::fixed << std::setprecision(7);
        for (int ib = 0; ib <= 9; ++ib) {
            double bt = 0.1 * ib;
            Source3D s = Source3D::diagonal(Ro, Rs, Rl, alpha, lam, bt);
            auto c3 = mult.prepare_source(s, pp);
            auto c0 = mult0.prepare_source(s, pp);
            double g = s.gamma_T();
            SphericalApprox sa_rms(mult, std::sqrt((g*g*Ro*Ro + Rs*Rs + Rl*Rl) / 3.0), alpha, lam, pp);
            SphericalApprox sa_geom(mult, std::cbrt(g * Ro * Rs * Rl), alpha, lam, pp);

            double sA=0, mA=0, sBr=0, mBr=0, sBg=0, mBg=0, s0=0, m0=0;
            int cnt = 0;
            for (int io = 0; io < 12; ++io) {
                double qo = 10.0 + 12.0 * io;
                for (int is = 0; is < 12; ++is) {
                    double qs = 10.0 + 12.0 * is;
                    for (int il = 0; il < 12; ++il) {
                        double ql = 10.0 + 12.0 * il;
                        Vec3 kv = s.k_pcms_from_Q_lcms({qo, qs, ql});
                        double k_mev = std::sqrt(kv[0]*kv[0]+kv[1]*kv[1]+kv[2]*kv[2]) * HBARC;
                        if (k_mev < 5.0 || k_mev > 150.0) continue;
                        double cf = mult.evaluate_pcms(kv, c3).C;
                        double dA  = std::abs(sa_rms.eval_A(kv) - cf) / cf;
                        double dBr = std::abs(sa_rms.eval_B(kv, s, pp) - cf) / cf;
                        double dBg = std::abs(sa_geom.eval_B(kv, s, pp) - cf) / cf;
                        double d0  = std::abs(mult0.evaluate_pcms(kv, c0).C - cf) / cf;
                        sA += dA*dA; mA = std::max(mA, dA);
                        sBr += dBr*dBr; mBr = std::max(mBr, dBr);
                        sBg += dBg*dBg; mBg = std::max(mBg, dBg);
                        s0 += d0*d0; m0 = std::max(m0, d0);
                        ++cnt;
                    }
                }
            }
            bout << bt << "," << std::sqrt(sA/cnt) << "," << mA << ","
                 << std::sqrt(sBr/cnt) << "," << mBr << ","
                 << std::sqrt(sBg/cnt) << "," << mBg << ","
                 << std::sqrt(s0/cnt) << "," << m0 << "\n";
        }
        std::cout << "Wrote approx_beta_scan.csv\n";
    }

    // =========================================================================
    // STUDY 3: 2D slices showing off-diagonal cross-terms (R_ol^2, R_os^2)
    // =========================================================================
    {
        Source3D s_diag = Source3D::diagonal(4.5, 3.5, 4.0, 1.4, 0.7, 0.65);
        Source3D s_cross = Source3D::with_cross_terms(4.5, 3.5, 4.0, +4.0, -6.0, 0.0, 1.4, 0.7, 0.65);
        auto cd = mult.prepare_source(s_diag, pp);
        auto cc = mult.prepare_source(s_cross, pp);

        std::ofstream out("data/crossterm_2d.csv");
        out << "plane,q1,q2,C_diag,C_cross,diff\n";
        out << std::fixed << std::setprecision(7);
        int N = 61; // -150 to +150 step 5 MeV/c
        for (int i = 0; i < N; ++i) {
            double q1 = -150.0 + 5.0 * i;
            for (int j = 0; j < N; ++j) {
                double q2 = -150.0 + 5.0 * j;
                // (q_out, q_long) at q_side = 0
                Vec3 Qol = {q1, 0.0, q2};
                Vec3 kol = s_diag.k_pcms_from_Q_lcms(Qol);
                double k_ol = std::sqrt(kol[0]*kol[0]+kol[1]*kol[1]+kol[2]*kol[2]) * HBARC;
                if (k_ol >= 5.0) {
                    double c1 = mult.evaluate_pcms(kol, cd).C;
                    double c2 = mult.evaluate_pcms(kol, cc).C;
                    out << "out_long," << q1 << "," << q2 << "," << c1 << "," << c2 << "," << (c2 - c1) << "\n";
                } else {
                    out << "out_long," << q1 << "," << q2 << ",nan,nan,nan\n";
                }
                // (q_out, q_side) at q_long = 0
                Vec3 Qos = {q1, q2, 0.0};
                Vec3 kos = s_diag.k_pcms_from_Q_lcms(Qos);
                double k_os = std::sqrt(kos[0]*kos[0]+kos[1]*kos[1]+kos[2]*kos[2]) * HBARC;
                if (k_os >= 5.0) {
                    double c1 = mult.evaluate_pcms(kos, cd).C;
                    double c2 = mult.evaluate_pcms(kos, cc).C;
                    out << "out_side," << q1 << "," << q2 << "," << c1 << "," << c2 << "," << (c2 - c1) << "\n";
                } else {
                    out << "out_side," << q1 << "," << q2 << ",nan,nan,nan\n";
                }
            }
        }
        std::cout << "Wrote crossterm_2d.csv\n";
    }

    // =========================================================================
    // STUDY 5: Live 6-parameter 3D nonlinear fit recovery on 4,096 bins.
    // Parameters: theta = (R_out, R_side, R_long, R_ol^2, alpha, lambda)
    // =========================================================================
    {
        const double betaT_fixed = 0.65;
        const std::array<double, 6> p_true = {4.50, 3.50, 4.20, -4.00, 1.45, 0.72};
        Source3D src_true = Source3D::with_cross_terms(
            p_true[0], p_true[1], p_true[2], 0.0, p_true[3], 0.0, p_true[4], p_true[5], betaT_fixed);
        auto cache_true = mult.prepare_source(src_true, pp);

        struct Bin3D { Vec3 Q; double y; double sigma; };
        std::vector<Bin3D> bins;
        std::mt19937 rng(20261213);
        std::normal_distribution<double> noise(0.0, 0.005);

        // 16 x 16 x 16 grid covering [-112.5, +112.5] MeV/c (step 15 MeV/c)
        for (int io = 0; io < 16; ++io) {
            double qo = -112.5 + 15.0 * io;
            for (int is = 0; is < 16; ++is) {
                double qs = -112.5 + 15.0 * is;
                for (int il = 0; il < 16; ++il) {
                    double ql = -112.5 + 15.0 * il;
                    Vec3 Q = {qo, qs, ql};
                    Vec3 kv = src_true.k_pcms_from_Q_lcms(Q);
                    double km = std::sqrt(kv[0]*kv[0]+kv[1]*kv[1]+kv[2]*kv[2]) * HBARC;
                    if (km < 5.0 || km > 155.0) continue;
                    double c_val = mult.evaluate_pcms(kv, cache_true).C;
                    bins.push_back({Q, c_val + noise(rng), 0.005});
                }
            }
        }
        const int Nbin = (int)bins.size();

        auto eval_model = [&](const std::array<double, 6>& p, std::vector<double>& pred) {
            Source3D s = Source3D::with_cross_terms(p[0], p[1], p[2], 0.0, p[3], 0.0, p[4], p[5], betaT_fixed);
            auto c = mult.prepare_source(s, pp);
            pred.resize(Nbin);
            for (int i = 0; i < Nbin; ++i) pred[i] = mult.evaluate_lcms(bins[i].Q, c).C;
        };

        // Levenberg-Marquardt starting far from truth.
        std::array<double, 6> p = {3.20, 4.80, 3.00, 0.00, 1.85, 0.50};
        std::array<double, 6> eps_fd = {1e-3, 1e-3, 1e-3, 1e-2, 1e-3, 1e-3};
        double damp = 1e-2;
        std::vector<double> pred, pred_p, pred_try;
        int n_evals = 0, n_iters = 0;

        auto tf0 = std::chrono::high_resolution_clock::now();
        eval_model(p, pred); ++n_evals;
        auto calc_chi2 = [&](const std::vector<double>& pr) {
            double c2 = 0.0;
            for (int i = 0; i < Nbin; ++i) {
                double r = (pr[i] - bins[i].y) / bins[i].sigma;
                c2 += r * r;
            }
            return c2;
        };
        double chi2 = calc_chi2(pred);
        std::vector<std::vector<double>> JTJ(6, std::vector<double>(6, 0.0));

        for (int iter = 0; iter < 30; ++iter) {
            ++n_iters;
            // Finite-difference Jacobian
            std::vector<std::vector<double>> J(6, std::vector<double>(Nbin));
            for (int j = 0; j < 6; ++j) {
                auto pp_j = p;
                pp_j[j] += eps_fd[j];
                eval_model(pp_j, pred_p); ++n_evals;
                for (int i = 0; i < Nbin; ++i)
                    J[j][i] = (pred_p[i] - pred[i]) / (eps_fd[j] * bins[i].sigma);
            }
            std::vector<double> g(6, 0.0);
            for (int a = 0; a < 6; ++a) {
                for (int b = 0; b < 6; ++b) {
                    double s = 0.0;
                    for (int i = 0; i < Nbin; ++i) s += J[a][i] * J[b][i];
                    JTJ[a][b] = s;
                }
                double sg = 0.0;
                for (int i = 0; i < Nbin; ++i) sg += J[a][i] * (bins[i].y - pred[i]) / bins[i].sigma;
                g[a] = sg;
            }
            auto A = JTJ;
            for (int a = 0; a < 6; ++a) A[a][a] *= (1.0 + damp);
            std::vector<double> dp;
            if (!solve_linear(A, g, dp)) { damp *= 10.0; continue; }

            auto p_try = p;
            bool ok = true;
            for (int a = 0; a < 6; ++a) p_try[a] += dp[a];
            if (p_try[0] <= 0.5 || p_try[1] <= 0.5 || p_try[2] <= 0.5 ||
                p_try[4] <= 0.6 || p_try[4] > 2.0 || p_try[5] <= 0.05 || p_try[5] > 1.5 ||
                p_try[0]*p_try[0]*p_try[2]*p_try[2] <= p_try[3]*p_try[3] + 0.1) ok = false;
            if (!ok) { damp *= 10.0; continue; }

            eval_model(p_try, pred_try); ++n_evals;
            double chi2_try = calc_chi2(pred_try);
            if (chi2_try < chi2) {
                double rel_impr = (chi2 - chi2_try) / std::max(1.0, chi2);
                p = p_try;
                pred = pred_try;
                chi2 = chi2_try;
                damp = std::max(1e-6, damp * 0.3);
                if (rel_impr < 1e-9) break;
            } else {
                damp *= 5.0;
            }
        }
        auto tf1 = std::chrono::high_resolution_clock::now();
        double fit_sec = std::chrono::duration<double>(tf1 - tf0).count();

        // Compute parameter uncertainties from inverse of JTJ
        std::array<double, 6> errs;
        for (int j = 0; j < 6; ++j) {
            std::vector<double> ej(6, 0.0), col;
            ej[j] = 1.0;
            solve_linear(JTJ, ej, col);
            errs[j] = std::sqrt(std::max(0.0, col[j]));
        }

        std::cout << "\n=== LIVE 3D FIT RECOVERY TEST (" << Nbin << " bins, 6 parameters, sigma=0.005) ===\n";
        std::cout << "  Iterations: " << n_iters << ", Model evaluations: " << n_evals
                  << ", Wall time: " << std::setprecision(3) << fit_sec << " s\n";
        std::cout << "  chi2 / ndf = " << std::setprecision(2) << chi2 << " / " << (Nbin - 6)
                  << " = " << std::setprecision(4) << (chi2 / (Nbin - 6)) << "\n";
        const char* names[6] = {"R_out [fm] ", "R_side [fm]", "R_long [fm]", "R_ol^2[fm2]", "alpha      ", "lambda     "};
        for (int j = 0; j < 6; ++j) {
            std::cout << "  " << names[j] << ": true=" << std::setw(7) << std::setprecision(4) << p_true[j]
                      << "  fit=" << std::setw(7) << p[j] << " +/- " << std::setw(6) << errs[j]
                      << "  (pull=" << std::showpos << std::setprecision(2) << (p[j] - p_true[j])/errs[j]
                      << std::noshowpos << " sigma)\n";
        }
    }

    return 0;
}
