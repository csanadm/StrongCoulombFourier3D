#pragma once
// ============================================================================
// pp_fsi_3d.hpp — Exact 3D proton-proton femtoscopic correlation function
// C(q_out, q_side, q_long) with Coulomb + s-wave strong FSI for general
// 3D symmetric Levy-stable sources (including off-diagonal cross-terms,
// LCMS->PCMS Lorentz boost, and finite-range correction).
//
// Zero external dependencies (standard C++17; OpenMP optional: compiled with -fopenmp,
// the kernel precomputation, prepare_source() and PP3DBinnedEvaluator use all cores,
// with the same results as the serial code).
//
// Implements two Fourier-space methods:
//   Method A (PP3DExact): direct 3D Fourier-space integration, no multipole truncation
//   (slow; the reference for Method B):
//     - I1, I2: Nagy, Csanad, Kincses (EPJC 86, 560 (2026), arXiv:2601.19626)
//               with azimuthal averaging & Lorentzian-flattening quadrature.
//     - I3:     1D Fourier integral with W3(eta, xi) (single-integral form) against f_s(q).
//     - I4:     2D Fourier integral with W4(eta, u) and W4_tilde(eta; u, mu).
//   Method B (PP3DMultipole): spherical-harmonic decomposition in the principal-axis
//     frame of R^2_PCMS (even l <= Lmax, even m >= 0), keeping the free exchange term
//     f(2k) exact. The 1D kernels W1^(l), W2^(l), W3, W4^(l) are tabulated once on a
//     Chebyshev grid in ln k (W4^(l) from one s-integral for all l, with the mu-integral
//     done analytically: eval_W4_multipole); a source then costs ~2 ms (prepare_source) and C costs
//     ~1 us per bin. Truncation at Lmax is the only approximation: see the README for the
//     accuracy as a function of the anisotropy of the source.
//
// PP3DBinnedEvaluator evaluates Method B on a fixed list of 3D bins for fits.
//
// The independent coordinate-space reference used to validate both methods (alpha = 1, 2)
// is paper/validate_coord_table.py (Python, mpmath).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#define PP3D_PRAGMA(...) _Pragma(#__VA_ARGS__)
#define PP3D_OMP(...) PP3D_PRAGMA(__VA_ARGS__)
#else
#define PP3D_OMP(...)
#endif

namespace pp3d {

using cplx = std::complex<double>;
using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;

constexpr double PI = 3.1415926535897932384626433832795;
constexpr double HBARC = 197.3269804;          // MeV fm
constexpr double M_PROTON = 938.27208816;      // MeV
constexpr double ALPHA_EM = 1.0 / 137.035999084;
constexpr double A_BOHR_PP = 2.0 * HBARC / (ALPHA_EM * M_PROTON); // 57.640 fm
constexpr double EULER_GAMMA = 0.57721566490153286060651209;

// ============================================================================
// 1. Gauss-Legendre Quadrature on [-1, 1]
// ============================================================================
struct GLRule {
    std::vector<double> x;
    std::vector<double> w;
};

inline GLRule make_gauss_legendre(int n) {
    GLRule r;
    r.x.resize(n);
    r.w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 30; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-15) break;
        }
        r.x[i] = -z;
        r.x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        r.w[i] = wi;
        r.w[n - 1 - i] = wi;
    }
    return r;
}

// ============================================================================
// 2. Complex Gamma, Log-Gamma, Digamma (double precision ~1e-15)
// ============================================================================
inline cplx clgamma(cplx z) {
    static constexpr double c[9] = {
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    };
    if (z.real() < 0.5) {
        return std::log(cplx(PI)) - std::log(std::sin(PI * z)) - clgamma(cplx(1.0) - z);
    }
    z -= 1.0;
    cplx x = c[0];
    for (int i = 1; i < 9; ++i) x += c[i] / (z + double(i));
    cplx t = z + 7.5;
    return 0.5 * std::log(2.0 * PI) + (z + 0.5) * std::log(t) - t + std::log(x);
}

inline cplx cgamma(cplx z) {
    return std::exp(clgamma(z));
}

inline cplx cdigamma(cplx z) {
    cplx res(0.0, 0.0);
    if (z.real() < 0.5) {
        // psi(z) = psi(1-z) - pi * cot(pi*z)
        cplx s = std::sin(PI * z), cs = std::cos(PI * z);
        return cdigamma(cplx(1.0) - z) - PI * cs / s;
    }
    while (z.real() < 10.0) {
        res -= cplx(1.0) / z;
        z += 1.0;
    }
    cplx iz = cplx(1.0) / z;
    cplx iz2 = iz * iz;
    res += std::log(z) - 0.5 * iz
           - iz2 * (1.0 / 12.0
           - iz2 * (1.0 / 120.0
           - iz2 * (1.0 / 252.0
           - iz2 * (1.0 / 240.0
           - iz2 * (1.0 / 132.0
           - iz2 * (691.0 / 32760.0
           - iz2 * (1.0 / 12.0)))))));
    return res;
}

// ============================================================================
// 3. Fast Hypergeometric Evaluators for F_-(z) and F_+(z)
//    F_-(z) = (1 + i*eta) * 2F1(-i*eta, 1 - i*eta; 2; z)
//    F_+(z) = 2F1(i*eta, 1 + i*eta; 1; z - i*0)
// ============================================================================
struct HypergeomCache {
    double eta;
    double e2p, em2p;
    cplx a_m, b_m;           // -i*eta, 1 - i*eta
    cplx c1_m, c2_m;         // DLMF 15.8.4 constants for F_-
    cplx tlead_m, pref2_m;   // DLMF 15.8.8 constants for F_-
    cplx psi_a1_m, psi_1ma_m;
    cplx G, G_conj;

    // For F_+(z) = 2F1(i*eta, 1+i*eta; 1; z - i*0)
    cplx a_p, b_p;           // i*eta, 1 + i*eta
    cplx c1_p, c2_p;         // DLMF 15.8.4 constants for F_+
    cplx tlead_p, pref2_p;   // DLMF 15.8.8 constants for F_+
    cplx psi_a1_p, psi_ma_p;

    explicit HypergeomCache(double eta_) : eta(eta_) {
        e2p = std::exp(2.0 * PI * eta);
        em2p = std::exp(-2.0 * PI * eta);

        a_m = cplx(0.0, -eta);
        b_m = cplx(1.0, -eta);
        c1_m = cgamma(cplx(1.0, 2.0 * eta)) / (cgamma(cplx(2.0, eta)) * cgamma(cplx(1.0, eta)));
        c2_m = cgamma(cplx(-1.0, -2.0 * eta)) / (cgamma(a_m) * cgamma(b_m));
        tlead_m = cplx(1.0) / (cgamma(b_m) * cgamma(cplx(2.0, eta)));
        pref2_m = cplx(-1.0) / (cgamma(a_m) * cgamma(cplx(1.0, eta)));
        psi_a1_m = cdigamma(b_m);
        psi_1ma_m = cdigamma(cplx(1.0, eta));

        G = 2.0 * cgamma(cplx(0.0, -2.0 * eta)) / (cgamma(a_m) * cgamma(b_m));
        G_conj = std::conj(G);

        // F_+(z) = 2F1(a, a+1; 1; z), a = i*eta, c = 1, c-a-b = -2i*eta
        a_p = cplx(0.0, eta);
        b_p = cplx(1.0, eta);
        c1_p = cgamma(cplx(0.0, -2.0 * eta)) / (cgamma(cplx(1.0, -eta)) * cgamma(cplx(0.0, -eta)));
        c2_p = cgamma(cplx(0.0, 2.0 * eta)) / (cgamma(a_p) * cgamma(b_p));
        // DLMF 15.8.8 with a, b=a+1, c=1, m=1: 1-c+a+m = a+1, c-a-m-k = -a-k
        tlead_p = cplx(1.0) / (cgamma(b_p) * cgamma(cplx(1.0, -eta)));
        pref2_p = cplx(-1.0) / (cgamma(a_p) * cgamma(cplx(0.0, -eta)));
        psi_a1_p = cdigamma(b_p);
        psi_ma_p = cdigamma(cplx(0.0, -eta));
    }

    // F_-(z + i*side*0) for real z >= 0 (side = +1 or -1 when z > 1)
    cplx F_minus(double z, int side = +1) const {
        cplx pref(1.0, eta);
        if (z <= 0.5) {
            cplx s(1.0, 0.0), term(1.0, 0.0);
            for (int n = 1; n <= 80; ++n) {
                term *= (a_m + double(n - 1)) * (b_m + double(n - 1)) / (double(n + 1) * double(n)) * z;
                s += term;
                if (std::norm(term) < 1e-32 * std::norm(s)) break;
            }
            return pref * s;
        } else if (z < 1.5) {
            double w = 1.0 - z;
            cplx pw;
            if (z < 1.0) {
                pw = std::pow(cplx(w), cplx(1.0, 2.0 * eta));
            } else {
                // 1 - (z + i*side*0) = (z - 1) * exp(-i*side*pi)
                double zm1 = z - 1.0;
                pw = -std::pow(cplx(zm1), cplx(1.0, 2.0 * eta)) * (side > 0 ? e2p : em2p);
            }
            cplx s1(1.0, 0.0), t1(1.0, 0.0);
            cplx c_s1(0.0, -2.0 * eta);
            for (int n = 1; n <= 80; ++n) {
                t1 *= (a_m + double(n - 1)) * (b_m + double(n - 1)) / ((c_s1 + double(n - 1)) * double(n)) * w;
                s1 += t1;
                if (std::norm(t1) < 1e-32 * std::norm(s1)) break;
            }
            cplx s2(1.0, 0.0), t2(1.0, 0.0);
            cplx a2(2.0, eta), b2(1.0, eta), c_s2(2.0, 2.0 * eta);
            for (int n = 1; n <= 80; ++n) {
                t2 *= (a2 + double(n - 1)) * (b2 + double(n - 1)) / ((c_s2 + double(n - 1)) * double(n)) * w;
                s2 += t2;
                if (std::norm(t2) < 1e-32 * std::norm(s2)) break;
            }
            return pref * (c1_m * s1 + pw * c2_m * s2);
        } else {
            cplx ln_mz(std::log(z), -side * PI);
            cplx mz_ma = std::exp(-a_m * ln_mz);
            cplx mz_mb = std::exp(-b_m * ln_mz);
            double w = 1.0 / z;
            cplx s2(0.0, 0.0), poch(1.0, 0.0);
            double pk1 = -EULER_GAMMA;
            double pk2 = -EULER_GAMMA + 1.0;
            cplx pak = psi_a1_m;
            cplx p1mak = psi_1ma_m;
            for (int k = 0; k < 80; ++k) {
                if (k > 0) {
                    poch *= (a_m + double(k)) * (a_m + double(k - 1)) / (double(k) * double(k + 1)) * w;
                    pk1 += 1.0 / k;
                    pk2 += 1.0 / (k + 1);
                    pak += cplx(1.0) / (a_m + double(k));
                    p1mak -= cplx(1.0) / (cplx(1.0) - a_m - double(k));
                }
                cplx term = poch * (ln_mz + pk1 + pk2 - pak - p1mak);
                s2 += term;
                if (std::norm(term) < 1e-32 * (std::norm(s2) + 1e-60)) break;
            }
            return pref * (tlead_m * mz_ma + pref2_m * mz_mb * s2);
        }
    }

    // F_+(z - i*0) for real z >= 0 (used for exact l=0 I1 kernel)
    cplx F_plus_minus0(double z) const {
        if (z <= 0.5) {
            cplx s(1.0, 0.0), term(1.0, 0.0);
            for (int n = 1; n <= 80; ++n) {
                term *= (a_p + double(n - 1)) * (b_p + double(n - 1)) / (double(n) * double(n)) * z;
                s += term;
                if (std::norm(term) < 1e-32 * std::norm(s)) break;
            }
            return s;
        } else if (z < 1.5) {
            double w = 1.0 - z;
            cplx pw;
            if (z < 1.0) {
                pw = std::pow(cplx(w), cplx(0.0, -2.0 * eta));
            } else {
                // 1 - (z - i*0) = (z - 1) * exp(+i*pi) => ((z-1)e^{i*pi})^{-2i*eta} = (z-1)^{-2i*eta} * e^{2*pi*eta}
                double zm1 = z - 1.0;
                pw = std::pow(cplx(zm1), cplx(0.0, -2.0 * eta)) * e2p;
            }
            cplx s1(1.0, 0.0), t1(1.0, 0.0);
            cplx c_s1(1.0, 2.0 * eta);
            for (int n = 1; n <= 80; ++n) {
                t1 *= (a_p + double(n - 1)) * (b_p + double(n - 1)) / ((c_s1 + double(n - 1)) * double(n)) * w;
                s1 += t1;
                if (std::norm(t1) < 1e-32 * std::norm(s1)) break;
            }
            cplx s2(1.0, 0.0), t2(1.0, 0.0);
            cplx a2(1.0, -eta), b2(0.0, -eta), c_s2(1.0, -2.0 * eta);
            for (int n = 1; n <= 80; ++n) {
                t2 *= (a2 + double(n - 1)) * (b2 + double(n - 1)) / ((c_s2 + double(n - 1)) * double(n)) * w;
                s2 += t2;
                if (std::norm(t2) < 1e-32 * std::norm(s2)) break;
            }
            return c1_p * s1 + pw * c2_p * s2;
        } else {
            // z - i*0 => -(z - i*0) = z * exp(+i*pi) => ln(-z) = ln(z) + i*pi
            cplx ln_mz(std::log(z), +PI);
            cplx mz_ma = std::exp(-a_p * ln_mz);
            cplx mz_mb = std::exp(-b_p * ln_mz);
            double w = 1.0 / z;
            cplx s2(0.0, 0.0), poch(1.0, 0.0);
            double pk1 = -EULER_GAMMA;
            double pk2 = -EULER_GAMMA + 1.0;
            cplx pak = psi_a1_p;
            cplx pmak = psi_ma_p;
            for (int k = 0; k < 80; ++k) {
                if (k > 0) {
                    poch *= (a_p + double(k)) * (a_p + double(k)) / (double(k) * double(k + 1)) * w;
                    pk1 += 1.0 / k;
                    pk2 += 1.0 / (k + 1);
                    pak += cplx(1.0) / (a_p + double(k));
                    pmak -= cplx(1.0) / (-a_p - double(k));
                }
                cplx term = poch * (ln_mz + pk1 + pk2 - pak - pmak);
                s2 += term;
                if (std::norm(term) < 1e-32 * (std::norm(s2) + 1e-60)) break;
            }
            return tlead_p * mz_ma + pref2_p * mz_mb * s2;
        }
    }
};

// ============================================================================
// 4. Strong-Interaction Kernels: W3, L_eta, M_eta, W4, W4_tilde
// ============================================================================
// 2F1(-i*eta, i*eta; 1; z) for 0 <= z <= 1 (real, since the parameters are complex conjugates).
// z <= 1/2: Gauss series. z > 1/2: DLMF 15.8.10 with c - a - b = m = 1 (logarithmic case),
//   2F1 = sinh(pi eta)/(pi eta) + w (eta sinh(pi eta)/pi) sum_k c_k w^k
//         * [ln w - psi(k+1) - psi(k+2) + 2 Re psi(1+k+i eta)],
//   w = 1 - z, c_k = |(1+i eta)_k|^2 / (k! (k+1)!).
inline double hyp2f1_conj_c1(double eta, double z) {
    if (z <= 0.5) {
        double s = 1.0, t = 1.0;
        for (int n = 1; n < 200; ++n) {
            t *= ((n - 1.0) * (n - 1.0) + eta * eta) / (double(n) * n) * z;
            s += t;
            if (std::abs(t) < 1e-17 * std::abs(s)) break;
        }
        return s;
    }
    if (eta == 0.0) return 1.0;
    const double w = 1.0 - z;
    const double S0 = std::sinh(PI * eta) / (PI * eta);
    const double pre = eta * std::sinh(PI * eta) / PI;
    const double lw = (w > 0.0) ? std::log(w) : 0.0;
    double sum = 0.0, ck = 1.0, wk = 1.0;
    double psi1 = -EULER_GAMMA, psi2 = 1.0 - EULER_GAMMA;   // psi(k+1), psi(k+2)
    double rps = cdigamma(cplx(1.0, eta)).real();             // Re psi(1+k+i eta)
    for (int k = 0; k < 200; ++k) {
        if (k > 0) {
            ck *= (k * k + eta * eta) / (double(k) * (k + 1));
            wk *= w;
            psi1 += 1.0 / k;
            psi2 += 1.0 / (k + 1);
            rps += k / (k * k + eta * eta);
        }
        double term = ck * wk * (lw - psi1 - psi2 + 2.0 * rps);
        sum += term;
        if (k > 3 && std::abs(term) < 1e-17 * (std::abs(sum) + 1e-300)) break;
    }
    return S0 + w * pre * sum;
}

// W3(eta, xi) in the Nicholson-type single-integral form of the 1D paper (Nagy, Fejes, Kincses, Csanad):
//   W3 = (2 e^{-pi eta}/pi) int_0^{pi/2} dtheta Q_eta(xi tan theta),
//   Q_eta(p) = e^{2 eta arctan p} 2F1(-i eta, i eta; 1; p^2/(1+p^2)).
// The integrand is smooth (a w ln w endpoint term at theta = pi/2); 32 Gauss points give ~1e-7.
inline double eval_W3(double eta, double xi, const GLRule& gl_th) {
    if (eta == 0.0) return 1.0;
    double acc = 0.0;
    const int nth = (int)gl_th.x.size();
    for (int it = 0; it < nth; ++it) {
        double th = 0.25 * PI * (gl_th.x[it] + 1.0);
        double wth = 0.25 * PI * gl_th.w[it];
        double p = xi * std::tan(th);
        double z = p * p / (1.0 + p * p);
        acc += wth * std::exp(2.0 * eta * std::atan(p)) * hyp2f1_conj_c1(eta, z);
    }
    return 2.0 * std::exp(-PI * eta) / PI * acc;
}

// Fast composite Gauss-Legendre on log-s = t in [-24, 16] with adaptive breakpoints
inline cplx eval_L_eta(double eta, double c, const GLRule& gl16) {
    if (eta == 0.0) {
        // L_0(c) = ln(c + 1 - i0) - ln(c - i0)
        cplx l1 = std::log(cplx(c + 1.0, -1e-30));
        cplx l2 = std::log(cplx(c, -1e-30));
        return l1 - l2;
    }
    double bps[16];
    int nb = 0;
    auto add_bp = [&](double t) {
        if (t > -24.0 + 1e-6 && t < 16.0 - 1e-6) bps[nb++] = t;
    };
    bps[nb++] = -24.0;
    bps[nb++] = -12.0;
    bps[nb++] = -4.0;
    bps[nb++] = 0.0;
    bps[nb++] = 4.0;
    bps[nb++] = 16.0;
    if (std::abs(c) > 1e-12) {
        double tc = std::log(std::abs(c));
        add_bp(tc); add_bp(tc - 1.5); add_bp(tc + 1.5);
    }
    if (std::abs(c + 1.0) > 1e-12) {
        double tc1 = std::log(std::abs(c + 1.0));
        add_bp(tc1); add_bp(tc1 - 1.5); add_bp(tc1 + 1.5);
    }
    std::sort(bps, bps + nb);
    // Deduplicate close points
    int nbu = 1;
    for (int i = 1; i < nb; ++i) {
        if (bps[i] - bps[nbu - 1] > 0.15) bps[nbu++] = bps[i];
    }
    bps[nbu - 1] = 16.0;

    cplx total(0.0, 0.0);
    cplx ieta(0.0, eta);
    cplx em1(-1.0, eta), ep1(-1.0, -eta);
    const int nq = (int)gl16.x.size();
    for (int k = 0; k < nbu - 1; ++k) {
        double a = bps[k], b = bps[k + 1];
        double half = 0.5 * (b - a), mid = 0.5 * (b + a);
        for (int i = 0; i < nq; ++i) {
            double t = mid + half * gl16.x[i];
            double s = std::exp(t);
            cplx p1 = std::pow(cplx(1.0, 1.0 / s), ieta);
            cplx p2 = std::pow(cplx(c, -s), em1);
            cplx p3 = std::pow(cplx(c + 1.0, -s), ep1);
            total += (half * gl16.w[i] * s) * (p1 * p2 * p3);
        }
    }
    return cplx(0.0, -1.0) * total;
}

inline cplx eval_M_eta(double eta, double u, double mu, const GLRule& gl16) {
    double Delta = u * u - u * mu;
    if (eta == 0.0) {
        return std::log(cplx(Delta / (u * u), 1e-30));
    }
    double bps[16];
    int nb = 0;
    auto add_bp = [&](double t) {
        if (t > -24.0 + 1e-6 && t < 16.0 - 1e-6) bps[nb++] = t;
    };
    bps[nb++] = -24.0;
    bps[nb++] = -12.0;
    bps[nb++] = -4.0;
    bps[nb++] = 0.0;
    bps[nb++] = 4.0;
    bps[nb++] = 16.0;
    if (std::abs(Delta) > 1e-12) {
        double td = std::log(std::abs(Delta));
        add_bp(td); add_bp(td - 1.5); add_bp(td + 1.5);
    }
    if (u > 1e-12) {
        double tu = std::log(u);
        add_bp(tu); add_bp(tu - 1.5); add_bp(tu + 1.5);
    }
    std::sort(bps, bps + nb);
    int nbu = 1;
    for (int i = 1; i < nb; ++i) {
        if (bps[i] - bps[nbu - 1] > 0.15) bps[nbu++] = bps[i];
    }
    bps[nbu - 1] = 16.0;

    cplx total(0.0, 0.0);
    cplx ieta(0.0, eta);
    cplx mieta(0.0, -eta);
    const int nq = (int)gl16.x.size();
    for (int k = 0; k < nbu - 1; ++k) {
        double a = bps[k], b = bps[k + 1];
        double half = 0.5 * (b - a), mid = 0.5 * (b + a);
        for (int i = 0; i < nq; ++i) {
            double t = mid + half * gl16.x[i];
            double s = std::exp(t);
            double num = s * s + u * u;
            cplx den(s * s + Delta, s);
            cplx fac = std::pow(cplx(1.0, 1.0 / s), ieta)
                     * std::exp(ieta * std::log(num))
                     * std::pow(den, mieta);
            cplx br = cplx(2.0 * s / num, 0.0) - cplx(2.0 * s, 1.0) / den;
            total += (half * gl16.w[i] * s) * (fac * br);
        }
    }
    return total;
}

inline cplx eval_W4(double eta, double u, const GLRule& gl16) {
    return eval_L_eta(eta, -u, gl16) - eval_L_eta(eta, u, gl16);
}

inline cplx eval_W4_tilde(double eta, double u, double mu, const GLRule& gl16) {
    return eval_M_eta(eta, u, -mu, gl16) - eval_M_eta(eta, u, mu, gl16);
}

// ----------------------------------------------------------------------------
// Multipole kernels W4^(l)(eta, xi), l = 0, 2, ..., Lmax, from ONE s-integral.
//
// In the 2D formula for I4 the mu-integral of P_l(mu) can be done before the s-integral:
//   W4^(l)(eta, xi) = int_0^inf ds (1 + i/s)^{i eta} d/ds [ (A/xi)^{i eta} Pi_l(zeta) ],
//   A = s^2 + xi^2,   zeta = xi + (s^2 + i s)/xi   (Im zeta > 0),
//   Pi_l(zeta) = int_{-1}^{1} dmu P_l(mu) (zeta - mu)^{-1 - i eta}.
// Pi_l is a Legendre function of the second kind of order i eta, up to a factor:
//   Pi_l = 2 e^{pi eta} / Gamma(1 + i eta) (zeta^2 - 1)^{-i eta/2} Q_l^{i eta}(zeta).
// It is computed from Pi_0 (closed form) and the three-term recurrence
//   (l + 1 - i eta) Pi_{l+1} = (2l + 1) zeta Pi_l - (l + i eta) Pi_{l-1},
// forward near the cut [-1, 1] and backward (Miller) away from it, where Pi_l is the
// minimal solution. The derivative follows from
//   (zeta^2 - 1) Pi_l' = (l - i eta) zeta Pi_l - (l + i eta) Pi_{l-1}   (l >= 1).
// For l = 0 this is W4 = L_eta(-xi) - L_eta(xi). No mu-quadrature and no W4_tilde are
// needed, so the logarithmic singularity of W4_tilde at mu = xi does not appear.
// ----------------------------------------------------------------------------
namespace detail {

// log(1 + w) for complex w, accurate for small |w|
inline cplx clog1p(cplx w) {
    const cplx u = cplx(1.0) + w;
    const cplx um1 = u - cplx(1.0);
    if (um1 == cplx(0.0)) return w;
    return std::log(u) * (w / um1);
}

constexpr int W4_LMAX_CAP = 64;      // largest Lmax of eval_W4_multipole
constexpr int W4_MILLER_MAX = 256;   // largest starting index of the backward recurrence

// Pi_l(zeta) and dPi_l/dzeta for l = 0..L (L <= W4_LMAX_CAP), Im zeta > 0.
inline void legendre_q_moments(double eta, cplx zeta, int L, cplx* Pi, cplx* dPi) {
    const cplx ie(0.0, eta);
    const cplx zm = zeta - 1.0;
    const cplx lm = std::log(zm);
    const cplx d = clog1p(2.0 / zm);         // ln((zeta + 1)/(zeta - 1)): small for large |zeta|
    const cplx hd = 0.5 * d;
    const cplx m = lm + hd;                  // [ln(zeta - 1) + ln(zeta + 1)] / 2

    // Pi_0 = [(zeta-1)^{-i eta} - (zeta+1)^{-i eta}] / (i eta) = 2 e^{-i eta m} sin(eta d/2) / eta
    const cplx ehd = eta * hd;
    const cplx sin_over_eta = (std::abs(ehd) < 1e-3)
        ? hd * (1.0 - ehd * ehd / 6.0 * (1.0 - ehd * ehd / 20.0))
        : std::sin(ehd) / eta;
    Pi[0] = 2.0 * std::exp(-ie * m) * sin_over_eta;
    // Pi_0' = -[(zeta-1)^{-1-i eta} - (zeta+1)^{-1-i eta}] = -2 e^{-nu m} sinh(nu d/2), nu = 1 + i eta
    const cplx nu(1.0, eta);
    dPi[0] = -2.0 * std::exp(-nu * m) * std::sinh(nu * hd);
    if (L == 0) return;

    // rho = |zeta + sqrt(zeta^2 - 1)| >= 1: the growth factor of the dominant solution per step
    const cplx zz1 = zeta * zeta - 1.0;
    double rho = std::abs(zeta + std::sqrt(zz1));
    if (rho < 1.0) rho = 1.0 / rho;
    // forward recurrence loses rho^(2L) in relative accuracy: allow 1e5
    const double rho_fwd = std::min(2.0, std::max(1.15, std::exp(11.5 / (2.0 * L))));

    if (rho < rho_fwd) {
        // Pi_1 = zeta Pi_0 - [(zeta+1)^{1-i eta} - (zeta-1)^{1-i eta}] / (1 - i eta)
        const cplx om(1.0, -eta);
        Pi[1] = zeta * Pi[0] - (std::exp(om * (lm + d)) - std::exp(om * lm)) / om;
        for (int l = 1; l < L; ++l)
            Pi[l + 1] = ((2.0 * l + 1.0) * zeta * Pi[l] - (double(l) + ie) * Pi[l - 1]) / (double(l + 1) - ie);
    } else {
        // Miller: start at n with y_{n+1} = 0, y_n = tiny, recur down, normalise with Pi_0
        int n = L + 2 + int(std::ceil(19.6 / std::log(rho)));
        if (n > W4_MILLER_MAX) n = W4_MILLER_MAX;
        cplx y[W4_LMAX_CAP + 1];
        cplx yp1(0.0, 0.0), yl(1e-200, 0.0);          // y_{l+1}, y_l at l = n
        if (n <= L) y[n] = yl;
        for (int l = n; l >= 1; --l) {
            // (l + i eta) y_{l-1} = (2l + 1) zeta y_l - (l + 1 - i eta) y_{l+1}
            cplx ym1 = ((2.0 * l + 1.0) * zeta * yl - (double(l + 1) - ie) * yp1) / (double(l) + ie);
            yp1 = yl; yl = ym1;
            if (std::abs(yl.real()) + std::abs(yl.imag()) > 1e150) {   // rescale against overflow
                yl *= 1e-150; yp1 *= 1e-150;
                for (int j = l; j <= std::min(L, n); ++j) y[j] *= 1e-150;
            }
            if (l - 1 <= L) y[l - 1] = yl;
        }
        const cplx scale = Pi[0] / y[0];
        for (int l = 1; l <= L; ++l) Pi[l] = y[l] * scale;
    }
    for (int l = 1; l <= L; ++l)
        dPi[l] = ((double(l) - ie) * zeta * Pi[l] - (double(l) + ie) * Pi[l - 1]) / zz1;
}

}  // namespace detail

// out[il] = W4^(2 il)(eta, xi), il = 0..Lmax/2, for xi > 0, xi != 1. gl: Gauss-Legendre rule per panel.
inline void eval_W4_multipole(double eta, double xi, int Lmax, const GLRule& gl, cplx* out) {
    if (Lmax < 0 || Lmax > detail::W4_LMAX_CAP)
        throw std::invalid_argument("eval_W4_multipole: Lmax must be in [0, 64]");
    const int n_ell = Lmax / 2 + 1;
    for (int il = 0; il < n_ell; ++il) out[il] = cplx(0.0, 0.0);

    // Panels in t = ln s. The integrand varies on the scales s ~ xi (A), s ~ sqrt(xi) and
    // s ~ xi |1 - xi| (zeta - 1), and s ~ 1 (the weight); below all of them it falls like s,
    // above all of them like s^-2.
    const double lx = std::log(xi);
    double sc[4] = {lx, 0.5 * lx, 0.0, lx};
    if (std::abs(1.0 - xi) > 0.0) sc[3] = lx + std::log(std::abs(1.0 - xi));
    std::sort(sc, sc + 4);
    const double core_lo = sc[0] - 3.0, core_hi = sc[3] + 3.0;
    const double width = std::max(1.0, (core_hi - core_lo) / 120.0);
    double edges[160];
    int ne = 0;
    for (double off : {-30.0, -14.0, -6.0, -2.0}) edges[ne++] = core_lo + off;
    double prev = core_lo;
    edges[ne++] = prev;
    for (int i = 0; i <= 4; ++i) {
        const double target = (i < 4) ? sc[i] : core_hi;
        if (target - prev < 1e-9) continue;
        const int np = int(std::ceil((target - prev) / width));   // panels no wider than `width`
        for (int j = 1; j <= np; ++j) edges[ne++] = prev + (target - prev) * j / np;
        prev = target;
    }
    for (double off : {2.0, 6.0, 14.0, 30.0}) edges[ne++] = core_hi + off;

    const cplx ie(0.0, eta);
    const int nq = (int)gl.x.size();
    cplx Pi[detail::W4_LMAX_CAP + 1], dPi[detail::W4_LMAX_CAP + 1];
    for (int k = 0; k + 1 < ne; ++k) {
        const double a = edges[k], b = edges[k + 1];
        const double half = 0.5 * (b - a), mid = 0.5 * (b + a);
        for (int i = 0; i < nq; ++i) {
            const double t = mid + half * gl.x[i];
            const double s = std::exp(t);
            const double A = s * s + xi * xi;
            const cplx zeta(xi + s * s / xi, s / xi);
            detail::legendre_q_moments(eta, zeta, Lmax, Pi, dPi);
            const cplx w = std::exp(ie * std::log(cplx(1.0, 1.0 / s)));      // (1 + i/s)^{i eta}
            const cplx pref = std::exp(ie * std::log(A / xi));               // (A/xi)^{i eta}
            const cplx dzeta(2.0 * s / xi, 1.0 / xi);
            const cplx fac = (half * gl.w[i] * s) * w * pref;
            const cplx dlnA = ie * (2.0 * s / A);
            for (int il = 0; il < n_ell; ++il)
                out[il] += fac * (dlnA * Pi[2 * il] + dPi[2 * il] * dzeta);
        }
    }
}

// Node i of the radial quadrature over x in (0, 1), used for the "lo" (u = x) and "hi"
// (u = 1/x) halves of every xi-integral. x = 3t^2 - 2t^3 clusters the nodes at both ends:
// at x -> 1 the kernels behave like sin(eta ln(1-x)) and ln(1-x) (the point u = 1),
// and at x -> 0 the "hi" half samples the source at large q. With plain Gauss-Legendre
// in x, 48 nodes leave ~1e-4 in C near the peak; with this map 32 nodes give ~1e-5.
inline void radial_node(const GLRule& gl, int i, double& x, double& w) {
    double t = 0.5 * (gl.x[i] + 1.0), wt = 0.5 * gl.w[i];
    x = t * t * (3.0 - 2.0 * t);
    w = 6.0 * t * (1.0 - t) * wt;
}

// ============================================================================
// 5. Legendre Polynomials, Derivatives, and Orthonormal Real Spherical Harmonics
// ============================================================================
inline double legendre_P(int l, double x) {
    if (l == 0) return 1.0;
    if (l == 1) return x;
    double p0 = 1.0, p1 = x;
    for (int k = 2; k <= l; ++k) {
        double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
        p0 = p1; p1 = p2;
    }
    return p1;
}

inline double legendre_dP(int l, double x) {
    if (l == 0) return 0.0;
    if (l == 1) return 1.0;
    double p0 = 1.0, p1 = x;
    double d0 = 0.0, d1 = 1.0;
    for (int k = 2; k <= l; ++k) {
        double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
        double d2 = ((2 * k - 1) * (p1 + x * d1) - (k - 1) * d0) / k;
        p0 = p1; p1 = p2;
        d0 = d1; d1 = d2;
    }
    return d1;
}

// Associated Legendre P_l^m(x) WITHOUT Condon-Shortley phase (m >= 0)
inline double assoc_legendre(int l, int m, double x) {
    double pmm = 1.0;
    if (m > 0) {
        double somx2 = std::sqrt(std::max(0.0, (1.0 - x) * (1.0 + x)));
        double fact = 1.0;
        for (int i = 1; i <= m; ++i) {
            pmm *= fact * somx2;
            fact += 2.0;
        }
    }
    if (l == m) return pmm;
    double pmmp1 = x * (2 * m + 1) * pmm;
    if (l == m + 1) return pmmp1;
    double pll = 0.0;
    for (int ll = m + 2; ll <= l; ++ll) {
        pll = (x * (2 * ll - 1) * pmmp1 - (ll + m - 1) * pmm) / (ll - m);
        pmm = pmmp1;
        pmmp1 = pll;
    }
    return pll;
}

// Orthonormal real spherical harmonic Y_{l,m}(u) for even l, even m >= 0
inline double real_Ylm(int l, int m, const Vec3& u) {
    double cth = std::clamp(u[2], -1.0, 1.0);
    double plm = assoc_legendre(l, m, cth);
    // Normalization factor: sqrt((2l+1)/(4pi)) for m=0; sqrt((2l+1)/(2pi) * (l-m)!/(l+m)!) for m>0
    double ratio = 1.0;
    for (int k = l - m + 1; k <= l + m; ++k) ratio /= double(k);
    if (m == 0) {
        return std::sqrt((2 * l + 1) / (4.0 * PI)) * plm;
    } else {
        double phi = std::atan2(u[1], u[0]);
        return std::sqrt((2 * l + 1) / (2.0 * PI) * ratio) * plm * std::cos(m * phi);
    }
}

// ============================================================================
// 6. 3x3 Symmetric Eigendecomposition (Jacobi rotations — exact to 1e-15)
// ============================================================================
struct Eigen3 {
    Vec3 evals;
    Mat3 evecs; // columns are orthonormal eigenvectors: A * v_j = evals[j] * v_j
};

inline Eigen3 eig_sym3(Mat3 A) {
    Mat3 V = {{{1,0,0}, {0,1,0}, {0,0,1}}};
    for (int iter = 0; iter < 50; ++iter) {
        int p = 0, q = 1;
        double mx = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > mx) { mx = std::abs(A[0][2]); p = 0; q = 2; }
        if (std::abs(A[1][2]) > mx) { mx = std::abs(A[1][2]); p = 1; q = 2; }
        if (mx < 1e-15) break;
        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                : (-1.0 / (-tau + std::hypot(1.0, tau)));
        double c = 1.0 / std::hypot(1.0, t);
        double s = t * c;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r != p && r != q) {
                double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq;
                A[r][q] = A[q][r] = s * arp + c * arq;
            }
            double vrp = V[r][p], vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }
    return {{A[0][0], A[1][1], A[2][2]}, V};
}

// ============================================================================
// 7. 3D Proton-Proton Source & Scattering Parameters
// ============================================================================
struct PPParams {
    double f0 = 7.82;          // fm (singlet scattering length, Lednicky sign: >0 attractive)
    double d0 = 2.77;          // fm (singlet effective range)
    bool include_finite_range = true;
};

struct Source3D {
    // Symmetric 3x3 scale matrix R^2 in LCMS [fm^2], ordering (out, side, long)
    Mat3 R2_lcms = {{{4.0*4.0, 0.0, 0.0}, {0.0, 3.5*3.5, 0.0}, {0.0, 0.0, 4.5*4.5}}};
    double alpha = 1.6;        // Levy index in (0, 2]
    double lambda = 1.0;       // intercept parameter
    double beta_T = 0.0;       // pair transverse velocity (LCMS -> PCMS boost along out)
    double tau_lcms = 0.0;     // optional independent LCMS emission duration [fm]

    static Source3D diagonal(double Ro, double Rs, double Rl, double alpha_, double lambda_ = 1.0, double betaT_ = 0.0) {
        Source3D s;
        s.R2_lcms = {{{Ro*Ro, 0.0, 0.0}, {0.0, Rs*Rs, 0.0}, {0.0, 0.0, Rl*Rl}}};
        s.alpha = alpha_;
        s.lambda = lambda_;
        s.beta_T = betaT_;
        return s;
    }

    static Source3D with_cross_terms(double Ro, double Rs, double Rl,
                                     double Ros2, double Rol2, double Rsl2,
                                     double alpha_, double lambda_ = 1.0, double betaT_ = 0.0) {
        Source3D s;
        s.R2_lcms = {{{Ro*Ro, Ros2, Rol2}, {Ros2, Rs*Rs, Rsl2}, {Rol2, Rsl2, Rl*Rl}}};
        s.alpha = alpha_;
        s.lambda = lambda_;
        s.beta_T = betaT_;
        return s;
    }

    double gamma_T() const { return 1.0 / std::sqrt(1.0 - beta_T * beta_T); }

    // R^2_PCMS = Lambda * R^2_LCMS * Lambda, Lambda = diag(gamma_T, 1, 1)
    Mat3 R2_pcms() const {
        double g = gamma_T();
        Mat3 M = R2_lcms;
        M[0][0] *= g * g;
        M[0][1] *= g; M[1][0] *= g;
        M[0][2] *= g; M[2][0] *= g;
        return M;
    }

    // Transform LCMS momentum Q_lcms [MeV/c] to PCMS half-relative momentum k_pcms [fm^-1]
    Vec3 k_pcms_from_Q_lcms(const Vec3& Q_lcms_mev) const {
        double g = gamma_T();
        return {
            Q_lcms_mev[0] / (2.0 * g * HBARC),
            Q_lcms_mev[1] / (2.0 * HBARC),
            Q_lcms_mev[2] / (2.0 * HBARC)
        };
    }

    // Evaluate f_PCMS(q) where q is in fm^-1
    double f_pcms(const Vec3& q) const {
        Mat3 M = R2_pcms();
        double quad = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                quad += q[i] * M[i][j] * q[j];
        double arg = std::pow(std::max(0.0, quad), 0.5 * alpha);
        if (tau_lcms > 0.0 && beta_T > 0.0) {
            arg += std::pow(std::abs(gamma_T() * beta_T * tau_lcms * q[0]), alpha);
        }
        return std::exp(-arg);
    }

    // Spherical average f_s(q) of f_PCMS over the directions of q.
    // With tau_lcms > 0 and cross terms, f is even only under q -> -q (not under
    // reflections of the single axes), so the average runs over a full hemisphere.
    double f_s(double q) const {
        static const GLRule glu = make_gauss_legendre(N_FS_U);
        const Mat3 M = R2_pcms();
        const bool has_tau = (tau_lcms > 0.0 && beta_T > 0.0);
        const double ts = gamma_T() * beta_T * tau_lcms * q;
        double acc = 0.0;
        for (int iu = 0; iu < N_FS_U; ++iu) {
            double u = 0.5 * (glu.x[iu] + 1.0), wu = 0.5 * glu.w[iu];
            double su = std::sqrt(1.0 - u * u);
            double sphi = 0.0;
            for (int ip = 0; ip < N_FS_PHI; ++ip) {   // periodic trapezoid in phi
                double phi = 2.0 * PI * (ip + 0.5) / N_FS_PHI;
                const double n[3] = {su * std::cos(phi), su * std::sin(phi), u};
                double quad = 0.0;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) quad += n[i] * M[i][j] * n[j];
                double arg = std::pow(std::max(0.0, q * q * quad), 0.5 * alpha);
                if (has_tau) arg += std::pow(std::abs(ts * n[0]), alpha);
                sphi += std::exp(-arg);
            }
            acc += wu * sphi / N_FS_PHI;
        }
        return acc;
    }
    static constexpr int N_FS_U = 16, N_FS_PHI = 48;

    // Exact D_PCMS(0) [fm^-3]
    double D0_pcms() const {
        Mat3 M = R2_pcms();
        Eigen3 eig = eig_sym3(M);
        if (eig.evals[0] <= 0 || eig.evals[1] <= 0 || eig.evals[2] <= 0)
            throw std::runtime_error("R2_pcms is not positive definite!");
        if (tau_lcms == 0.0 || beta_T == 0.0) {
            double det_R = std::sqrt(eig.evals[0] * eig.evals[1] * eig.evals[2]);
            return std::tgamma(3.0 / alpha) / (2.0 * PI * PI * alpha * det_R);
        }
        // Numerical integral if tau_lcms > 0: D(0) = 1/(2pi^2) int_0^inf q^2 f_s(q) dq
        auto glq = make_gauss_legendre(48);
        double Rscale = std::cbrt(std::sqrt(eig.evals[0] * eig.evals[1] * eig.evals[2]));
        double acc = 0.0;
        for (int iq = 0; iq < 48; ++iq) {
            double t = 0.5 * (glq.x[iq] + 1.0);
            double wt = 0.5 * glq.w[iq];
            double q = (1.0 / Rscale) * t / (1.0 - t);
            double dq = (1.0 / Rscale) / ((1.0 - t) * (1.0 - t)) * wt;
            acc += dq * q * q * f_s(q);
        }
        return acc / (2.0 * PI * PI);
    }
};

// Coulomb + strong pp scattering quantities at scalar k [fm^-1]
struct PPScattering {
    double k, eta, Ac;
    cplx N, gamma_1mieta, fc;
    double h_eta;

    PPScattering(double k_, const PPParams& pp) : k(k_) {
        eta = 1.0 / (k * A_BOHR_PP);
        Ac = 2.0 * PI * eta / (std::exp(2.0 * PI * eta) - 1.0);
        gamma_1mieta = cgamma(cplx(1.0, -eta));
        N = std::exp(-0.5 * PI * eta) * std::conj(gamma_1mieta);
        h_eta = cdigamma(cplx(1.0, eta)).real() - std::log(eta);
        cplx inv_fc(1.0 / pp.f0 + 0.5 * pp.d0 * k * k - (2.0 / A_BOHR_PP) * h_eta, -k * Ac);
        fc = cplx(1.0) / inv_fc;
    }

    double assemble_C(double I1, double I2, double I3, cplx I4,
                      double D0, double lambda, const PPParams& pp) const {
        double c_coul = Ac * (I1 - 0.5 * I2);
        double c_I4 = 2.0 * k * std::exp(0.5 * PI * eta) * Ac *
                      (cplx(0.0, 1.0) * std::conj(N) * std::conj(fc) * I4).real();
        double c_I3 = 2.0 * k * k * std::exp(PI * eta) * Ac * Ac * std::norm(fc) * I3;
        double c_fr = pp.include_finite_range ? (-PI * D0 * Ac * std::norm(fc) * pp.d0) : 0.0;
        return 1.0 - lambda + lambda * (c_coul + c_I4 + c_I3 + c_fr);
    }
};

struct MasterIntegrals {
    double I1 = 0.0;
    double I2 = 0.0;
    double I3 = 0.0;
    cplx I4{0.0, 0.0};
    double C = 1.0;
};

// ============================================================================
// 8. METHOD A: Exact Direct 3D Fourier-Space Calculator (Zero Truncation)
// ============================================================================
class PP3DExact {
public:
    int n_a = 24, n_beta = 24, n_b = 24, n_y = 28;
    int n_x = 28, n_th = 12, n_phi = 16;
    GLRule gl_a, gl_beta, gl_b, gl_y, gl_x, gl_th, gl16, gl24;

    PP3DExact(int na = 24, int nbeta = 24, int nb = 24, int ny = 28,
              int nx = 28, int nth = 12, int nphi = 16)
        : n_a(na), n_beta(nbeta), n_b(nb), n_y(ny), n_x(nx), n_th(nth), n_phi(nphi),
          gl_a(make_gauss_legendre(na)), gl_beta(make_gauss_legendre(nbeta)),
          gl_b(make_gauss_legendre(nb)), gl_y(make_gauss_legendre(ny)),
          gl_x(make_gauss_legendre(nx)), gl_th(make_gauss_legendre(nth)),
          gl16(make_gauss_legendre(16)), gl24(make_gauss_legendre(24)) {}

    MasterIntegrals evaluate_pcms(const Vec3& k_vec, const Source3D& src, const PPParams& pp) const {
        double k = std::sqrt(k_vec[0]*k_vec[0] + k_vec[1]*k_vec[1] + k_vec[2]*k_vec[2]);
        PPScattering sc(k, pp);
        double eta = sc.eta;
        HypergeomCache hg(eta);

        // Build orthonormal basis (e_par, e_p1, e_p2) around k_vec
        Vec3 e_par = {k_vec[0]/k, k_vec[1]/k, k_vec[2]/k};
        Vec3 tmp = (std::abs(e_par[2]) < 0.9) ? Vec3{0,0,1} : Vec3{1,0,0};
        Vec3 e_p1 = {
            tmp[1]*e_par[2] - tmp[2]*e_par[1],
            tmp[2]*e_par[0] - tmp[0]*e_par[2],
            tmp[0]*e_par[1] - tmp[1]*e_par[0]
        };
        double n1 = std::sqrt(e_p1[0]*e_p1[0] + e_p1[1]*e_p1[1] + e_p1[2]*e_p1[2]);
        e_p1 = {e_p1[0]/n1, e_p1[1]/n1, e_p1[2]/n1};
        Vec3 e_p2 = {
            e_par[1]*e_p1[2] - e_par[2]*e_p1[1],
            e_par[2]*e_p1[0] - e_par[0]*e_p1[2],
            e_par[0]*e_p1[1] - e_par[1]*e_p1[0]
        };

        // Transform R2_pcms into (e_par, e_p1, e_p2) frame: A = E^T R2 E
        Mat3 R2 = src.R2_pcms();
        Vec3 E[3] = {e_par, e_p1, e_p2};
        double A[3][3] = {};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double s = 0.0;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        s += E[i][r] * R2[r][c] * E[j][c];
                A[i][j] = s;
            }

        // Precompute azimuthal arrays for fast f_bar(q_par, q_perp)
        std::vector<double> B_phi(n_phi), C_phi(n_phi), c_out_par(n_phi), c_out_perp(n_phi);
        double A00 = A[0][0];
        bool has_tau = (src.tau_lcms > 0.0 && src.beta_T > 0.0);
        double tau_scale = src.gamma_T() * src.beta_T * src.tau_lcms;
        for (int ip = 0; ip < n_phi; ++ip) {
            double phi = 2.0 * PI * ip / n_phi;
            double cp = std::cos(phi), sp = std::sin(phi);
            B_phi[ip] = A[0][1] * cp + A[0][2] * sp;
            C_phi[ip] = A[1][1] * cp * cp + A[2][2] * sp * sp + 2.0 * A[1][2] * cp * sp;
            c_out_par[ip] = e_par[0];
            c_out_perp[ip] = e_p1[0] * cp + e_p2[0] * sp;
        }

        auto f_bar = [&](double qp, double qperp) -> double {
            double acc = 0.0;
            double qp2 = qp * qp, qperp2 = qperp * qperp, qpp = 2.0 * qp * qperp;
            for (int ip = 0; ip < n_phi; ++ip) {
                double quad = A00 * qp2 + qpp * B_phi[ip] + qperp2 * C_phi[ip];
                double arg = std::pow(std::max(0.0, quad), 0.5 * src.alpha);
                if (has_tau) {
                    arg += std::pow(std::abs(tau_scale * (qp * c_out_par[ip] + qperp * c_out_perp[ip])), src.alpha);
                }
                acc += std::exp(-arg);
            }
            return acc / n_phi;
        };

        double f_2k = f_bar(2.0 * k, 0.0);

        // --- 1. I1 via Nagy et al. (2026) Eq. (40) with Lorentzian flattening beta = |a|*tan(th) ---
        auto eval_A1_a = [&](double a) -> double {
            double Y = (a >= -1.0 && a <= 0.0) ? hg.e2p : 1.0;
            cplx Fm = hg.F_minus(1.0 / (a * a), a > 0.0 ? +1 : -1);
            cplx ph = std::pow(cplx(std::abs(a) / std::abs(a + 1.0)), cplx(0.0, 2.0 * eta));
            cplx cg = hg.G_conj * cplx(0.0, 2.0) / (cplx(a, -1.0) * cplx(a, -1.0));
            // Term 1: integral over beta with 1/(beta*(beta^2+1)) => beta = tan(th), th in (0, pi/2)
            // dbeta / (beta*(beta^2+1)) = dth / tan(th) -> better: beta = s/(1-s), or split.
            // Actually beta = tan(th): dbeta/(beta^2+1) = dth, so dbeta/(beta*(beta^2+1)) = dth / tan(th)
            // Note: f1(-1, beta) = f(q) - 1 = O(beta^alpha), so near beta=0 it's integrable.
            double acc1 = 0.0, acc2 = 0.0;
            double aa = std::abs(a);
            double c1_re = (ph * cg).real();
            double c2_re = (ph * Fm).real();
            for (int ib = 0; ib < n_beta; ++ib) {
                double u = 0.5 * (gl_beta.x[ib] + 1.0);
                double wu = 0.5 * gl_beta.w[ib];
                // Use u^2 clustering near 0 for smooth Levy behavior at small beta
                double s = u * u;
                double ds = 2.0 * u * wu;
                double th = 0.5 * PI * s;
                double dth = 0.5 * PI * ds;
                // Term 1: beta1 = tan(th) => dbeta/(beta*(beta^2+1)) = dth / tan(th)
                double b1 = std::tan(th);
                double fac1 = -2.0 * k * b1 / (1.0 + b1 * b1);
                double f1_m1 = f_bar(fac1 * b1, std::abs(fac1)) - 1.0;
                acc1 += dth * (f1_m1 / b1);

                // Term 2: beta2 = |a|*tan(th) => dbeta/(beta*(a^2+beta^2)) = dth / (a^2 * tan(th))
                double b2 = aa * b1;
                double fac2 = 2.0 * k * a * b2 / (a * a + b2 * b2);
                double f1_ab = f_bar(fac2 * b2, std::abs(fac2 * a)) - 1.0;
                acc2 += dth * (f1_ab / (a * a * b1));
            }
            return (a * Y / (a + 1.0)) * (c1_re * acc1 - c2_re * acc2);
        };

        double A1_int = 0.0;
        for (int ia = 0; ia < n_a; ++ia) {
            double u = 0.5 * (gl_a.x[ia] + 1.0);
            double wu = 0.5 * gl_a.w[ia];
            double s = u * u, ds = 2.0 * u * wu;
            // Region 1a: (-2, -1): a = -1 - s (clusters near -1)
            A1_int += ds * eval_A1_a(-1.0 - s);
            // Region 1b: (-inf, -2): a = -1 - 1/u^2 => da = 2*du/u^3
            A1_int += (2.0 * wu / (u * u * u)) * eval_A1_a(-1.0 - 1.0 / (u * u));
            // Region 2: (-1, 0): split at -0.5 with clustering at both -1 and 0
            A1_int += (0.5 * ds) * eval_A1_a(-1.0 + 0.5 * s);
            A1_int += (0.5 * ds) * eval_A1_a(-0.5 * s);
            // Region 3a: (0, 1): split at 0.5 with clustering at 0 and 1
            A1_int += (0.5 * ds) * eval_A1_a(0.5 * s);
            A1_int += (0.5 * ds) * eval_A1_a(1.0 - 0.5 * s);
            // Region 3b: (1, 2): a = 1 + s (clusters near 1)
            A1_int += ds * eval_A1_a(1.0 + s);
            // Region 3c: (2, inf): a = 1 + 1/u^2
            A1_int += (2.0 * wu / (u * u * u)) * eval_A1_a(1.0 + 1.0 / (u * u));
        }
        double A1 = 2.0 * A1_int;
        double I1 = 1.0 + (eta / PI) * A1;

        // --- 2. I2 via Nagy et al. (2026) Eqs. (42)-(43) with y = tan(th)/sqrt(b) flattening ---
        auto eval_A2P_b = [&](double b) -> double {
            double Y = (b <= 1.0) ? hg.e2p : 1.0;
            cplx Fm = hg.F_minus(4.0 * b / ((1.0 + b) * (1.0 + b)), +1);
            cplx ph = std::pow(cplx((b + 1.0) / std::abs(b - 1.0)), cplx(0.0, 2.0 * eta));
            double c1 = (ph * hg.G_conj * (2.0 / (1.0 + b))).real();
            double c2 = (ph * Fm).real();
            double sb = std::sqrt(b);
            double thmax = std::atan(sb);
            double I_t1 = 0.0, I_t2 = 0.0;
            for (int iy = 0; iy < n_y; ++iy) {
                double t = gl_y.x[iy], wt = gl_y.w[iy];
                // Term 1: y1 = tan(th1), th1 in [-pi/4, pi/4], dy/(1+y^2) = dth1
                double th1 = 0.25 * PI * t;
                double y1 = std::tan(th1);
                double fac1 = k * (1.0 - y1) / (1.0 + y1 * y1);
                double f2_1y = f_bar(fac1 * (y1 - 1.0), fac1 * (1.0 + y1)) - f_2k;
                I_t1 += (0.25 * PI * wt) * ((1.0 - y1) / (1.0 + y1)) * f2_1y;

                // Term 2: y2 = tan(th2)/sqrt(b), th2 in [-atan(sqrt(b)), atan(sqrt(b))], dy/(1+b*y^2) = dth2/sqrt(b)
                double th2 = thmax * t;
                double y2 = std::tan(th2) / sb;
                double fac2 = k * (1.0 - y2) / (1.0 + b * y2 * y2);
                double f2_by = f_bar(fac2 * (b * y2 - 1.0), fac2 * sb * (1.0 + y2)) - f_2k;
                I_t2 += (thmax * wt / sb) * ((1.0 - y2) / (1.0 + y2)) * f2_by;
            }
            return (Y / (b - 1.0)) * (c1 * I_t1 - c2 * I_t2);
        };

        double A2P_int = 0.0;
        for (int ib = 0; ib < n_b; ++ib) {
            double u = 0.5 * (gl_b.x[ib] + 1.0);
            double wu = 0.5 * gl_b.w[ib];
            double s = u * u, ds = 2.0 * u * wu;
            // (0, 0.5): b = 0.5 * s (clusters near 0)
            A2P_int += (0.5 * ds) * eval_A2P_b(0.5 * s);
            // (0.5, 1): b = 1 - 0.5 * s (clusters near 1)
            A2P_int += (0.5 * ds) * eval_A2P_b(1.0 - 0.5 * s);
            // (1, 2): b = 1 + s (clusters near 1)
            A2P_int += ds * eval_A2P_b(1.0 + s);
            // (2, inf): b = 1 + 1/u^2 => db = 2*du/u^3, flattens b^(-3/2) tail.
            double b_hi = 1.0 + 1.0 / (u * u);
            A2P_int += (2.0 * wu / (u * u * u)) * eval_A2P_b(b_hi);
        }
        double A2P = 2.0 * A2P_int;

        // A2delta: Eq. (43)
        double A2d_int = 0.0;
        for (int iy = 0; iy < n_y; ++iy) {
            double mu = gl_y.x[iy], wmu = gl_y.w[iy];
            double qp = k * (1.0 - mu);
            double qperp = k * std::sqrt(std::max(0.0, 1.0 - mu * mu));
            A2d_int += wmu * 2.0 * PI * (f_bar(qp, qperp) - f_2k) / (1.0 + mu);
        }
        double A2delta = hg.G.imag() * (hg.e2p - 1.0) / (4.0 * PI * eta) * A2d_int;
        double I2 = f_2k + (eta / PI) * (A2P + A2delta);

        // --- 3. I3 via exact 1D W3(eta, xi) against spherical average f_s(q) ---
        Eigen3 eig = eig_sym3(R2);
        auto gl12 = make_gauss_legendre(12);
        static const GLRule gl32 = make_gauss_legendre(32);
        auto f_s_eval = [&](double q) -> double {
            if (has_tau) return src.f_s(q);   // no octant symmetry with tau > 0 (cross terms)
            double acc = 0.0;
            for (int im = 0; im < 12; ++im) {
                double u = 0.5 * (gl12.x[im] + 1.0), wu = 0.5 * gl12.w[im];
                for (int ip = 0; ip < 12; ++ip) {
                    double phi = 0.25 * PI * (gl12.x[ip] + 1.0), wp = 0.25 * PI * gl12.w[ip];
                    double cp = std::cos(phi), sp = std::sin(phi);
                    double Q = (eig.evals[0]*cp*cp + eig.evals[1]*sp*sp)*(1.0 - u*u) + eig.evals[2]*u*u;
                    acc += (2.0 / PI) * wu * wp * std::exp(-std::pow(q * q * Q, 0.5 * src.alpha));
                }
            }
            return acc;
        };

        double I3 = 0.0;
        for (int ix = 0; ix < n_x; ++ix) {
            double x, wx;
            radial_node(gl_x, ix, x, wx);
            I3 += wx * (x * f_s_eval(2.0 * k * x) * eval_W3(eta, x, gl32)
                      + (1.0 / (x * x * x)) * f_s_eval(2.0 * k / x) * eval_W3(eta, 1.0 / x, gl32));
        }

        // --- 4. I4 via our exact 2D Fourier formula (boundary W4 + anisotropy W4_tilde) ---
        auto eval_df_dth = [&](double u_val, double th) -> double {
            double ct = std::cos(th), st = std::sin(th);
            double s2 = std::sin(2.0 * th), c2 = std::cos(2.0 * th);
            double q = 2.0 * k * u_val;
            double qa = std::pow(q, src.alpha);
            double acc = 0.0;
            for (int ip = 0; ip < n_phi; ++ip) {
                double Q = A00 * ct * ct + 2.0 * st * ct * B_phi[ip] + st * st * C_phi[ip];
                double dQ = (C_phi[ip] - A00) * s2 + 2.0 * B_phi[ip] * c2;
                double arg = qa * std::pow(Q, 0.5 * src.alpha);
                double darg = 0.5 * src.alpha * qa * std::pow(Q, 0.5 * src.alpha - 1.0) * dQ;
                if (has_tau) {
                    double qo = q * (ct * c_out_par[ip] + st * c_out_perp[ip]);
                    double dqo = q * (-st * c_out_par[ip] + ct * c_out_perp[ip]);
                    double tqo = std::abs(tau_scale * qo);
                    if (tqo > 1e-15) {
                        arg += std::pow(tqo, src.alpha);
                        darg += src.alpha * std::pow(tqo, src.alpha - 1.0) * tau_scale * (qo >= 0 ? dqo : -dqo);
                    }
                }
                acc += -std::exp(-arg) * darg;
            }
            return acc / n_phi;
        };

        auto eval_I4_at_u = [&](double u_val) -> cplx {
            double f_par = f_bar(2.0 * k * u_val, 0.0);
            cplx W4_val = eval_W4(eta, u_val, gl16);
            cplx aniso(0.0, 0.0);
            auto integrate_th = [&](double th_a, double th_b, bool cluster_a, bool cluster_b) {
                for (int it = 0; it < n_th; ++it) {
                    double t = 0.5 * (gl_th.x[it] + 1.0), wt = 0.5 * gl_th.w[it];
                    double s = t, ds = wt;
                    if (cluster_a) { s = t * t; ds = 2.0 * t * wt; }
                    else if (cluster_b) { s = 1.0 - (1.0 - t) * (1.0 - t); ds = 2.0 * (1.0 - t) * wt; }
                    double th = th_a + (th_b - th_a) * s;
                    double wth = (th_b - th_a) * ds;
                    double df = eval_df_dth(u_val, th);
                    if (std::abs(df) < 1e-16) continue;
                    double mu = std::cos(th);
                    aniso += (-wth * df) * eval_W4_tilde(eta, u_val, mu, gl16);
                }
            };
            if (u_val < 1.0) {
                double th_s = std::acos(u_val);
                integrate_th(0.0, th_s, false, true);
                integrate_th(th_s, 0.5 * PI, true, false);
            } else {
                integrate_th(0.0, 0.5 * PI, false, false);
            }
            return f_par * W4_val + aniso;
        };

        cplx I4_int(0.0, 0.0);
        for (int ix = 0; ix < n_x; ++ix) {
            double x, wx;
            radial_node(gl_x, ix, x, wx);
            I4_int += wx * (x * eval_I4_at_u(x) + (1.0 / (x * x * x)) * eval_I4_at_u(1.0 / x));
        }
        cplx I4 = (cplx(0.0, 1.0) / (PI * sc.gamma_1mieta)) * I4_int;

        double D0 = src.D0_pcms();
        double C = sc.assemble_C(I1, I2, I3, I4, D0, src.lambda, pp);
        return {I1, I2, I3, I4, C};
    }

    MasterIntegrals evaluate_lcms(const Vec3& Q_lcms_mev, const Source3D& src, const PPParams& pp) const {
        return evaluate_pcms(src.k_pcms_from_Q_lcms(Q_lcms_mev), src, pp);
    }
};

// ============================================================================
// 9. METHOD B: Ultra-Fast Exact 1D-Kernel Multipole Calculator
//    Precomputes W1^(l), W2^(l), W3, W4^(l) on a 1D Chebyshev grid in ln(k).
//    Evaluates an entire 3D histogram (thousands of bins) in ~1-2 ms.
// ============================================================================
class PP3DMultipole {
public:
    int Lmax;          // even, 0 <= Lmax <= MAX_LMAX = 16 (default 8)
    int n_ell;         // Lmax/2 + 1
    int n_modes;       // number of (l, m) with even l <= Lmax, even m >= 0
    int n_x;           // quadrature nodes in x in (0, 1)
    int n_k;           // Chebyshev nodes in ln(k)
    double k_min, k_max; // fm^-1
    double ln_k_min, ln_k_max;

    GLRule gl_x;
    std::vector<double> x_nodes, x_weights;
    std::vector<double> k_nodes; // Chebyshev nodes in [k_min, k_max]

    // Precomputed kernel tables: indexed by [ik][il][ix] for u=x (lo) and u=1/x (hi)
    // W1_lo[ik][il][ix] stores (2*eta/pi) * W1^(l)(eta, x) / x
    // W1_hi[ik][il][ix] stores (2*eta/pi) * W1^(l)(eta, 1/x) / x
    std::vector<std::vector<std::vector<double>>> W1_lo, W1_hi;
    // W2_lo[ik][il][ix] stores (2*eta/pi) * W2^(l)(eta, x)
    // W2_hi[ik][il][ix] stores (2*eta/pi) * W2^(l)(eta, 1/x) / x^2
    std::vector<std::vector<std::vector<double>>> W2_lo, W2_hi;
    // W3_lo[ik][ix] = x * W3(eta, x), W3_hi[ik][ix] = (1/x^3) * W3(eta, 1/x)
    std::vector<std::vector<double>> W3_lo, W3_hi;
    // W4_lo[ik][il][ix] = (i/(pi*Gamma(1-i*eta))) * x * W4^(l)(eta, x)
    // W4_hi[ik][il][ix] = (i/(pi*Gamma(1-i*eta))) * (1/x^3) * W4^(l)(eta, 1/x)
    std::vector<std::vector<std::vector<cplx>>> W4_lo, W4_hi;

    // Mode list (l, m)
    std::vector<std::pair<int, int>> modes;

    // Precomputed octant quadrature for fast f_{lm}(q) projection
    static constexpr int MAX_NK = 64;     // size of the Chebyshev buffer in evaluate_pcms()
    // Largest Lmax: the N_OCT_TH x N_OCT_PH octant quadrature below does not resolve the source
    // multipoles of higher l (with 12 x 12 nodes the error of C grows from 1e-5 at Lmax = 16 to
    // 5e-4 at 20 and O(0.1) at 32, whatever n_x is; with 24 x 24 nodes Lmax = 24 is accurate).
    static constexpr int MAX_LMAX = 16;
    static constexpr int N_OCT_TH = 12;
    static constexpr int N_OCT_PH = 12;
    std::vector<Vec3> oct_dirs;
    std::vector<double> oct_w;
    std::vector<std::vector<double>> oct_Ylm; // [mode][oct_idx]

    PP3DMultipole(double k_min_mev = 2.0, double k_max_mev = 160.0,
                  int n_k_ = 40, int Lmax_ = 8, int n_x_ = 32)
        : Lmax(Lmax_), n_ell(Lmax_ / 2 + 1), n_x(n_x_), n_k(n_k_),
          k_min(k_min_mev / HBARC), k_max(k_max_mev / HBARC),
          ln_k_min(std::log(k_min_mev / HBARC)), ln_k_max(std::log(k_max_mev / HBARC)),
          gl_x(make_gauss_legendre(n_x_))
    {
        if (Lmax < 0 || Lmax % 2 != 0 || Lmax > MAX_LMAX)
            throw std::invalid_argument("PP3DMultipole: Lmax must be even and in [0, 16]");
        if (n_k < 2 || n_k > MAX_NK)
            throw std::invalid_argument("PP3DMultipole: n_k must be in [2, 64]");
        if (n_x < 2 || !(k_min > 0.0) || !(k_max > k_min))
            throw std::invalid_argument("PP3DMultipole: need n_x >= 2 and 0 < k_min < k_max");
        for (int l = 0; l <= Lmax; l += 2)
            for (int m = 0; m <= l; m += 2)
                modes.push_back({l, m});
        n_modes = (int)modes.size();

        x_nodes.resize(n_x);
        x_weights.resize(n_x);
        for (int i = 0; i < n_x; ++i) {
            radial_node(gl_x, i, x_nodes[i], x_weights[i]);
        }

        // Chebyshev nodes of the first kind in ln(k)
        k_nodes.resize(n_k);
        for (int ik = 0; ik < n_k; ++ik) {
            double c = std::cos(PI * (ik + 0.5) / n_k);
            double lnk = 0.5 * (ln_k_min + ln_k_max) + 0.5 * (ln_k_max - ln_k_min) * c;
            k_nodes[ik] = std::exp(lnk);
        }

        // Octant quadrature setup for spherical harmonic projection
        auto gl_o = make_gauss_legendre(N_OCT_TH);
        oct_dirs.reserve(N_OCT_TH * N_OCT_PH);
        oct_w.reserve(N_OCT_TH * N_OCT_PH);
        for (int it = 0; it < N_OCT_TH; ++it) {
            double u = 0.5 * (gl_o.x[it] + 1.0), wu = 0.5 * gl_o.w[it];
            double su = std::sqrt(1.0 - u * u);
            for (int ip = 0; ip < N_OCT_PH; ++ip) {
                double phi = 0.25 * PI * (gl_o.x[ip] + 1.0), wp = 0.25 * PI * gl_o.w[ip];
                oct_dirs.push_back({su * std::cos(phi), su * std::sin(phi), u});
                oct_w.push_back(8.0 * wu * wp);
            }
        }
        oct_Ylm.assign(n_modes, std::vector<double>(oct_dirs.size()));
        for (int im = 0; im < n_modes; ++im) {
            auto [l, m] = modes[im];
            for (size_t io = 0; io < oct_dirs.size(); ++io) {
                oct_Ylm[im][io] = real_Ylm(l, m, oct_dirs[io]) * oct_w[io];
            }
        }

        precompute_kernels();
    }

    // Source-specific precomputed radial multipole Chebyshev coefficients
    struct SourceFitCache {
        Eigen3 eig;
        Mat3 V_T;          // transpose of eigenvector matrix (rotates PCMS k_hat to principal frame)
        double D0;
        Source3D src;
        PPParams pp;
        // Chebyshev coefficients [mode][ik]
        std::vector<std::vector<double>> c_I1, c_dI2;
        std::vector<double> c_I3;
        std::vector<std::vector<cplx>> c_I4;
        // Precomputed at exact k_nodes if queried directly
    };

    SourceFitCache prepare_source(const Source3D& src, const PPParams& pp) const {
        // The projection below uses one octant of the principal-axis frame. With an emission
        // duration the source is even in each principal axis only if R^2 is diagonal.
        if (src.tau_lcms > 0.0 && src.beta_T > 0.0 &&
            (src.R2_lcms[0][1] != 0.0 || src.R2_lcms[0][2] != 0.0 || src.R2_lcms[1][2] != 0.0))
            throw std::invalid_argument("PP3DMultipole: tau_lcms > 0 requires a diagonal R^2 "
                                        "(no cross terms); use PP3DExact for this case");
        SourceFitCache cache;
        cache.src = src;
        cache.pp = pp;
        Mat3 R2 = src.R2_pcms();
        cache.eig = eig_sym3(R2);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                cache.V_T[i][j] = cache.eig.evecs[j][i];
        cache.D0 = src.D0_pcms();

        // Precompute octant Q_oct = (R1^2 x^2 + R2^2 y^2 + R3^2 z^2)^(alpha/2)
        const size_t noct = oct_dirs.size();
        std::vector<double> Q_oct(noct);
        bool has_tau = (src.tau_lcms > 0.0 && src.beta_T > 0.0);
        double tau_scale = src.gamma_T() * src.beta_T * src.tau_lcms;
        for (size_t io = 0; io < noct; ++io) {
            const Vec3& d = oct_dirs[io];
            double q2 = cache.eig.evals[0]*d[0]*d[0] + cache.eig.evals[1]*d[1]*d[1] + cache.eig.evals[2]*d[2]*d[2];
            double val = std::pow(q2, 0.5 * src.alpha);
            if (has_tau) {
                // rotate d back to PCMS out component: (V * d)_0
                double d_out = cache.eig.evecs[0][0]*d[0] + cache.eig.evecs[0][1]*d[1] + cache.eig.evecs[0][2]*d[2];
                val += std::pow(std::abs(tau_scale * d_out), src.alpha);
            }
            Q_oct[io] = val;
        }

        std::vector<std::vector<double>> I1_vals(n_modes, std::vector<double>(n_k, 0.0));
        std::vector<std::vector<double>> dI2_vals(n_modes, std::vector<double>(n_k, 0.0));
        std::vector<double> I3_vals(n_k, 0.0);
        std::vector<std::vector<cplx>> I4_vals(n_modes, std::vector<cplx>(n_k, {0.0, 0.0}));

        const double sqrt4pi = std::sqrt(4.0 * PI);

        PP3D_OMP(omp parallel)
        {
            // Helper (one per thread): project f(q * n) onto all n_modes Y_{lm} at given scalar q
            std::vector<double> f_oct(noct);
            auto project_f = [&](double q, std::vector<double>& flm) {
                double qa = std::pow(q, src.alpha);
                for (size_t io = 0; io < noct; ++io) f_oct[io] = std::exp(-qa * Q_oct[io]);
                for (int im = 0; im < n_modes; ++im) {
                    double s = 0.0;
                    const double* yw = oct_Ylm[im].data();
                    for (size_t io = 0; io < noct; ++io) s += f_oct[io] * yw[io];
                    flm[im] = s;
                }
            };
            std::vector<double> flm_lo(n_modes), flm_hi(n_modes), flm_2k(n_modes);

            PP3D_OMP(omp for schedule(dynamic))
            for (int ik = 0; ik < n_k; ++ik) {
                double k = k_nodes[ik];
                project_f(2.0 * k, flm_2k);
                double i3_acc = 0.0;
                for (int ix = 0; ix < n_x; ++ix) {
                    double x = x_nodes[ix], wx = x_weights[ix];
                    project_f(2.0 * k * x, flm_lo);
                    project_f(2.0 * k / x, flm_hi);

                    // I3 uses f_s = flm[0] / sqrt(4*pi)
                    double fs_lo = flm_lo[0] / sqrt4pi;
                    double fs_hi = flm_hi[0] / sqrt4pi;
                    i3_acc += wx * (fs_lo * W3_lo[ik][ix] + fs_hi * W3_hi[ik][ix]);

                    for (int im = 0; im < n_modes; ++im) {
                        int il = modes[im].first / 2;
                        double f_lo = flm_lo[im];
                        double f_hi = flm_hi[im];
                        double f_lo_sub = (im == 0) ? (f_lo - sqrt4pi) : f_lo;
                        double f_hi_sub = (im == 0) ? (f_hi - sqrt4pi) : f_hi;
                        I1_vals[im][ik] += wx * (f_lo_sub * W1_lo[ik][il][ix] + f_hi_sub * W1_hi[ik][il][ix]);

                        double g2k = flm_2k[im];
                        dI2_vals[im][ik] += wx * ((f_lo * W2_lo[ik][il][ix] - g2k * W2_lo[ik][0][ix])
                                                + (f_hi * W2_hi[ik][il][ix] - g2k * W2_hi[ik][0][ix]));

                        I4_vals[im][ik] += wx * (f_lo * W4_lo[ik][il][ix] + f_hi * W4_hi[ik][il][ix]);
                    }
                }
                I3_vals[ik] = i3_acc;
            }
        }

        // Convert node values to Chebyshev coefficients
        auto to_cheb = [&](const std::vector<double>& vals) {
            std::vector<double> coeff(n_k, 0.0);
            for (int j = 0; j < n_k; ++j) {
                double s = 0.0;
                for (int ik = 0; ik < n_k; ++ik)
                    s += vals[ik] * std::cos(PI * j * (ik + 0.5) / n_k);
                coeff[j] = (2.0 / n_k) * s;
            }
            coeff[0] *= 0.5;
            return coeff;
        };
        auto to_cheb_c = [&](const std::vector<cplx>& vals) {
            std::vector<cplx> coeff(n_k, {0.0, 0.0});
            for (int j = 0; j < n_k; ++j) {
                cplx s(0.0, 0.0);
                for (int ik = 0; ik < n_k; ++ik)
                    s += vals[ik] * std::cos(PI * j * (ik + 0.5) / n_k);
                coeff[j] = (2.0 / n_k) * s;
            }
            coeff[0] *= 0.5;
            return coeff;
        };

        cache.c_I1.resize(n_modes);
        cache.c_dI2.resize(n_modes);
        cache.c_I4.resize(n_modes);
        cache.c_I3 = to_cheb(I3_vals);
        for (int im = 0; im < n_modes; ++im) {
            cache.c_I1[im] = to_cheb(I1_vals[im]);
            cache.c_dI2[im] = to_cheb(dI2_vals[im]);
            cache.c_I4[im] = to_cheb_c(I4_vals[im]);
        }
        return cache;
    }

    // Ultra-fast evaluation at a 3D PCMS momentum k_vec [fm^-1] using prepared SourceFitCache
    MasterIntegrals evaluate_pcms(const Vec3& k_vec, const SourceFitCache& cache) const {
        double k = std::sqrt(k_vec[0]*k_vec[0] + k_vec[1]*k_vec[1] + k_vec[2]*k_vec[2]);
        double z = (2.0 * std::log(k) - (ln_k_min + ln_k_max)) / (ln_k_max - ln_k_min);
        z = std::clamp(z, -1.0, 1.0);

        // Evaluate Chebyshev basis T_j(z) once (Clenshaw / recurrence)
        double T[MAX_NK];
        T[0] = 1.0;
        if (n_k > 1) T[1] = z;
        for (int j = 2; j < n_k; ++j) T[j] = 2.0 * z * T[j - 1] - T[j - 2];

        // Rotate k_hat into principal-axis frame of R^2_PCMS
        Vec3 khat = {k_vec[0]/k, k_vec[1]/k, k_vec[2]/k};
        Vec3 kp = {
            cache.V_T[0][0]*khat[0] + cache.V_T[0][1]*khat[1] + cache.V_T[0][2]*khat[2],
            cache.V_T[1][0]*khat[0] + cache.V_T[1][1]*khat[1] + cache.V_T[1][2]*khat[2],
            cache.V_T[2][0]*khat[0] + cache.V_T[2][1]*khat[1] + cache.V_T[2][2]*khat[2]
        };

        double I1 = 1.0;
        double dI2 = 0.0;
        double I3 = 0.0;
        cplx I4(0.0, 0.0);

        for (int j = 0; j < n_k; ++j) I3 += cache.c_I3[j] * T[j];

        for (int im = 0; im < n_modes; ++im) {
            auto [l, m] = modes[im];
            double Y = real_Ylm(l, m, kp);
            double v1 = 0.0, v2 = 0.0;
            cplx v4(0.0, 0.0);
            const double* c1 = cache.c_I1[im].data();
            const double* c2 = cache.c_dI2[im].data();
            const cplx* c4 = cache.c_I4[im].data();
            for (int j = 0; j < n_k; ++j) {
                double tj = T[j];
                v1 += c1[j] * tj;
                v2 += c2[j] * tj;
                v4 += c4[j] * tj;
            }
            I1 += Y * v1;
            dI2 += Y * v2;
            I4 += Y * v4;
        }

        // Exact un-truncated free exchange term f(2k)
        Vec3 two_k = {2.0*k_vec[0], 2.0*k_vec[1], 2.0*k_vec[2]};
        double f_2k = cache.src.f_pcms(two_k);
        double I2 = f_2k + dI2;

        PPScattering sc(k, cache.pp);
        double C = sc.assemble_C(I1, I2, I3, I4, cache.D0, cache.src.lambda, cache.pp);
        return {I1, I2, I3, I4, C};
    }

    MasterIntegrals evaluate_lcms(const Vec3& Q_lcms_mev, const SourceFitCache& cache) const {
        return evaluate_pcms(cache.src.k_pcms_from_Q_lcms(Q_lcms_mev), cache);
    }

private:
    static constexpr int N_W1_LO = 48;   // quadrature points per interval for W1^(l), u < 1
    static constexpr int N_W4_PANEL = 12; // Gauss points per panel (in ln s) for W4^(l)

    void precompute_kernels() {
        W1_lo.assign(n_k, std::vector<std::vector<double>>(n_ell, std::vector<double>(n_x, 0.0)));
        W1_hi.assign(n_k, std::vector<std::vector<double>>(n_ell, std::vector<double>(n_x, 0.0)));
        W2_lo.assign(n_k, std::vector<std::vector<double>>(n_ell, std::vector<double>(n_x, 0.0)));
        W2_hi.assign(n_k, std::vector<std::vector<double>>(n_ell, std::vector<double>(n_x, 0.0)));
        W3_lo.assign(n_k, std::vector<double>(n_x, 0.0));
        W3_hi.assign(n_k, std::vector<double>(n_x, 0.0));
        W4_lo.assign(n_k, std::vector<std::vector<cplx>>(n_ell, std::vector<cplx>(n_x, {0.0, 0.0})));
        W4_hi.assign(n_k, std::vector<std::vector<cplx>>(n_ell, std::vector<cplx>(n_x, {0.0, 0.0})));

        auto gl24 = make_gauss_legendre(24);
        auto gl_w1 = make_gauss_legendre(N_W1_LO);
        auto gl32 = make_gauss_legendre(32);
        auto gl_w4 = make_gauss_legendre(N_W4_PANEL);

        PP3D_OMP(omp parallel for schedule(dynamic))
        for (int ik = 0; ik < n_k; ++ik) {
            double k = k_nodes[ik];
            double eta = 1.0 / (k * A_BOHR_PP);
            HypergeomCache hg(eta);
            cplx gamma_1mieta = cgamma(cplx(1.0, -eta));
            cplx pref4 = cplx(0.0, 1.0) / (PI * gamma_1mieta);
            double pref12 = 2.0 * eta / PI;
            double epi = std::exp(PI * eta);

            for (int ix = 0; ix < n_x; ++ix) {
                double x = x_nodes[ix];
                double u_lo = x;
                double u_hi = 1.0 / x;

                // --- W3 ---
                W3_lo[ik][ix] = x * eval_W3(eta, u_lo, gl32);
                W3_hi[ik][ix] = (1.0 / (x * x * x)) * eval_W3(eta, u_hi, gl32);

                // --- W1^(l): l=0 exact closed form via F_plus, l>=2 via 1D integral ---
                {
                    cplx fp_lo = std::pow(cplx(1.0 + 1.0 / x), cplx(0.0, 2.0 * eta)) * hg.F_plus_minus0(1.0 / (x * x));
                    cplx fp_hi = std::pow(cplx(1.0 + x), cplx(0.0, 2.0 * eta)) * hg.F_plus_minus0(x * x);
                    W1_lo[ik][0][ix] = -(2.0 / PI) * fp_lo.imag() / x;
                    W1_hi[ik][0][ix] = -(2.0 / PI) * fp_hi.imag() / x;

                    if (n_ell > 1) {
                        // u_hi = 1/x > 1: write P_l(mu) = 1 + (P_l(mu) - 1) so the mu -> -1 peak
                        // is handled exactly by closed-form W1_hi[0] and the remainder is smooth.
                        // Use u_hi + mu = (u_hi - 1) * ((u_hi + 1)/(u_hi - 1))^s to also cluster near mu = -1.
                        std::vector<double> acc_hi(n_ell, 0.0);
                        double L1 = std::log((u_hi + 1.0) / (u_hi - 1.0));
                        for (int im = 0; im < 24; ++im) {
                            double s = 0.5 * (gl24.x[im] + 1.0), ws = 0.5 * gl24.w[im];
                            double um = (u_hi - 1.0) * std::exp(s * L1); // u_hi + mu in [u_hi-1, u_hi+1]
                            double mu = um - u_hi;
                            // dmu / (u_hi + mu) = L1 * ds.
                            cplx Fm = hg.F_minus((mu * mu) / (u_hi * u_hi), +1);
                            cplx ph = std::pow(cplx(u_hi / um), cplx(0.0, 2.0 * eta));
                            double base = -(ws * L1) * (ph * Fm).real();
                            for (int il = 1; il < n_ell; ++il)
                                acc_hi[il] += base * (legendre_P(2 * il, mu) - 1.0);
                        }
                        for (int il = 1; il < n_ell; ++il)
                            W1_hi[ik][il][ix] = W1_hi[ik][0][ix] + pref12 * acc_hi[il] / x;

                        // u_lo = x < 1: W1^(l) = P_l(u) W1^(0) + (2 eta/pi) int_{|a|>u} da Y/(a+1) [-Re(ph F_-)/a]
                        //   * (P_l(u/a) - P_l(u)) / x. The closed-form W1^(0) carries the a -> -1 peak, and
                        // the remainder vanishes at a = -1 and a = 1, where the integrand is singular.
                        std::vector<double> acc_lo(n_ell, 0.0);
                        std::vector<double> Pl_u(n_ell);
                        for (int il = 1; il < n_ell; ++il) Pl_u[il] = legendre_P(2 * il, u_lo);

                        auto eval_a_outer = [&](double a, double da) {
                            if (std::abs(a + 1.0) < 1e-13) return;
                            double Y = (a >= -1.0 && a <= 0.0) ? hg.e2p : 1.0;
                            cplx ph = std::pow(cplx(std::abs(a) / std::abs(a + 1.0)), cplx(0.0, 2.0 * eta));
                            cplx Fm = hg.F_minus(1.0 / (a * a), a > 0.0 ? +1 : -1);
                            double c2_re = (ph * Fm).real() / a;
                            double fac = -da * Y / (a + 1.0) * c2_re;
                            double ua = u_lo / a;
                            for (int il = 1; il < n_ell; ++il)
                                acc_lo[il] += fac * (legendre_P(2 * il, ua) - Pl_u[il]);
                        };

                        const double L_u = -std::log(u_lo);
                        for (int i = 0; i < N_W1_LO; ++i) {
                            double t = 0.5 * (gl_w1.x[i] + 1.0), wt = 0.5 * gl_w1.w[i];
                            double s = t * t, ds = 2.0 * t * wt;
                            // (-inf, -1): a = -1 - s/(1-s)
                            eval_a_outer(-1.0 - s / (1.0 - s), ds / ((1.0 - s) * (1.0 - s)));
                            // (-1, -u) and (u, 1): |a| = u^tau, uniform in ln|a| (P_l(u/a) varies on the
                            // scale |a| ~ u), tau = (1-t)^2 clusters near |a| = 1
                            {
                                double tau = (1.0 - t) * (1.0 - t), dtau = 2.0 * (1.0 - t) * wt;
                                double aa = std::exp(-L_u * tau), daa = L_u * aa * dtau;
                                eval_a_outer(-aa, daa);
                                eval_a_outer(+aa, daa);
                            }
                            // (1, inf): cluster near 1
                            eval_a_outer(1.0 + s / (1.0 - s), ds / ((1.0 - s) * (1.0 - s)));
                        }
                        for (int il = 1; il < n_ell; ++il)
                            W1_lo[ik][il][ix] = Pl_u[il] * W1_lo[ik][0][ix] + pref12 * acc_lo[il] / x;
                    }
                }

                // --- W2^(l): l=0 exact elementary formula, l>=2 via 1D integral ---
                {
                    double sin_ln = std::sin(eta * std::log((1.0 + x) / (1.0 - x)));
                    W2_lo[ik][0][ix] = +(2.0 / PI) * epi * (x / (1.0 - x * x)) * sin_ln;
                    W2_hi[ik][0][ix] = -(2.0 / PI) * (1.0 / (x * (1.0 - x * x))) * sin_ln;

                    if (n_ell > 1) {
                        // u_hi = 1/x > 1: write P_l(mu) = 1 + (P_l(mu) - 1) and map r_+ logarithmically.
                        // r_+ = sqrt(u_hi^2 + 2*u_hi*mu + 1) in [u_hi - 1, u_hi + 1]
                        // u_hi * dmu / ((u_hi + mu) * r_+^2) = 2 * u_hi * dr_+ / (r_+ * (r_+^2 + u_hi^2 - 1))
                        std::vector<double> acc_hi(n_ell, 0.0);
                        double L2 = std::log((u_hi + 1.0) / (u_hi - 1.0));
                        double u2m1 = u_hi * u_hi - 1.0;
                        for (int im = 0; im < 24; ++im) {
                            double s = 0.5 * (gl24.x[im] + 1.0), ws = 0.5 * gl24.w[im];
                            double rp = (u_hi - 1.0) * std::exp(s * L2);
                            double rp2 = rp * rp;
                            double mu = std::clamp((rp2 - u_hi * u_hi - 1.0) / (2.0 * u_hi), -1.0, 1.0);
                            double um = (rp2 + u2m1) / (2.0 * u_hi);
                            double z = std::max(0.0, (1.0 - mu * mu) / rp2);
                            cplx Fm = hg.F_minus(z, +1);
                            cplx ph = std::pow(cplx(rp / um), cplx(0.0, 2.0 * eta));
                            double base = -(ws * L2) * (2.0 * u_hi / (rp2 + u2m1)) * (ph * Fm).real();
                            for (int il = 1; il < n_ell; ++il)
                                acc_hi[il] += base * (legendre_P(2 * il, mu) - 1.0);
                        }
                        for (int il = 1; il < n_ell; ++il)
                            W2_hi[ik][il][ix] = W2_hi[ik][0][ix] + pref12 * acc_hi[il] / (x * x);

                        // u_lo = x < 1: write W2^(l) = W2^(0) + Delta W2^(l) so 1/(1-u^2) cancels completely.
                        std::vector<double> acc_lo(n_ell, 0.0);
                        std::vector<double> Pl_u_m1(n_ell);
                        for (int il = 1; il < n_ell; ++il) Pl_u_m1[il] = legendre_P(2 * il, u_lo) - 1.0;

                        double u2 = u_lo * u_lo;
                        double u_over_1mu2 = u_lo / (1.0 - u2);
                        for (int it = 0; it < 24; ++it) {
                            double q = 0.5 * (gl24.x[it] + 1.0), wq = 0.5 * gl24.w[it];
                            double t_abs = q * q;
                            double dt = 2.0 * q * wq;
                            double sq = std::sqrt(1.0 - u2 + u2 * t_abs * t_abs);
                            cplx Fm = hg.F_minus(1.0 - t_abs * t_abs, +1);
                            cplx ph = std::pow(cplx(t_abs), cplx(0.0, -2.0 * eta));
                            double c1_re = (ph * hg.G_conj).real() * u_over_1mu2;
                            double c2_re = (ph * Fm).real();
                            for (int sgn : {+1, -1}) {
                                double t = sgn * t_abs;
                                double Y = (t < 0.0) ? hg.e2p : 1.0;
                                double rp = u_lo * t + sq;
                                double mu = -u_lo * (1.0 - t * t) + t * sq;
                                double fac = (dt * Y / t);
                                double w_c2 = (u_lo / (rp * sq)) * c2_re;
                                for (int il = 1; il < n_ell; ++il)
                                    acc_lo[il] += fac * (c1_re * Pl_u_m1[il] - w_c2 * (legendre_P(2 * il, mu) - 1.0));
                            }
                        }
                        double a2d_base = (hg.G.imag() * (hg.e2p - 1.0) / (2.0 * eta)) * u_over_1mu2;
                        for (int il = 1; il < n_ell; ++il)
                            W2_lo[ik][il][ix] = W2_lo[ik][0][ix] + pref12 * (acc_lo[il] + a2d_base * Pl_u_m1[il]);
                    }
                }

                // --- W4^(l), all l at once: one s-integral, the mu-integral done analytically ---
                {
                    cplx w4_lo[detail::W4_LMAX_CAP / 2 + 1], w4_hi[detail::W4_LMAX_CAP / 2 + 1];
                    eval_W4_multipole(eta, u_lo, Lmax, gl_w4, w4_lo);
                    eval_W4_multipole(eta, u_hi, Lmax, gl_w4, w4_hi);
                    for (int il = 0; il < n_ell; ++il) {
                        W4_lo[ik][il][ix] = pref4 * x * w4_lo[il];
                        W4_hi[ik][il][ix] = pref4 * (1.0 / (x * x * x)) * w4_hi[il];
                    }
                }
            }
        }
    }
};

// ============================================================================
// 10. Binned evaluator for 3D fits
//     Evaluates C at a fixed list of LCMS bin centres for one source per call (one call
//     per chi^2 or likelihood evaluation). What does not change during a fit is computed
//     once, in the constructor: k* of each bin, its Chebyshev argument, the Coulomb factors
//     A_c, N, h(eta), and Y_lm(k_hat) for sources whose R^2_PCMS is diagonal. A call then
//     costs one prepare_source(), the radial Chebyshev sums once per distinct k* (on a
//     regular grid many bins share k*), and one short loop over the bins (OpenMP-parallel).
//     Bins are folded with C(-Q) = C(Q) and, when the LCMS source has no cross terms, with
//     C(Q_out, Q_side, Q_long) = C(|Q_out|, |Q_side|, |Q_long|).
//     f0 and d0 enter per call (PPParams argument), so they can be fit parameters too.
//     The results agree with PP3DMultipole::evaluate_lcms() bin by bin to rounding (~1e-13:
//     evaluate_lcms() itself changes that much when k* changes by one unit in the last place).
//     The PP3DMultipole passed to the constructor must outlive the evaluator.
// ============================================================================
class PP3DBinnedEvaluator {
public:
    PP3DBinnedEvaluator(const PP3DMultipole& mp, const std::vector<Vec3>& Q_lcms_mev, double beta_T)
        : mp_(mp), beta_T_(beta_T), n_bins_(Q_lcms_mev.size())
    {
        if (!(beta_T >= 0.0 && beta_T < 1.0))
            throw std::invalid_argument("PP3DBinnedEvaluator: beta_T must be in [0, 1)");
        if (mp.n_k > MAX_NK)
            throw std::invalid_argument("PP3DBinnedEvaluator: n_k of the PP3DMultipole is too large");
        n_modes_ = mp.n_modes;
        n_cols_ = 4 * n_modes_ + 1;               // I1, dI2, Re I4, Im I4 per mode, and I3
        n_cols_pad_ = (n_cols_ + 3) / 4 * 4;
        if (n_cols_pad_ > MAX_COLS)
            throw std::invalid_argument("PP3DBinnedEvaluator: Lmax of the PP3DMultipole is too large");

        // Normalisation of the real Y_lm, computed exactly as in real_Ylm()
        ylm_norm_.resize(n_modes_);
        for (int im = 0; im < n_modes_; ++im) {
            auto [l, m] = mp.modes[im];
            double ratio = 1.0;
            for (int k = l - m + 1; k <= l + m; ++k) ratio /= double(k);
            ylm_norm_[im] = (m == 0) ? std::sqrt((2 * l + 1) / (4.0 * PI))
                                     : std::sqrt((2 * l + 1) / (2.0 * PI) * ratio);
        }

        build_set(Q_lcms_mev, false, pm_, map_pm_);
        build_set(Q_lcms_mev, true, oct_, map_oct_);
    }

    // C at every bin, in the order of the bins given to the constructor
    void evaluate(const Source3D& src, const PPParams& pp, std::vector<double>& C) const {
        if (src.beta_T != beta_T_)
            throw std::invalid_argument("PP3DBinnedEvaluator: the source's beta_T differs from the one given to the constructor");
        const Mat3& R = src.R2_lcms;
        const bool octant = R[0][1] == 0.0 && R[0][2] == 0.0 && R[1][2] == 0.0 &&
                            R[1][0] == 0.0 && R[2][0] == 0.0 && R[2][1] == 0.0;
        const BinSet& S = octant ? oct_ : pm_;
        const std::vector<size_t>& map = octant ? map_oct_ : map_pm_;

        const auto cache = mp_.prepare_source(src, pp);

        // Chebyshev coefficients as one row of n_cols_pad_ columns per order j
        const int n_k = mp_.n_k, nm = n_modes_, ncp = n_cols_pad_;
        std::vector<double> coef(size_t(n_k) * ncp, 0.0);
        for (int j = 0; j < n_k; ++j) {
            double* row = coef.data() + size_t(j) * ncp;
            for (int im = 0; im < nm; ++im) {
                row[im] = cache.c_I1[im][j];
                row[nm + im] = cache.c_dI2[im][j];
                row[2 * nm + im] = cache.c_I4[im][j].real();
                row[3 * nm + im] = cache.c_I4[im][j].imag();
            }
            row[4 * nm] = cache.c_I3[j];
        }

        bool V_identity = true;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (cache.V_T[i][j] != (i == j ? 1.0 : 0.0)) V_identity = false;

        Params P;
        P.V_identity = V_identity;
        P.V_T = cache.V_T;
        P.M = src.R2_pcms();
        P.half_alpha = 0.5 * src.alpha;
        P.alpha = src.alpha;
        P.has_tau = (src.tau_lcms > 0.0 && src.beta_T > 0.0);
        P.tau_scale = src.gamma_T() * src.beta_T * src.tau_lcms;
        P.lambda = src.lambda;
        P.inv_f0 = 1.0 / pp.f0;
        P.d0 = pp.d0;
        P.c_fr = pp.include_finite_range ? (-PI * cache.D0 * pp.d0) : 0.0;

        // Radial Chebyshev sums at each distinct |k|
        std::vector<double> rad(S.zu.size() * size_t(ncp));
        const long nz = long(S.zu.size());
        PP3D_OMP(omp parallel for schedule(static))
        for (long i = 0; i < nz; ++i) radial_sums(S.zu[size_t(i)], coef.data(), rad.data() + size_t(i) * ncp);
        P.rad = rad.data();

        std::vector<double> Cu(S.n);
        const long n = long(S.n);
        PP3D_OMP(omp parallel for schedule(static))
        for (long i = 0; i < n; ++i) Cu[size_t(i)] = eval_one(S, size_t(i), P);

        C.resize(n_bins_);
        for (size_t b = 0; b < n_bins_; ++b) C[b] = Cu[map[b]];
    }

    std::vector<double> evaluate(const Source3D& src, const PPParams& pp) const {
        std::vector<double> C;
        evaluate(src, pp, C);
        return C;
    }

    // chi^2 = sum over bins with err > 0 of ((data - norm * C) / err)^2
    double chi2(const Source3D& src, const PPParams& pp, const std::vector<double>& data,
                const std::vector<double>& err, double norm = 1.0) const {
        if (data.size() != n_bins_ || err.size() != n_bins_)
            throw std::invalid_argument("PP3DBinnedEvaluator::chi2: data and err must have one entry per bin");
        std::vector<double> C;
        evaluate(src, pp, C);
        double s = 0.0;
        for (size_t b = 0; b < n_bins_; ++b) {
            if (!(err[b] > 0.0)) continue;
            double r = (data[b] - norm * C[b]) / err[b];
            s += r * r;
        }
        return s;
    }

    size_t n_bins() const { return n_bins_; }
    // Number of distinct points evaluated per call: with cross terms (folded by C(-Q) = C(Q))
    // and without them (folded to |Q_out|, |Q_side|, |Q_long|)
    size_t n_points_with_cross_terms() const { return pm_.n; }
    size_t n_points_without_cross_terms() const { return oct_.n; }
    // Bins with 0 < k* < k_min of the PP3DMultipole: they get the multipole terms at k_min
    // (their C is close to 1 - lambda there, as A_c is small)
    size_t n_below_kmin() const { return n_below_kmin_; }
    double kstar_max_mev() const { return kstar_max_ * HBARC; }
    // Number of distinct k* among those points (the radial sums are done once per k*)
    size_t n_distinct_kstar_with_cross_terms() const { return pm_.zu.size(); }
    size_t n_distinct_kstar_without_cross_terms() const { return oct_.zu.size(); }

private:
    static constexpr int MAX_NK = 64;
    static constexpr int MAX_COLS = 128;

    struct BinSet {
        size_t n = 0;
        std::vector<double> kx, ky, kz, k;      // PCMS k [fm^-1] and |k|
        std::vector<size_t> iz;                 // index of the bin's |k| among the distinct ones
        std::vector<double> zu;                 // Chebyshev argument of each distinct |k|
        std::vector<double> Ydiag;              // [n * n_modes]: Y_lm(k_hat) for a diagonal R^2_PCMS
        std::vector<double> Ac, g, hterm;       // A_c, exp(pi eta/2) A_c, (2/a_B) h(eta)
        std::vector<cplx> Nc;                   // conj(N)
    };

    struct Params {
        const double* rad = nullptr;            // radial sums [distinct |k|][column]
        bool V_identity = true;
        Mat3 V_T{};
        Mat3 M{};
        double half_alpha = 1.0, alpha = 2.0;
        bool has_tau = false;
        double tau_scale = 0.0;
        double lambda = 1.0, inv_f0 = 0.0, d0 = 0.0, c_fr = 0.0;
    };

    const PP3DMultipole& mp_;
    double beta_T_;
    size_t n_bins_;
    int n_modes_ = 0, n_cols_ = 0, n_cols_pad_ = 0;
    std::vector<double> ylm_norm_;
    BinSet pm_, oct_;
    std::vector<size_t> map_pm_, map_oct_;
    size_t n_below_kmin_ = 0;
    double kstar_max_ = 0.0;

    static long long quantize(double q) { return std::llround(q * 1e9); }  // 1e-9 MeV/c

    void build_set(const std::vector<Vec3>& Q, bool octant, BinSet& S, std::vector<size_t>& map) {
        Source3D kin;
        kin.beta_T = beta_T_;
        std::vector<std::pair<std::array<long long, 3>, size_t>> keys(Q.size());
        std::vector<Vec3> rep(Q.size());
        for (size_t b = 0; b < Q.size(); ++b) {
            Vec3 q = Q[b];
            if (octant) {
                for (double& c : q) c = std::abs(c);
            } else {
                for (int c = 0; c < 3; ++c) {
                    long long kc = quantize(q[c]);
                    if (kc == 0) continue;
                    if (kc < 0) { q[0] = -q[0]; q[1] = -q[1]; q[2] = -q[2]; }
                    break;
                }
            }
            rep[b] = q;
            keys[b] = {{{quantize(q[0]), quantize(q[1]), quantize(q[2])}}, b};
        }
        std::sort(keys.begin(), keys.end());
        map.assign(Q.size(), 0);
        std::vector<size_t> first;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i == 0 || keys[i].first != keys[i - 1].first) first.push_back(keys[i].second);
            map[keys[i].second] = first.size() - 1;
        }

        S.n = first.size();
        S.kx.resize(S.n); S.ky.resize(S.n); S.kz.resize(S.n); S.k.resize(S.n);
        std::vector<double> z_of(S.n, -1.0);
        S.Ydiag.assign(S.n * size_t(n_modes_), 0.0);
        S.Ac.resize(S.n); S.g.resize(S.n); S.hterm.resize(S.n); S.Nc.resize(S.n);
        const double ln_lo = mp_.ln_k_min, ln_hi = mp_.ln_k_max;
        size_t below = 0;
        double kmax_seen = 0.0;
        for (size_t u = 0; u < S.n; ++u) {
            const Vec3 kv = kin.k_pcms_from_Q_lcms(rep[first[u]]);
            const double k = std::sqrt(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2]);
            S.kx[u] = kv[0]; S.ky[u] = kv[1]; S.kz[u] = kv[2]; S.k[u] = k;
            kmax_seen = std::max(kmax_seen, k);
            if (k == 0.0) {   // Q = 0: C = 1 - lambda (A_c -> 0)
                S.Ac[u] = 0.0; S.g[u] = 0.0; S.hterm[u] = 0.0; S.Nc[u] = 0.0;
                continue;
            }
            if (k < mp_.k_min) ++below;
            double z = (2.0 * std::log(k) - (ln_lo + ln_hi)) / (ln_hi - ln_lo);
            z_of[u] = std::clamp(z, -1.0, 1.0);
            const Vec3 khat = {kv[0] / k, kv[1] / k, kv[2] / k};
            for (int im = 0; im < n_modes_; ++im)
                S.Ydiag[u * n_modes_ + im] = real_Ylm(mp_.modes[im].first, mp_.modes[im].second, khat);
            // Coulomb factors, written so that they do not overflow at small k
            const double eta = 1.0 / (k * A_BOHR_PP);
            const double tpe = 2.0 * PI * eta;
            const double den = -std::expm1(-tpe);
            S.Ac[u] = tpe * std::exp(-tpe) / den;
            S.g[u] = tpe * std::exp(-0.75 * tpe) / den;          // exp(pi eta / 2) A_c
            const cplx gamma_1mieta = cgamma(cplx(1.0, -eta));
            S.Nc[u] = std::conj(std::exp(-0.5 * PI * eta) * std::conj(gamma_1mieta));
            const double h_eta = cdigamma(cplx(1.0, eta)).real() - std::log(eta);
            S.hterm[u] = (2.0 / A_BOHR_PP) * h_eta;
        }
        // distinct |k| (to 1e-15 in the Chebyshev argument, i.e. to rounding)
        std::vector<std::pair<long long, size_t>> zk(S.n);
        for (size_t u = 0; u < S.n; ++u) zk[u] = {std::llround(z_of[u] * 1e15), u};
        std::sort(zk.begin(), zk.end());
        S.iz.assign(S.n, 0);
        S.zu.clear();
        for (size_t i = 0; i < zk.size(); ++i) {
            if (i == 0 || zk[i].first != zk[i - 1].first) S.zu.push_back(z_of[zk[i].second]);
            S.iz[zk[i].second] = S.zu.size() - 1;
        }
        if (octant) return;   // the counts are the same for both sets
        n_below_kmin_ = below;
        kstar_max_ = kmax_seen;
        if (kmax_seen > mp_.k_max * (1.0 + 1e-12))
            throw std::invalid_argument("PP3DBinnedEvaluator: a bin has k* = " + std::to_string(kmax_seen * HBARC) +
                                        " MeV/c, above k_max = " + std::to_string(mp_.k_max * HBARC) +
                                        " MeV/c of the PP3DMultipole; construct it with a larger k_max");
    }

    // All orthonormal real Y_lm (even l <= Lmax, even m >= 0) at the unit vector u, in the
    // order of PP3DMultipole::modes (the same functions as real_Ylm())
    void ylm_all(const Vec3& u, double* Y) const {
        const int Lmax = mp_.Lmax;
        const double x = std::clamp(u[2], -1.0, 1.0);
        const double s2 = std::max(0.0, (1.0 - x) * (1.0 + x));
        const double rxy = std::hypot(u[0], u[1]);
        const double cp = rxy > 0.0 ? u[0] / rxy : 1.0, sp = rxy > 0.0 ? u[1] / rxy : 0.0;
        const double c2p = cp * cp - sp * sp, s2p = 2.0 * cp * sp;   // cos(2 phi), sin(2 phi)
        double cm = 1.0, sm = 0.0;   // cos(m phi), sin(m phi)
        double pmm = 1.0;            // P_m^m = (2m-1)!! sin^m(theta), no Condon-Shortley phase
        for (int m = 0; m <= Lmax; m += 2) {
            if (m > 0) {
                pmm *= double((2 * m - 3) * (2 * m - 1)) * s2;
                const double cn = cm * c2p - sm * s2p;
                sm = sm * c2p + cm * s2p;
                cm = cn;
            }
            double p2 = pmm, p1 = x * (2 * m + 1) * pmm;
            int idx = (m / 2) * (m / 2 + 1) / 2 + m / 2;            // mode (l = m, m)
            Y[idx] = ylm_norm_[idx] * pmm * cm;
            for (int l = m + 2; l <= Lmax; ++l) {
                const double p = (x * (2 * l - 1) * p1 - (l + m - 1) * p2) / (l - m);
                p2 = p1; p1 = p;
                if (l % 2 == 0) {
                    idx = (l / 2) * (l / 2 + 1) / 2 + m / 2;
                    Y[idx] = ylm_norm_[idx] * p * cm;
                }
            }
        }
    }

    // Chebyshev sums of all radial coefficients (rows of coef, one row per order j) at z
    void radial_sums(double z, const double* coef, double* acc) const {
        const int n_k = mp_.n_k, ncp = n_cols_pad_;
        for (int c = 0; c < ncp; ++c) acc[c] = 0.0;
        double tm2 = 1.0, tm1 = z;
        for (int j = 0; j < n_k; ++j) {
            double t;
            if (j == 0) t = 1.0;
            else if (j == 1) t = z;
            else { t = 2.0 * z * tm1 - tm2; tm2 = tm1; tm1 = t; }
            const double* row = coef + size_t(j) * ncp;
            for (int c = 0; c < ncp; ++c) acc[c] += row[c] * t;
        }
    }

    double eval_one(const BinSet& S, size_t u, const Params& P) const {
        const double k = S.k[u];
        if (k == 0.0) return 1.0 - P.lambda;
        const int nm = n_modes_;
        const double* acc = P.rad + S.iz[u] * size_t(n_cols_pad_);

        // Y_lm of k_hat in the principal-axis frame
        double Ybuf[MAX_COLS];
        const double* Y;
        if (P.V_identity) {
            Y = S.Ydiag.data() + u * nm;
        } else {
            const Vec3 khat = {S.kx[u] / k, S.ky[u] / k, S.kz[u] / k};
            const Mat3& V = P.V_T;
            const Vec3 kp = {
                V[0][0] * khat[0] + V[0][1] * khat[1] + V[0][2] * khat[2],
                V[1][0] * khat[0] + V[1][1] * khat[1] + V[1][2] * khat[2],
                V[2][0] * khat[0] + V[2][1] * khat[1] + V[2][2] * khat[2]
            };
            ylm_all(kp, Ybuf);
            Y = Ybuf;
        }
        double I1 = 1.0, dI2 = 0.0;
        cplx I4(0.0, 0.0);
        for (int im = 0; im < nm; ++im) {
            I1 += Y[im] * acc[im];
            dI2 += Y[im] * acc[nm + im];
            I4 += Y[im] * cplx(acc[2 * nm + im], acc[3 * nm + im]);
        }
        const double I3 = acc[4 * nm];

        // Exact free exchange term f(2k)
        const Vec3 q = {2.0 * S.kx[u], 2.0 * S.ky[u], 2.0 * S.kz[u]};
        double quad = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                quad += q[i] * P.M[i][j] * q[j];
        double arg = std::pow(std::max(0.0, quad), P.half_alpha);
        if (P.has_tau) arg += std::pow(std::abs(P.tau_scale * q[0]), P.alpha);
        const double I2 = std::exp(-arg) + dI2;

        // Strong amplitude and the master formula
        const double Ac = S.Ac[u], gk = S.g[u];
        const cplx inv_fc(P.inv_f0 + 0.5 * P.d0 * k * k - S.hterm[u], -k * Ac);
        const cplx fc = cplx(1.0) / inv_fc;
        const double fc2 = std::norm(fc);
        const double c_coul = Ac * (I1 - 0.5 * I2);
        const double c_I4 = 2.0 * k * gk * (cplx(0.0, 1.0) * S.Nc[u] * std::conj(fc) * I4).real();
        const double c_I3 = 2.0 * k * k * gk * gk * fc2 * I3;
        const double c_fr = P.c_fr * Ac * fc2;
        return 1.0 - P.lambda + P.lambda * (c_coul + c_I4 + c_I3 + c_fr);
    }
};

} // namespace pp3d
