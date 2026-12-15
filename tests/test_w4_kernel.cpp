// W4^(l) kernel of method B: eval_W4_multipole() (single integral with the Legendre moments Pi_l)
// against a brute-force evaluation of the two-dimensional form
//     W4^(l) = L_eta(-xi) - L_eta(xi) + int_0^1 P_l'(mu) [M_eta(xi,-mu) - M_eta(xi,mu)] dmu ,
// written out here with fine composite quadratures (it shares only the Gauss-Legendre nodes and
// P_l' with the header), and the argument checks of the PP3DMultipole constructor.
// Build and run: make test   (about 10 s)
#include "pp_fsi_3d.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace pp3d;

struct Rule { std::vector<double> x, w; };

// composite Gauss-Legendre rule on [a, b], panels of width ~h, n nodes each
static Rule composite(double a, double b, double h, int n) {
    Rule r;
    const GLRule gl = make_gauss_legendre(n);
    const int np = static_cast<int>(std::lround((b - a) / h));
    for (int p = 0; p < np; ++p) {
        const double lo = a + (b - a) * p / np, hi = a + (b - a) * (p + 1) / np;
        for (int i = 0; i < n; ++i) {
            r.x.push_back(0.5 * (hi - lo) * gl.x[i] + 0.5 * (hi + lo));
            r.w.push_back(0.5 * (hi - lo) * gl.w[i]);
        }
    }
    return r;
}

// L_eta(c) = -i int_0^inf ds (1+i/s)^{i eta} (c-is)^{-1+i eta} (c+1-is)^{-1-i eta},  s = e^t
static cplx L_brute(const Rule& T, double eta, double c) {
    cplx acc = 0.0;
    for (size_t i = 0; i < T.x.size(); ++i) {
        const double s = std::exp(T.x[i]);
        acc += T.w[i] * s * std::exp(cplx(0, eta) * std::log(cplx(1, 1 / s))
                                     + cplx(-1, eta) * std::log(cplx(c, -s))
                                     + cplx(-1, -eta) * std::log(cplx(c + 1, -s)));
    }
    return cplx(0, -1) * acc;
}

// M_eta(xi, mu) = int_0^inf ds (1+i/s)^{i eta} (A/den)^{i eta} [2s/A - (2s+i)/den],
// A = s^2 + xi^2, den = s^2 + i s + xi^2 - xi mu
static cplx M_brute(const Rule& T, double eta, double xi, double mu) {
    const double D = xi * xi - xi * mu;
    cplx acc = 0.0;
    for (size_t i = 0; i < T.x.size(); ++i) {
        const double s = std::exp(T.x[i]), A = s * s + xi * xi;
        const cplx den(s * s + D, s);
        const cplx fac = std::exp(cplx(0, eta) * (std::log(cplx(1, 1 / s)) + std::log(A) - std::log(den)));
        acc += T.w[i] * s * fac * (cplx(2 * s / A, 0) - cplx(2 * s, 1) / den);
    }
    return acc;
}

static void W4l_brute(const Rule& T, const Rule& U, double eta, double xi, int Lmax, cplx* out) {
    const int nl = Lmax / 2 + 1;
    const cplx w0 = L_brute(T, eta, -xi) - L_brute(T, eta, xi);
    for (int il = 0; il < nl; ++il) out[il] = w0;
    auto add = [&](double mu, double jac) {
        const cplx wt = M_brute(T, eta, xi, -mu) - M_brute(T, eta, xi, mu);
        for (int il = 1; il < nl; ++il) out[il] += jac * legendre_dP(2 * il, mu) * wt;
    };
    // mu in [0, 1], nodes clustered exponentially at the logarithmic singularity mu = xi
    // (xi < 1), or at mu = 1 (xi > 1)
    for (size_t i = 0; i < U.x.size(); ++i) {
        const double e = std::exp(-U.x[i]);
        if (xi < 1.0) {
            add(xi - xi * e, U.w[i] * xi * e);
            add(xi + (1.0 - xi) * e, U.w[i] * (1.0 - xi) * e);
        } else {
            add(1.0 - e, U.w[i] * e);
        }
    }
}

template <class F>
static bool throws_invalid_argument(F&& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
    return false;
}

int main() {
    const int Lmax = 12, nl = Lmax / 2 + 1;
    const Rule T = composite(-46.0, 30.0, 0.2, 8);   // t = ln s
    const Rule U = composite(0.0, 44.0, 0.25, 8);    // mu = xi -+ (...) e^{-u}
    const GLRule gl = make_gauss_legendre(12);       // nodes per panel, as in precompute_kernels()

    // eta = 1/(k a_B) at k* = 160, 11.4 and 2 MeV/c; xi near 0, below, near and above 1, and large
    const double etas[3] = {0.0214, 0.3, 1.71};
    const double xis[5] = {0.02, 0.4, 0.97, 1.6, 25.0};
    cplx ref[15][nl], val[15][nl];

    PP3D_OMP(omp parallel for schedule(dynamic))
    for (int j = 0; j < 15; ++j) {
        const double eta = etas[j / 5], xi = xis[j % 5];
        W4l_brute(T, U, eta, xi, Lmax, ref[j]);
        eval_W4_multipole(eta, xi, Lmax, gl, val[j]);
    }

    std::printf("W4^(l): eval_W4_multipole vs brute-force two-dimensional form\n");
    std::printf("|difference| for each l:\n%8s %8s", "eta", "xi");
    for (int il = 0; il < nl; ++il) std::printf("%7s%-3d", "l=", 2 * il);
    std::printf("\n");
    double worst = 0.0;
    for (int j = 0; j < 15; ++j) {
        std::printf("%8.4f %8.3f", etas[j / 5], xis[j % 5]);
        for (int il = 0; il < nl; ++il) {
            const double d = std::abs(val[j][il] - ref[j][il]);
            worst = std::max(worst, d);
            std::printf("   %.1e", d);
        }
        std::printf("\n");
    }
    const double tol = 1e-9;
    bool ok = worst < tol;
    std::printf("max |difference| = %.1e (tolerance %.0e): %s\n\n", worst, tol, ok ? "OK" : "FAILED");

    // argument checks of the constructor (n_k > 64 used to overrun a fixed buffer in evaluate_pcms)
    const bool g1 = throws_invalid_argument([] { PP3DMultipole m(2.0, 160.0, 80, 0, 8); });
    const bool g2 = throws_invalid_argument([] { PP3DMultipole m(2.0, 160.0, 8, 7, 8); });
    const bool g3 = throws_invalid_argument([] { PP3DMultipole m(2.0, 160.0, 8, 18, 8); });
    const bool g4 = throws_invalid_argument([] { PP3DMultipole m(160.0, 2.0, 8, 0, 8); });
    std::printf("constructor refuses n_k = 80: %s, odd l_max: %s, l_max = 18: %s, k_min > k_max: %s\n",
                g1 ? "OK" : "FAILED", g2 ? "OK" : "FAILED", g3 ? "OK" : "FAILED", g4 ? "OK" : "FAILED");
    ok = ok && g1 && g2 && g3 && g4;

    std::printf("%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
