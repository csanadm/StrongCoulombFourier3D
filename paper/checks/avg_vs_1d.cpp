// Independent check: direction-average of the 3D pp correlation function (Method B, and Method A
// on a coarse grid) must equal the 1D StrongCoulombFourier result for the angle-averaged source f_s.
#include "pp_fsi_3d.hpp"
#include "fsi_calc.hpp"
#include <cstdio>
#include <vector>
#include <cmath>

using pp3d::Vec3;

static double fs_avg(const pp3d::Source3D& s, double q) {
    // spherical average of f_PCMS over directions: GL 64 in cos(theta), 128 uniform in phi
    static auto gl = pp3d::make_gauss_legendre(64);
    double acc = 0.0;
    const int nphi = 128;
    for (int i = 0; i < 64; ++i) {
        double mu = gl.x[i], st = std::sqrt(1.0 - mu * mu);
        for (int j = 0; j < nphi; ++j) {
            double ph = 2.0 * M_PI * (j + 0.5) / nphi;
            Vec3 qv = {q * st * std::cos(ph), q * st * std::sin(ph), q * mu};
            acc += gl.w[i] * s.f_pcms(qv) / nphi;
        }
    }
    return 0.5 * acc;
}

int main() {
    pp3d::PPParams pp; pp.f0 = 7.82; pp.d0 = 2.77; pp.include_finite_range = true;
    pp3d::PP3DMultipole mult8(2.0, 160.0, 40, 8, 32);
    pp3d::PP3DExact exact;

    struct Case { const char* name; pp3d::Source3D s; bool lcms_sph; double R; };
    std::vector<Case> cases = {
        {"LCMS-spherical Levy R=4 a=1.4 bT=0.7", pp3d::Source3D::diagonal(4.0, 4.0, 4.0, 1.4, 1.0, 0.7), true, 4.0},
        {"diag (4.5,3.5,4.0) a=1.4 bT=0.7",      pp3d::Source3D::diagonal(4.5, 3.5, 4.0, 1.4, 1.0, 0.7), false, 0},
        {"cross (5,2.5,3.8;3,-2.5,1.5) a=1.2 bT=0.5", pp3d::Source3D::with_cross_terms(5.0, 2.5, 3.8, 3.0, -2.5, 1.5, 1.2, 1.0, 0.5), false, 0},
        {"diag (3,2,2.5) a=2 bT=0.8",             pp3d::Source3D::diagonal(3.0, 2.0, 2.5, 2.0, 1.0, 0.8), false, 0},
    };
    std::vector<double> ks = {5, 10, 20, 30, 40, 60, 100, 150};

    fsi::FsiCalculator calc(fsi::PairSpec::preset("pp"), 160);   // 160 nodes: converged to ~1e-5 (paper/checks/sph1d.cpp)
    calc.set_kstar_bins(ks);

    auto gl = pp3d::make_gauss_legendre(24);
    const int nphi = 48;
    auto glA = pp3d::make_gauss_legendre(8);
    const int nphiA = 16;

    for (auto& c : cases) {
        auto cache = mult8.prepare_source(c.s, pp);
        fsi::Source src1d;
        if (c.lcms_sph) src1d = fsi::Source::levy(c.R, c.s.alpha, c.s.beta_T);
        else {
            pp3d::Source3D s = c.s;
            src1d = fsi::Source::general([s](double q) { return fs_avg(s, q); }, s.D0_pcms());
        }
        std::printf("=== %s   D0_3D=%.6e  D0_1D=%.6e\n", c.name, c.s.D0_pcms(), src1d.density_at_origin());
        std::printf("  k[MeV]   C_1D        <C_B,L8>    diff        <C_A>(8x16)  diffA      min/max C_B over dirs\n");
        for (size_t ik = 0; ik < ks.size(); ++ik) {
            double k = ks[ik] / pp3d::HBARC;
            double C1 = calc.evaluate(ik, src1d, 1.0).total;
            double avg = 0.0, cmin = 1e9, cmax = -1e9;
            for (int i = 0; i < 24; ++i) {
                double mu = gl.x[i], st = std::sqrt(1.0 - mu * mu);
                for (int j = 0; j < nphi; ++j) {
                    double ph = 2.0 * M_PI * (j + 0.5) / nphi;
                    Vec3 kv = {k * st * std::cos(ph), k * st * std::sin(ph), k * mu};
                    double C = mult8.evaluate_pcms(kv, cache).C;
                    avg += 0.5 * gl.w[i] * C / nphi;
                    cmin = std::min(cmin, C); cmax = std::max(cmax, C);
                }
            }
            double avgA = NAN;
            if (ks[ik] == 20 || ks[ik] == 40) {
                avgA = 0.0;
                for (int i = 0; i < 8; ++i) {
                    double mu = glA.x[i], st = std::sqrt(1.0 - mu * mu);
                    for (int j = 0; j < nphiA; ++j) {
                        double ph = 2.0 * M_PI * (j + 0.5) / nphiA;
                        Vec3 kv = {k * st * std::cos(ph), k * st * std::sin(ph), k * mu};
                        avgA += 0.5 * glA.w[i] * exact.evaluate_pcms(kv, c.s, pp).C / nphiA;
                    }
                }
            }
            std::printf("  %6.1f  %.7f  %.7f  %+.2e   %.7f  %+.2e   %.4f / %.4f\n", ks[ik], C1, avg, avg - C1,
                        avgA, avgA - C1, cmin, cmax);
        }
    }
    return 0;
}
