#include "pp_fsi_3d.hpp"
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace pp3d;

struct TestCase {
    std::string name;
    Source3D src;
};

int main() {
    PP3DMultipole mult6(2.0, 160.0, 32, 6, 40);
    PP3DMultipole mult8(2.0, 160.0, 32, 8, 40);
    PP3DExact exact(24, 24, 24, 28, 32, 12, 16);
    PPParams pp;
    pp.f0 = 7.82;
    pp.d0 = 2.77;
    pp.include_finite_range = false; // compare pure wave-function integral (no f.-r. term), as in main.tex Table 1

    std::vector<TestCase> cases = {
        {"Spherical_Gauss",   Source3D::diagonal(3.5, 3.5, 3.5, 2.0, 1.0, 0.0)},
        {"Spherical_Cauchy",  Source3D::diagonal(4.5, 4.5, 4.5, 1.0, 1.0, 0.0)},
        {"Boosted3D_Gauss",   Source3D::diagonal(4.5, 3.0, 3.8, 2.0, 1.0, 0.70)},
        {"Boosted3D_Cauchy",  Source3D::diagonal(4.5, 3.5, 4.0, 1.0, 1.0, 0.60)},
        {"CrossTerm_Gauss",   Source3D::with_cross_terms(5.0, 2.5, 3.8, 3.0, -2.5, 1.5, 2.0, 1.0, 0.0)},
        {"CrossTerm_Cauchy",  Source3D::with_cross_terms(5.0, 2.5, 3.8, 3.0, -2.5, 1.5, 1.0, 1.0, 0.0)},
    };

    double nd = std::sqrt(1.0 + 4.0 + 2.25);
    std::vector<std::pair<std::string, Vec3>> dirs = {
        {"out",  {1, 0, 0}},
        {"side", {0, 1, 0}},
        {"long", {0, 0, 1}},
        {"obli", {1.0/nd, 2.0/nd, -1.5/nd}},
    };
    std::vector<double> ks = {10.0, 20.0, 40.0, 80.0, 150.0};

    std::cout << "case,k_mev,dir,C_exact,C_L6,C_L8,I1_ex,I2_ex,I3_ex,I4re_ex,I4im_ex\n";
    std::cout << std::fixed << std::setprecision(9);
    for (const auto& tc : cases) {
        auto c6 = mult6.prepare_source(tc.src, pp);
        auto c8 = mult8.prepare_source(tc.src, pp);
        for (double k_mev : ks) {
            for (const auto& [dname, d] : dirs) {
                Vec3 kv = {d[0]*k_mev/HBARC, d[1]*k_mev/HBARC, d[2]*k_mev/HBARC};
                auto ex = exact.evaluate_pcms(kv, tc.src, pp);
                auto m6 = mult6.evaluate_pcms(kv, c6);
                auto m8 = mult8.evaluate_pcms(kv, c8);
                std::cout << tc.name << "," << (int)k_mev << "," << dname << ","
                          << ex.C << "," << m6.C << "," << m8.C << ","
                          << ex.I1 << "," << ex.I2 << "," << ex.I3 << ","
                          << ex.I4.real() << "," << ex.I4.imag() << "\n";
            }
        }
    }
    return 0;
}
