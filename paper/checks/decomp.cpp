// Term-by-term out-vs-side anisotropy of the 3D pp correlation function (Method A, lambda=1)
#include "pp_fsi_3d.hpp"
#include <cstdio>
using namespace pp3d;
int main() {
    PPParams pp; pp.f0 = 7.82; pp.d0 = 2.77; pp.include_finite_range = true;
    PP3DExact ex;
    Source3D s = Source3D::diagonal(6.05, 3.50, 4.50, 2.0, 1.0, 0.0);  // PCMS radii, alpha=2
    std::printf("k[MeV]  dir    C        Coul(AcI1)  exch_free(-Ac f2k/2)  exch_coul(-Ac(I2-f2k)/2)  interf(I4)  strong2(I3)  fr\n");
    for (double kM : {10.0, 20.0, 30.0, 40.0, 60.0, 80.0}) {
        double k = kM / HBARC;
        for (int d = 0; d < 3; ++d) {
            Vec3 kv = {d==0?k:0.0, d==1?k:0.0, d==2?k:0.0};
            auto r = ex.evaluate_pcms(kv, s, pp);
            PPScattering sc(k, pp);
            double f2k = s.f_pcms({2*kv[0], 2*kv[1], 2*kv[2]});
            double cI4 = 2.0*k*std::exp(0.5*PI*sc.eta)*sc.Ac*(cplx(0,1)*std::conj(sc.N)*std::conj(sc.fc)*r.I4).real();
            double cI3 = 2.0*k*k*std::exp(PI*sc.eta)*sc.Ac*sc.Ac*std::norm(sc.fc)*r.I3;
            double cfr = -PI*s.D0_pcms()*sc.Ac*std::norm(sc.fc)*pp.d0;
            std::printf("%5.0f  %s  %.5f   %.5f    %+.5f              %+.5f                 %+.5f    %.5f     %+.5f\n",
                kM, d==0?"out ":(d==1?"side":"long"), r.C, sc.Ac*r.I1, -0.5*sc.Ac*f2k, -0.5*sc.Ac*(r.I2-f2k), cI4, cI3, cfr);
        }
    }
}
