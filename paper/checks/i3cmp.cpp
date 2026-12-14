#include "fsi_calc.hpp"
#include <cstdio>
int main(){
  fsi::FsiCalculator c(fsi::PairSpec::preset("pp"), 160);
  c.set_kstar_bins({10,20,40,80,150});
  auto s = fsi::Source::levy(3.5, 2.0);
  for (size_t i=0;i<5;++i){ auto I=c.integrals(i,s); std::printf("k=%.0f I1=%.7f I2=%.7f I3=%.7f I4=(%.7f,%.7f)\n", c.bin(i).k_MeV, I.I1,I.I2,I.I3,I.I4.real(),I.I4.imag()); }
}
