#include "fsi_calc.hpp"
#include <cstdio>
int main(){
  for (int nn : {48, 96, 160}) {
    fsi::FsiCalculator c(fsi::PairSpec::preset("pp"), nn);
    c.set_finite_range(false);
    c.set_kstar_bins({10,20,40,80,150});
    for (double R : {3.5, 4.5}) for (double a : {2.0, 1.0}) {
      if ((R==3.5&&a==1.0)||(R==4.5&&a==2.0)) continue;
      auto s = fsi::Source::levy(R, a);
      std::printf("nodes=%d R=%.1f a=%.0f:", nn, R, a);
      for (size_t i=0;i<5;++i) std::printf(" %.6f", c.C(i, s, 1.0));
      std::printf("\n");
    }
  }
}
