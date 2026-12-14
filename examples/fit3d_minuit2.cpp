// 3D pp femtoscopy fit with Minuit2: C(Q_out, Q_side, Q_long) of a Levy source with
// Coulomb and strong final-state interactions, evaluated with PP3DBinnedEvaluator.
//
// Build:  make fit3d                 (Minuit2 from ROOT: root-config on PATH)
//         make fit3d MINUIT2_DIR=/path/to/standalone/minuit2
// Run:    make fit_example           (makes the synthetic data, then fits it)
//         ./build/fit3d_minuit2 examples/configs/pp3d.cfg
//
// Config (key = value; '#' starts a comment):
//   data          text file with five columns: Q_out Q_side Q_long [MeV/c, LCMS]  C  err
//                 (bins with err <= 0 are skipped)
//   beta_T        pair transverse velocity of the kT bin (fixed)
//   fit_max       MeV/c: fit the bins with |Q_out|, |Q_side|, |Q_long| <= fit_max (default: all)
//   finite_range  1/0: the d0 term of the master formula (default 1)
//   lmax, n_k, n_x  multipole settings (defaults 8, 40, 32)
//   threads       number of OpenMP threads; 0 or absent: the OpenMP default (all logical
//                 CPUs, or OMP_NUM_THREADS). Fewer can be faster, see the README.
//   output        prefix of the output file (default fit_pp3d)
//   Parameters:   <name> = start [step] [min max] [fixed]
//     Without min max the default limits apply (lambda 0..1, alpha 0.5..2, Ro, Rs, Rl
//     0.3..15 fm, tau 0..20 fm, none for the others); a parameter not in the file keeps its
//     default (cross terms, tau, f0 = 7.82 fm and d0 = 2.77 fm fixed).
//     norm, lambda, alpha, Ro, Rs, Rl [fm], Ros2, Rol2, Rsl2 [fm^2] (the off-diagonal
//     elements of R^2_LCMS), tau [fm] (LCMS emission duration), f0, d0 [fm].
//     A cross term fixed at 0 lets the evaluator fold the bins to one octant (fastest).
//
// Output: fit results on stdout; <output>_bins.csv with Q_out, Q_side, Q_long, data, err and
// the fitted model at each fitted bin.

#include "pp_fsi_3d.hpp"

#include "Minuit2/FCNBase.h"
#include "Minuit2/FunctionMinimum.h"
#include "Minuit2/MnHesse.h"
#include "Minuit2/MnMigrad.h"
#include "Minuit2/MnStrategy.h"
#include "Minuit2/MnUserParameterState.h"
#include "Minuit2/MnUserParameters.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace pp3d;

namespace {

const std::vector<std::string> PAR_NAMES = {"norm", "lambda", "alpha", "Ro", "Rs", "Rl",
                                            "Ros2", "Rol2", "Rsl2", "tau", "f0", "d0"};
enum { P_NORM, P_LAMBDA, P_ALPHA, P_RO, P_RS, P_RL, P_ROS2, P_ROL2, P_RSL2, P_TAU, P_F0, P_D0 };

struct ParSpec {
    double start = 0.0, step = 0.1, lo = 0.0, hi = 0.0;
    bool limited = false, fixed = false;
};

std::map<std::string, ParSpec> default_pars() {
    std::map<std::string, ParSpec> d;
    d["norm"] = {1.0, 0.01, 0, 0, false, false};
    d["lambda"] = {0.8, 0.05, 0.0, 1.0, true, false};
    d["alpha"] = {1.5, 0.05, 0.5, 2.0, true, false};
    for (const char* r : {"Ro", "Rs", "Rl"}) d[r] = {3.0, 0.1, 0.3, 15.0, true, false};
    for (const char* r : {"Ros2", "Rol2", "Rsl2"}) d[r] = {0.0, 0.2, 0, 0, false, true};
    d["tau"] = {0.0, 0.1, 0.0, 20.0, true, true};
    d["f0"] = {7.82, 0.1, 0, 0, false, true};
    d["d0"] = {2.77, 0.1, 0, 0, false, true};
    return d;
}

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) return "";
    const auto b = s.find_last_not_of(" \t\r");
    return s.substr(a, b - a + 1);
}

struct Config {
    std::map<std::string, std::string> keys;
    std::map<std::string, ParSpec> pars = default_pars();

    std::string get(const std::string& k, const std::string& def) const {
        auto it = keys.find(k);
        return it == keys.end() ? def : it->second;
    }
};

Config read_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open config file " + path);
    Config cfg;
    const std::vector<std::string> global = {"data", "beta_T", "fit_max", "finite_range", "lmax", "n_k", "n_x",
                                             "threads", "output"};
    std::string line;
    int ln = 0;
    while (std::getline(in, line)) {
        ++ln;
        line = trim(line.substr(0, line.find('#')));
        if (line.empty()) continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) throw std::runtime_error(path + ":" + std::to_string(ln) + ": expected key = value");
        const std::string key = trim(line.substr(0, eq)), val = trim(line.substr(eq + 1));
        if (std::find(global.begin(), global.end(), key) != global.end()) {
            cfg.keys[key] = val;
            continue;
        }
        if (std::find(PAR_NAMES.begin(), PAR_NAMES.end(), key) == PAR_NAMES.end())
            throw std::runtime_error(path + ":" + std::to_string(ln) + ": unknown key '" + key + "'");
        ParSpec p = cfg.pars[key];
        p.fixed = false;
        std::istringstream ss(val);
        std::vector<double> num;
        std::string tok;
        while (ss >> tok) {
            if (tok == "fixed") p.fixed = true;
            else num.push_back(std::stod(tok));
        }
        if (num.empty() || num.size() == 3 || num.size() > 4)
            throw std::runtime_error(path + ":" + std::to_string(ln) + ": expected start [step] [min max] [fixed]");
        p.start = num[0];
        if (num.size() >= 2) p.step = num[1];
        if (num.size() == 4) { p.lo = num[2]; p.hi = num[3]; p.limited = true; }
        cfg.pars[key] = p;
    }
    // Method B needs a diagonal R^2 when tau > 0 (see PP3DMultipole::prepare_source).
    const ParSpec& t = cfg.pars["tau"];
    if (!(t.fixed && t.start == 0.0))
        for (const char* r : {"Ros2", "Rol2", "Rsl2"}) {
            const ParSpec& c = cfg.pars[r];
            if (!(c.fixed && c.start == 0.0))
                throw std::runtime_error(path + ": tau can be nonzero or free only with the cross terms fixed at 0 "
                                         "(here " + std::string(r) + " is not)");
        }
    return cfg;
}

struct Data {
    std::vector<Vec3> Q;
    std::vector<double> C, err;
};

Data read_data(const std::string& path, double fit_max) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open data file " + path + " (for the example: make example_data)");
    Data d;
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line.substr(0, line.find('#')));
        if (line.empty()) continue;
        std::istringstream ss(line);
        double qo, qs, ql, c, e;
        if (!(ss >> qo >> qs >> ql >> c >> e)) throw std::runtime_error("bad line in " + path + ": " + line);
        if (!(e > 0.0)) continue;
        if (std::max({std::abs(qo), std::abs(qs), std::abs(ql)}) > fit_max) continue;
        d.Q.push_back({qo, qs, ql});
        d.C.push_back(c);
        d.err.push_back(e);
    }
    return d;
}

class Chi2FCN : public ROOT::Minuit2::FCNBase {
public:
    Chi2FCN(const PP3DBinnedEvaluator& ev, const Data& d, double beta_T, bool finite_range)
        : ev_(ev), d_(d), beta_T_(beta_T), fr_(finite_range) {}

    Source3D source(const std::vector<double>& p) const {
        Source3D s = Source3D::with_cross_terms(p[P_RO], p[P_RS], p[P_RL], p[P_ROS2], p[P_ROL2], p[P_RSL2],
                                                p[P_ALPHA], p[P_LAMBDA], beta_T_);
        s.tau_lcms = p[P_TAU];
        return s;
    }
    PPParams strong(const std::vector<double>& p) const {
        PPParams pp;
        pp.f0 = p[P_F0];
        pp.d0 = p[P_D0];
        pp.include_finite_range = fr_;
        return pp;
    }

    double operator()(const std::vector<double>& p) const override {
        ++n_calls_;
        try {
            return ev_.chi2(source(p), strong(p), d_.C, d_.err, p[P_NORM]);
        } catch (const std::exception&) {   // e.g. R^2 not positive definite
            return 1e30;
        }
    }
    double Up() const override { return 1.0; }
    long n_calls() const { return n_calls_; }

private:
    const PP3DBinnedEvaluator& ev_;
    const Data& d_;
    double beta_T_;
    bool fr_;
    mutable long n_calls_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <config file>\n";
        return 1;
    }
    try {
        using Clock = std::chrono::steady_clock;
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const Config cfg = read_config(argv[1]);
        const double beta_T = std::stod(cfg.get("beta_T", "0"));
        const double fit_max = std::stod(cfg.get("fit_max", "1e30"));
        const bool fr = std::stoi(cfg.get("finite_range", "1")) != 0;
        const int lmax = std::stoi(cfg.get("lmax", "8"));
        const int n_k = std::stoi(cfg.get("n_k", "40"));
        const int n_x = std::stoi(cfg.get("n_x", "32"));
        const int threads = std::stoi(cfg.get("threads", "0"));
        const std::string output = cfg.get("output", "fit_pp3d");
        const std::string data_path = cfg.get("data", "");
        if (data_path.empty()) throw std::runtime_error("config: 'data' is missing");

        const Data d = read_data(data_path, fit_max);
        if (d.Q.empty()) throw std::runtime_error("no bins to fit");

        // Multipole grid up to the largest k* of the fitted bins (at least 160 MeV/c)
        Source3D kin;
        kin.beta_T = beta_T;
        double kstar_max = 0.0;
        for (const auto& q : d.Q) {
            const Vec3 k = kin.k_pcms_from_Q_lcms(q);
            kstar_max = std::max(kstar_max, HBARC * std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]));
        }
        const double k_max_mev = std::max(160.0, std::ceil(1.01 * kstar_max));
#ifdef _OPENMP
        if (threads > 0) omp_set_num_threads(threads);
        std::printf("OpenMP threads: %d\n", omp_get_max_threads());
#else
        if (threads > 1) std::printf("Note: built without OpenMP, running on one thread\n");
#endif
        auto t0 = Clock::now();
        PP3DMultipole mp(2.0, k_max_mev, n_k, lmax, n_x);
        auto t1 = Clock::now();
        PP3DBinnedEvaluator ev(mp, d.Q, beta_T);
        auto t2 = Clock::now();
        std::printf("%zu bins from %s (|Q_i| <= %g MeV/c), k* up to %.1f MeV/c\n", d.Q.size(), data_path.c_str(),
                    fit_max, kstar_max);
        std::printf("Multipole kernels (Lmax=%d, n_k=%d, n_x=%d, k* in [2, %.0f] MeV/c): %.0f ms; evaluator set-up: %.0f ms\n",
                    lmax, n_k, n_x, k_max_mev, ms(t0, t1), ms(t1, t2));
        std::printf("Points evaluated per call: %zu with cross terms, %zu without\n",
                    ev.n_points_with_cross_terms(), ev.n_points_without_cross_terms());
        if (ev.n_below_kmin() > 0)
            std::printf("Note: %zu bins have k* < 2 MeV/c\n", ev.n_below_kmin());

        ROOT::Minuit2::MnUserParameters upar;
        for (const auto& name : PAR_NAMES) {
            const ParSpec& p = cfg.pars.at(name);
            upar.Add(name, p.start, p.step);
            if (p.limited) upar.SetLimits(name, p.lo, p.hi);
            if (p.fixed) upar.Fix(name);
        }

        Chi2FCN fcn(ev, d, beta_T, fr);
        auto t3 = Clock::now();
        ROOT::Minuit2::MnMigrad migrad(fcn, upar, ROOT::Minuit2::MnStrategy(1));
        ROOT::Minuit2::FunctionMinimum min = migrad();
        ROOT::Minuit2::MnHesse hesse;
        hesse(fcn, min);
        auto t4 = Clock::now();

        const auto& st = min.UserState();
        int n_free = 0;
        for (const auto& name : PAR_NAMES)
            if (!st.Parameter(st.Index(name)).IsFixed()) ++n_free;
        const double chi2 = min.Fval();
        const long ndf = long(d.Q.size()) - n_free;
        std::printf("\nMigrad + Hesse: %s, %ld chi^2 calls in %.1f s (%.2f ms per call)\n",
                    min.IsValid() ? "valid minimum" : "INVALID minimum", fcn.n_calls(), ms(t3, t4) / 1000.0,
                    ms(t3, t4) / double(fcn.n_calls()));
        std::printf("chi^2 / NDF = %.1f / %ld = %.4f\n\n", chi2, ndf, chi2 / double(ndf));
        const char* units[] = {"", "", "", "fm", "fm", "fm", "fm^2", "fm^2", "fm^2", "fm", "fm", "fm"};
        for (size_t i = 0; i < PAR_NAMES.size(); ++i) {
            const auto& par = st.Parameter(st.Index(PAR_NAMES[i]));
            if (par.IsFixed())
                std::printf("  %-7s = %10.5f            (fixed) %s\n", PAR_NAMES[i].c_str(), par.Value(), units[i]);
            else
                std::printf("  %-7s = %10.5f +- %-9.5f %s\n", PAR_NAMES[i].c_str(), par.Value(), par.Error(), units[i]);
        }

        // Model at the fitted bins
        std::vector<double> p(PAR_NAMES.size());
        for (size_t i = 0; i < PAR_NAMES.size(); ++i) p[i] = st.Value(st.Index(PAR_NAMES[i]));
        const std::vector<double> C = ev.evaluate(fcn.source(p), fcn.strong(p));
        const std::string csv = output + "_bins.csv";
        FILE* f = std::fopen(csv.c_str(), "w");
        if (!f) throw std::runtime_error("cannot write " + csv);
        std::fprintf(f, "Q_out,Q_side,Q_long,C,err,model\n");
        for (size_t b = 0; b < d.Q.size(); ++b)
            std::fprintf(f, "%.4f,%.4f,%.4f,%.6f,%.6f,%.6f\n", d.Q[b][0], d.Q[b][1], d.Q[b][2], d.C[b], d.err[b],
                         p[P_NORM] * C[b]);
        std::fclose(f);
        std::printf("\nwrote %s\n", csv.c_str());
        return min.IsValid() ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
