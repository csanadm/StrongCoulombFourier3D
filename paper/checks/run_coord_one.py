import os, sys; sys.path.insert(0, os.getcwd())  # run from repo/paper/
import sys, csv, time
sys.argv_save = list(sys.argv)
import validate_coord_table as V
case = sys.argv[1]; ks = [int(x) for x in sys.argv[2].split(',')]
rows = {}
with open("data/validation_cpp.csv") as f:
    for r in csv.DictReader(f):
        rows[(r["case"], int(r["k_mev"]), r["dir"])] = r
R2, alpha = V.CASES[case]
for k in ks:
    t0 = time.time()
    ref = V.coord_eval_all_dirs_at_k(k, R2, alpha)
    for d in V.DIRS:
        r = rows[(case, k, d)]
        C, I1, I2, I3, I4 = ref[d]
        print(f"{case:18s} k={k:3d} {d}: Cref={C:.6f} C_A={float(r['C_exact']):.6f} C_L8={float(r['C_L8']):.6f} "
              f"dA={float(r['C_exact'])-C:+.1e} dB6={float(r['C_L6'])-C:+.1e} dB8={float(r['C_L8'])-C:+.1e} | I4ref=({I4.real:.5f},{I4.imag:.5f}) "
              f"I4A=({float(r['I4re_ex']):.5f},{float(r['I4im_ex']):.5f}) I1ref={I1:.5f} I1A={float(r['I1_ex']):.5f}", flush=True)
    print(f"  [{time.time()-t0:.1f}s]", flush=True)
