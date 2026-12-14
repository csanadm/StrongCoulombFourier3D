import os, sys; sys.path.insert(0, os.getcwd())  # run from repo/paper/
import sys, csv
import validate_coord_table as V
rows = {}
with open("data/validation_cpp.csv") as f:
    for r in csv.DictReader(f): rows[(r["case"], int(r["k_mev"]), r["dir"])] = r
for case in ["Spherical_Cauchy","Boosted3D_Cauchy","CrossTerm_Cauchy"]:
    R2, alpha = V.CASES[case]; mA=mB6=mB8=mBA=0
    for k in [20,40]:
        ref = V.coord_eval_all_dirs_at_k(k, R2, alpha)
        for d in V.DIRS:
            r = rows[(case,k,d)]; C = ref[d][0]
            a,b6,b8 = float(r['C_exact']), float(r['C_L6']), float(r['C_L8'])
            mA=max(mA,abs(a-C)); mB6=max(mB6,abs(b6-C)); mB8=max(mB8,abs(b8-C)); mBA=max(mBA,abs(b8-a))
    print(f"{case}: A-ref {mA:.1e}  B6-ref {mB6:.1e}  B8-ref {mB8:.1e}  B8-A {mBA:.1e}", flush=True)
