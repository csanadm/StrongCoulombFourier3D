import csv
import numpy as np
import mpmath as mp

HBARC = 197.3269804
M_P = 938.27208816
ALPHA_EM = 1.0 / 137.035999084
A_B = 2.0 * HBARC / (ALPHA_EM * M_P)

def R2_pcms(Ro, Rs, Rl, Ros2, Rol2, Rsl2, beta_T):
    g = 1.0 / np.sqrt(1.0 - beta_T**2)
    return np.array([
        [g*g*Ro*Ro, g*Ros2, g*Rol2],
        [g*Ros2,    Rs*Rs,  Rsl2],
        [g*Rol2,    Rsl2,   Rl*Rl]
    ], dtype=float)

CASES = {
    "Spherical_Gauss":  (R2_pcms(3.5, 3.5, 3.5, 0, 0, 0, 0.0), 2),
    "Spherical_Cauchy": (R2_pcms(4.5, 4.5, 4.5, 0, 0, 0, 0.0), 1),
    "Boosted3D_Gauss":  (R2_pcms(4.5, 3.0, 3.8, 0, 0, 0, 0.70), 2),
    "Boosted3D_Cauchy": (R2_pcms(4.5, 3.5, 4.0, 0, 0, 0, 0.60), 1),
    "CrossTerm_Gauss":  (R2_pcms(5.0, 2.5, 3.8, 3.0, -2.5, 1.5, 0.0), 2),
    "CrossTerm_Cauchy": (R2_pcms(5.0, 2.5, 3.8, 3.0, -2.5, 1.5, 0.0), 1),
}

nd = np.sqrt(1.0 + 4.0 + 2.25)
DIRS = {
    "out":  np.array([1.0, 0.0, 0.0]),
    "side": np.array([0.0, 1.0, 0.0]),
    "long": np.array([0.0, 0.0, 1.0]),
    "obli": np.array([1.0/nd, 2.0/nd, -1.5/nd]),
}

def coord_eval_all_dirs_at_k(k_mev, R2, alpha, n_y=36, n_phi=24):
    """Independent 3D coordinate-space reference (mpmath hyp1f1 + hyperu) for all 4 dirs at fixed k."""
    k = k_mev / HBARC
    eta = 1.0 / (k * A_B)
    Ac = 2*np.pi*eta / (np.exp(2*np.pi*eta) - 1.0)
    N = np.exp(-0.5*np.pi*eta) * complex(mp.gamma(1 + 1j*eta))
    h = float(mp.re(mp.psi(0, 1 + 1j*eta))) - np.log(eta)
    fc = 1.0 / (1.0/7.82 + 0.5*2.77*k*k - (2.0/A_B)*h - 1j*k*Ac)

    det_R = np.sqrt(np.linalg.det(R2))
    R2_inv = np.linalg.inv(R2)

    # Composite radial quadrature: accurate even for heavy Cauchy tails at high k.
    rs_list, drs_list = [], []
    if alpha == 2:
        edges = [0.0, 5.0, 15.0, 35.0, 75.0]
        n_per = [36, 48, 48, 36]
    else:
        edges = [0.0, 4.0, 12.0, 30.0, 70.0, 180.0]
        n_per = [32, 48, 60, 60, 48]
    for a, b, n in zip(edges[:-1], edges[1:], n_per):
        gx, gw = np.polynomial.legendre.leggauss(n)
        rs_list.append(0.5*(b-a)*gx + 0.5*(b+a))
        drs_list.append(0.5*(b-a)*gw)
    # Tail [edges[-1], inf) via r = R_end / t, t in (0, 1)
    R_end = edges[-1]
    gx, gw = np.polynomial.legendre.leggauss(32)
    ts = 0.5*(gx + 1.0); wts = 0.5*gw
    rs_list.append(R_end / ts)
    drs_list.append(R_end / (ts**2) * wts)
    rs = np.concatenate(rs_list)
    drs = np.concatenate(drs_list)
    n_r = len(rs)

    ys, wys = np.polynomial.legendre.leggauss(n_y)
    phis = np.linspace(0, 2*np.pi, n_phi, endpoint=False)
    cphi, sphi = np.cos(phis), np.sin(phis)

    # Precompute wave-function arrays M1(ir, iy), M2(ir, iy), M3(ir), M4(ir, iy) ONCE for all 4 dirs.
    M1 = np.zeros((n_r, n_y))
    M2 = np.zeros((n_r, n_y))
    M3 = np.zeros(n_r)
    M4 = np.zeros((n_r, n_y), dtype=complex)
    for ir, r in enumerate(rs):
        u0 = complex(mp.hyperu(1 - 1j*eta, 2, 2j*k*r))
        mp_arr = np.array([complex(mp.hyp1f1(1 - 1j*eta, 1, 1j*k*r*(1.0 + y))) for y in ys])
        mm_arr = mp_arr[::-1]
        M1[ir] = mp_arr.real**2 + mp_arr.imag**2
        M2[ir] = (mp_arr * np.conj(mm_arr)).real
        M3[ir] = u0.real**2 + u0.imag**2
        M4[ir] = u0 * np.conj(mp_arr)

    res = {}
    Y_g, P_g = np.meshgrid(ys, phis, indexing='ij')
    S_g = np.sqrt(np.maximum(0.0, 1.0 - Y_g**2))
    nx = Y_g; ny = S_g * np.cos(P_g); nz = S_g * np.sin(P_g)
    w_r = drs * rs**2

    for dname, e_par in DIRS.items():
        tmp = np.array([0.0,0.0,1.0]) if abs(e_par[2]) < 0.9 else np.array([1.0,0.0,0.0])
        e_p1 = np.cross(tmp, e_par); e_p1 /= np.linalg.norm(e_p1)
        e_p2 = np.cross(e_par, e_p1)
        E = np.column_stack([e_par, e_p1, e_p2])
        Ainv = E.T @ R2_inv @ E
        quad = (Ainv[0,0]*nx**2 + Ainv[1,1]*ny**2 + Ainv[2,2]*nz**2
                + 2*Ainv[0,1]*nx*ny + 2*Ainv[0,2]*nx*nz + 2*Ainv[1,2]*ny*nz)
        if alpha == 2:
            D_bar = np.mean(np.exp(-0.25 * rs[:,None,None]**2 * quad[None,:,:]), axis=2) / ((4*np.pi)**1.5 * det_R)
        else:
            D_bar = np.mean(1.0 / (1.0 + rs[:,None,None]**2 * quad[None,:,:])**2, axis=2) / (np.pi**2 * det_R)
        W = 2*np.pi * w_r[:,None] * wys[None,:] * D_bar
        I1 = float(np.sum(W * M1))
        I2 = float(np.sum(W * M2))
        I3 = float(np.sum(W * M3[:,None]))
        I4 = complex(np.sum(W * M4))
        C = (Ac * (I1 - 0.5*I2)
             + 2*k*np.exp(0.5*np.pi*eta)*Ac * np.real(1j * np.conj(N) * np.conj(fc) * I4)
             + 2*k*k*np.exp(np.pi*eta)*Ac*Ac*(abs(fc)**2) * I3)
        res[dname] = (C, I1, I2, I3, I4)
    return res

if __name__ == "__main__":
    # Load C++ CSV
    rows = {}
    with open("data/validation_cpp.csv") as f:
        for r in csv.DictReader(f):
            rows[(r["case"], int(r["k_mev"]), r["dir"])] = (float(r["C_exact"]), float(r["C_L6"]), float(r["C_L8"]))

    print("=== INDEPENDENT 3D COORDINATE-SPACE VALIDATION TABLE (no f.-r. term, lambda=1) ===")
    print(f"{'Source case':<20} | {'max|A-coord|':>12} | {'max|B(L6)-coord|':>16} | {'max|B(L8)-coord|':>16} | {'max|B(L6)-A|':>12} | {'max|B(L8)-A|':>12}")
    print("-" * 102)
    for cname, (R2, alpha) in CASES.items():
        dA, dB6, dB8, d6A, d8A = 0.0, 0.0, 0.0, 0.0, 0.0
        ks_test = [10, 20, 40, 80, 150] if alpha == 2 else [20, 40, 80, 150]
        for k_mev in ks_test:
            ref_map = coord_eval_all_dirs_at_k(k_mev, R2, alpha)
            for dname in DIRS:
                C_ref = ref_map[dname][0]
                C_ex, C_6, C_8 = rows[(cname, k_mev, dname)]
                dA  = max(dA,  abs(C_ex - C_ref))
                dB6 = max(dB6, abs(C_6  - C_ref))
                dB8 = max(dB8, abs(C_8  - C_ref))
                d6A = max(d6A, abs(C_6  - C_ex))
                d8A = max(d8A, abs(C_8  - C_ex))
        print(f"{cname:<20} | {dA:12.2e} | {dB6:16.2e} | {dB8:16.2e} | {d6A:12.2e} | {d8A:12.2e}")
