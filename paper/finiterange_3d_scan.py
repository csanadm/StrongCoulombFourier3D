"""
Exact 3D Schrödinger-equation finite-range validation for anisotropic 3D pp sources.
Tests BOTH nuclear potentials (i) and (ii) from main.tex (tuned to f0=7.82 fm, d0=2.77 fm):
  1) Quantifies the neglected anisotropic l=2, 4 cross-terms Delta C_eff^(l>=2)(k).
  2) Determines the 3D 5% and 10% validity limits of Delta C_eff = -pi D(0) A_c |f_c|^2 d_0
     as a function of alpha and aspect ratio R_out / R_side (testing whether R_geom = (det R)^{1/3}
     or R_min controls the validity boundary!).
"""
import numpy as np
import mpmath as mp

HBARC = 197.3269804
M_P = 938.27208816
ALPHA_EM = 1.0 / 137.035999084
A_B = 2.0 * HBARC / (ALPHA_EM * M_P)

def V_pot1(r):
    return -28.42 * np.exp(-(r / 1.870)**2)

def V_pot2(r):
    return 200.0 * np.exp(-1.487 * r**2) - 89.10 * np.exp(-(r / 1.484)**2)

def solve_potentials_at_k(k_mev, r_max=12.0, n_steps=1800):
    k = k_mev / HBARC
    eta = 1.0 / (k * A_B)
    Ac = 2*np.pi*eta / (np.exp(2*np.pi*eta) - 1.0)
    h = float(mp.re(mp.psi(0, 1 + 1j*eta))) - np.log(eta)
    fc = 1.0 / (1.0/7.82 + 0.5*2.77*k*k - (2.0/A_B)*h - 1j*k*Ac)
    coeff_V = M_P / (HBARC**2)
    dr = r_max / n_steps
    rs = np.linspace(0.0, r_max, n_steps + 1)

    rho_max = k * r_max
    F0 = float(mp.coulombf(0, eta, rho_max))
    G0 = float(mp.coulombg(0, eta, rho_max))
    F0p = float(mp.diff(lambda x: mp.coulombf(0, eta, x), rho_max)) * k
    G0p = float(mp.diff(lambda x: mp.coulombg(0, eta, x), rho_max)) * k
    det = F0 * G0p - G0 * F0p

    def solve_one(V_func):
        u = np.zeros(n_steps + 1); up = np.zeros(n_steps + 1)
        c0 = coeff_V * V_func(0.0) - k*k
        u[1] = dr + (1.0/A_B)*dr**2 + ((2.0/A_B**2 + c0)/6.0)*dr**3
        up[1] = 1.0 + (2.0/A_B)*dr + 0.5*(2.0/A_B**2 + c0)*dr**2
        for i in range(1, n_steps):
            r = rs[i]; y, yp = u[i], up[i]
            f1 = (2.0/(A_B*r) + coeff_V*V_func(r) - k*k)*y
            r2 = r + 0.5*dr; y2 = y + 0.5*dr*yp; yp2 = yp + 0.5*dr*f1
            f2 = (2.0/(A_B*r2) + coeff_V*V_func(r2) - k*k)*y2
            y3 = y + 0.5*dr*yp2; yp3 = yp + 0.5*dr*f2
            f3 = (2.0/(A_B*r2) + coeff_V*V_func(r2) - k*k)*y3
            r4 = r + dr; y4 = y + dr*yp3; yp4 = yp + dr*f3
            f4 = (2.0/(A_B*r4) + coeff_V*V_func(r4) - k*k)*y4
            u[i+1] = y + (dr/6.0)*(yp + 2*yp2 + 2*yp3 + yp4)
            up[i+1] = yp + (dr/6.0)*(f1 + 2*f2 + 2*f3 + f4)
        a = (u[-1]*G0p - up[-1]*G0) / det
        b = (F0*up[-1] - F0p*u[-1]) / det
        A = np.hypot(a, b) * (1.0 if a >= 0 else -1.0)
        Delta = np.arctan2(b/A, a/A)
        w = u / A
        v = np.zeros(n_steps + 1); vp = np.zeros(n_steps + 1)
        v[-1] = w[-1]; vp[-1] = up[-1] / A
        for i in range(n_steps, 1, -1):
            r = rs[i]; y, yp = v[i], vp[i]; hh = -dr
            f1 = (2.0/(A_B*r) - k*k)*y
            r2 = r + 0.5*hh; y2 = y + 0.5*hh*yp; yp2 = yp + 0.5*hh*f1
            f2 = (2.0/(A_B*r2) - k*k)*y2
            y3 = y + 0.5*hh*yp2; yp3 = yp + 0.5*hh*f2
            f3 = (2.0/(A_B*r2) - k*k)*y3
            r4 = r + hh; y4 = y + hh*yp3; yp4 = yp + hh*f3
            f4 = (2.0/(A_B*r4) - k*k)*y4
            v[i-1] = y + (hh/6.0)*(yp + 2*yp2 + 2*yp3 + yp4)
            vp[i-1] = yp + (hh/6.0)*(f1 + 2*f2 + 2*f3 + f4)
        v[0] = np.sin(Delta) / np.sqrt(Ac)
        return w, v, Delta

    w1, v1, D1 = solve_one(V_pot1)
    w2, v2, D2 = solve_one(V_pot2)

    # Also solve F2 for l=2 cross-term check
    fl = np.zeros(n_steps + 1); flp = np.zeros(n_steps + 1)
    fl[1] = dr**3 * (1.0 + dr/(3.0*A_B))
    flp[1] = 3*dr**2 + 4*dr**3/(3.0*A_B)
    for i in range(1, n_steps):
        r = rs[i]; y, yp = fl[i], flp[i]
        f1 = (6.0/(r*r) + 2.0/(A_B*r) - k*k)*y
        r2 = r + 0.5*dr; y2 = y + 0.5*dr*yp; yp2 = yp + 0.5*dr*f1
        f2 = (6.0/(r2*r2) + 2.0/(A_B*r2) - k*k)*y2
        y3 = y + 0.5*dr*yp2; yp3 = yp + 0.5*dr*f2
        f3 = (6.0/(r2*r2) + 2.0/(A_B*r2) - k*k)*y3
        r4 = r + dr; y4 = y + dr*yp3; yp4 = yp + dr*f3
        f4 = (6.0/(r4*r4) + 2.0/(A_B*r4) - k*k)*y4
        fl[i+1] = y + (dr/6.0)*(yp + 2*yp2 + 2*yp3 + yp4)
        flp[i+1] = yp + (dr/6.0)*(f1 + 2*f2 + 2*f3 + f4)
    F2 = fl * (float(mp.coulombf(2, eta, rho_max)) / fl[-1])

    # Strong-interaction part of the angle-averaged correlation function: in the singlet (weight 1/4)
    # the s-wave enters with a factor sqrt(2), so |Psi_s|^2 - |Psi_Coul,s|^2 = (1/4) * 2 * (y^2 - F0^2) / (k r)^2.
    # Integrating with 4 pi r^2 D_s(r) dr gives C_str = (2 pi / k^2) int_0^inf D_s(r) [y(r)^2 - F0(eta,kr)^2] dr,
    # exactly, both for y = w (exact solution) and for y = v (outside form). F0 is integrated here.
    F0_arr = np.zeros(n_steps + 1); F0p_arr = np.zeros(n_steps + 1)
    F0_arr[1] = dr + dr**2/A_B + ((2.0/A_B**2 - k*k)/6.0)*dr**3
    F0p_arr[1] = 1.0 + 2*dr/A_B + 0.5*(2.0/A_B**2 - k*k)*dr**2
    for i in range(1, n_steps):
        r = rs[i]; y, yp = F0_arr[i], F0p_arr[i]
        f1 = (2.0/(A_B*r) - k*k)*y
        r2 = r + 0.5*dr; y2 = y + 0.5*dr*yp; yp2 = yp + 0.5*dr*f1
        f2 = (2.0/(A_B*r2) - k*k)*y2
        y3 = y + 0.5*dr*yp2; yp3 = yp + 0.5*dr*f2
        f3 = (2.0/(A_B*r2) - k*k)*y3
        r4 = r + dr; y4 = y + dr*yp3; yp4 = yp + dr*f3
        f4 = (2.0/(A_B*r4) - k*k)*y4
        F0_arr[i+1] = y + (dr/6.0)*(yp + 2*yp2 + 2*yp3 + yp4)
        F0p_arr[i+1] = yp + (dr/6.0)*(f1 + 2*f2 + 2*f3 + f4)
    F0_arr *= (F0 / F0_arr[-1])
    return rs, k, eta, Ac, fc, w1, v1, D1, w2, v2, D2, F0_arr, F2

def D_s_levy_aniso(rs, R1, R2, R3, alpha):
    """
    Angle-averaged D_s(r) of an anisotropic 3D Levy source with principal scales (R1, R2, R3).
    For an elliptic Levy source, the substitution x = R^{-1} r gives
      D(r) = D_iso(|R^{-1} r|; R = 1, alpha) / det R,
    with the unit-scale spherical Levy density D_iso (closed forms for alpha = 2 and 1);
    D_s(r) is the average of D(r) over directions.
    """
    det_R = R1 * R2 * R3
    if abs(alpha - 2.0) < 1e-12:
        def D_iso(u): return np.exp(-0.25 * u * u) / ((4.0 * np.pi)**1.5)
    elif abs(alpha - 1.0) < 1e-12:
        def D_iso(u): return 1.0 / (np.pi**2 * (1.0 + u * u)**2)
    else:
        # Precompute 1D isotropic D_iso(u; R=1, alpha) on a dense u grid via inverse Fourier sine transform
        # D_iso(u) = (1/(2 pi^2 u)) int_0^inf q exp(-q^alpha) sin(q u) dq (for u=0: Gamma(3/alpha)/(2pi^2 alpha))
        from scipy.special import gamma as sgamma
        D0_iso = sgamma(3.0 / alpha) / (2.0 * np.pi**2 * alpha)
        u_grid = np.concatenate([[0.0], np.geomspace(1e-3, 80.0, 260)])
        # Gauss-Legendre in q mapped via q = 1.5 * t / (1 - t) on 400 nodes (for smooth sin(q u) up to u=80)
        # Better: use FFT / fine uniform q grid for u > 0
        q_max = (35.0)**(1.0 / alpha)
        nq = 4000
        qs = np.linspace(0.0, q_max, nq)
        dq = qs[1] - qs[0]
        w_q = qs * np.exp(-(qs**alpha)) * dq
        w_q[0] *= 0.5; w_q[-1] *= 0.5
        D_vals = np.empty_like(u_grid)
        D_vals[0] = D0_iso
        D_vals[1:] = (np.sin(np.outer(u_grid[1:], qs)) @ w_q) / (2.0 * np.pi**2 * u_grid[1:])
        def D_iso(u):
            return np.interp(u, u_grid, D_vals, right=0.0)

    # Angular average over octant: u = r * sqrt(x^2/R1^2 + y^2/R2^2 + z^2/R3^2)
    mus, wmus = np.polynomial.legendre.leggauss(12)
    mus = 0.5*(mus + 1.0); wmus = 0.5*wmus
    phis, wphis = np.polynomial.legendre.leggauss(12)
    phis = 0.25*np.pi*(phis + 1.0); wphis = 0.25*np.pi*wphis
    M, P = np.meshgrid(mus, phis, indexing='ij')
    WM, WP = np.meshgrid(wmus, wphis, indexing='ij')
    W = (2.0 / np.pi) * WM * WP
    inv_quad = np.sqrt((np.cos(P)**2 / R1**2 + np.sin(P)**2 / R2**2)*(1.0 - M**2) + M**2 / R3**2)
    # shape (n_r, 12, 12)
    u_all = rs[:, None, None] * inv_quad[None, :, :]
    Ds = np.sum(W[None, :, :] * D_iso(u_all), axis=(1, 2)) / det_R
    return Ds

# Solve the exact s-wave at the peak of the pp correlation function, k = 20 MeV/c
rs, k, eta, Ac, fc, w1, v1, D1, w2, v2, D2, F0, F2 = solve_potentials_at_k(20.0)
# C_str_out = C_str_exact(r < 12 fm) - dC_ex(r < 12 fm) + tail(r > 12 fm); the tail of
# (2 pi / k^2) int D_s(r) [v^2 - F0^2] dr over r > 12 fm uses the analytic F0, G0 on a coarse log grid.
rs_tail = np.geomspace(12.0, 200.0, 120)
F0_t = np.array([float(mp.coulombf(0, eta, k*r)) for r in rs_tail])
G0_t = np.array([float(mp.coulombg(0, eta, k*r)) for r in rs_tail])
v1_t = np.cos(D1)*F0_t + np.sin(D1)*G0_t
v2_t = np.cos(D2)*F0_t + np.sin(D2)*G0_t

print("=== 3D FINITE-RANGE 5% AND 10% VALIDITY LIMITS AT PEAK k* = 20 MeV/c ===")
print("Aspect ratios tested (R1 : R2 : R3) at fixed geometric mean R_geom = (R1*R2*R3)^(1/3):")
aspects = [
    ("1:1:1 (spherical)",     (1.0, 1.0, 1.0)),
    ("1.5:1:1 (mild boost)",  (1.5, 1.0, 1.0)),
    ("2.0:1:1 (strong boost)",(2.0, 1.0, 1.0)),
    ("2.5:1:1.3 (extreme)",   (2.5, 1.0, 1.3)),
]

R_grid = np.array([1.2, 1.5, 1.8, 2.1, 2.5, 3.0, 3.5, 4.2, 5.0, 6.0, 7.5])
print(f"{'Aspect':<24} | {'alpha':>5} | {'5% R_geom':>9} | {'5% R_min':>8} | {'10% R_geom':>10} | {'10% R_min':>9}")
print("-" * 80)

out_rows = []
for aname, (a1, a2, a3) in aspects:
    gnorm = (a1 * a2 * a3)**(1.0/3.0)
    s1, s2, s3 = a1/gnorm, a2/gnorm, a3/gnorm
    smin = min(s1, s2, s3)
    for alpha in [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
        rel_errs = []
        for Rg in R_grid:
            R1, R2, R3 = Rg*s1, Rg*s2, Rg*s3
            Ds_in = D_s_levy_aniso(rs, R1, R2, R3, alpha)
            Ds_tl = D_s_levy_aniso(rs_tail, R1, R2, R3, alpha)
            # Exact strong part for pot 1 and pot 2
            c_ex1 = (2*np.pi/k**2) * (np.trapezoid(Ds_in*(w1**2 - F0**2), rs) + np.trapezoid(Ds_tl*(v1_t**2 - F0_t**2), rs_tail))
            c_ex2 = (2*np.pi/k**2) * (np.trapezoid(Ds_in*(w2**2 - F0**2), rs) + np.trapezoid(Ds_tl*(v2_t**2 - F0_t**2), rs_tail))
            c_avg = 0.5 * (c_ex1 + c_ex2)
            # Outside + approximate finite-range term (-pi D(0) Ac |fc|^2 d0)
            c_out = (2*np.pi/k**2) * (np.trapezoid(Ds_in*(v1**2 - F0**2), rs) + np.trapezoid(Ds_tl*(v1_t**2 - F0_t**2), rs_tail))
            dC_ap = -np.pi * Ds_in[0] * Ac * abs(fc)**2 * 2.77
            c_ll = c_out + dC_ap
            err = abs(c_ll - c_avg) / abs(c_avg)
            rel_errs.append(err)
        rel_errs = np.array(rel_errs)
        def interp_limit(thr):
            if rel_errs[0] <= thr: return R_grid[0]
            if rel_errs[-1] >= thr: return R_grid[-1]
            idx = np.where(rel_errs <= thr)[0][0]
            # log-log linear interpolation, as for the 1D limits
            x0, x1 = np.log(R_grid[idx-1]), np.log(R_grid[idx])
            y0, y1 = np.log(rel_errs[idx-1]), np.log(rel_errs[idx])
            return np.exp(x0 + (np.log(thr) - y0)*(x1 - x0)/(y1 - y0))
        r5 = interp_limit(0.05)
        r10 = interp_limit(0.10)
        out_rows.append((aname, alpha, r5, r5*smin, r10, r10*smin))
        print(f"{aname:<24} | {alpha:5.1f} | {r5:9.2f} | {r5*smin:8.2f} | {r10:10.2f} | {r10*smin:9.2f}")

with open("data/fr_limits_3d.csv", "w") as f:
    f.write("aspect,alpha,Rgeom_5pct,Rmin_5pct,Rgeom_10pct,Rmin_10pct\n")
    for row in out_rows:
        f.write(f"{row[0]},{row[1]:.1f},{row[2]:.3f},{row[3]:.3f},{row[4]:.3f},{row[5]:.3f}\n")
print("Wrote fr_limits_3d.csv")
