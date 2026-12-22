"""Checks of the W3/W4 suggestions (B. Pozsgay's note, 13 Dec 2026) and of Eq. (pw) of the PLB draft.
Needs numpy, scipy, mpmath. Run time ~5 min. Results of the 13 Dec 2026 run are in the comments
((5) and (6): 14 Dec 2026).
 (1) W3, Nicholson form vs nested form of the 1D paper: agree to 1e-14 (eta = -0.5 ... 1.7, xi = 0.1 ... 6).
 (2) W4^(l), radial form -8 xi e^{i(sig_l - sig_0)} int j_l(2 xi rho) F_l H0^- vs W4 + int_0^1 P_l' Wt:
     agree to <= 1e-4 for l = 0, 2, 4, eta = 0.3, 1.0, xi = 0.4, 0.8, 1.6, 3.0 (limited by the asymptotic tail here).
 (3) Eq. (pw), interference and |f_c|^2 terms for a Gaussian with PCMS radii (6.05, 3.50, 4.50) fm vs the C++ code
     (decomp_output.txt): within 1e-5 at k = 20 and 40 MeV/c (rerun 22 Dec 2026).
 (4) Eq. (U0): U0 = e^{i sig0} e^{-pi eta/2} e^{i rho} H0^-/(2 i rho), to 1e-25.
Added 14 Dec 2026 (the forms of W4 used by eval_W4_multipole() of pp_fsi_3d.hpp, and the l = 0 identity):
 (5) W4 (l = 0), reflection identity
       W4 = -2 int_0^1 dv cos[eta Lambda(v)]/((1+(xi-1)v)(1+xi v)) - A_c xi^-2 (1+1/xi)^{2 i eta} 2F1(1+i eta, 1+i eta; 2; xi^-2 - i0),
       Lambda(v) = ln[(1+(xi-1)v)/((1-v)(1+xi v))],
     vs L_eta(-xi) - L_eta(xi): agree to <= 2e-13 (eta = 0.0171 ... 1.71, xi = 0.01 ... 30).
 (6) W4^(l), single-integral form int_0^inf ds (1+i/s)^{i eta} d/ds[(A/xi)^{i eta} Pi_l(zeta)], A = s^2 + xi^2,
     zeta = xi + (s^2 + i s)/xi, Pi_l(zeta) = int_-1^1 P_l(mu) (zeta - mu)^{-1-i eta} dmu (three-term recurrence in l),
     vs W4 + int_0^1 P_l' Wt: agree to <= 1e-13 for l = 0, 2, 4, eta = 0.3, 1.0, xi = 0.4, 1.6.
"""
import numpy as np, mpmath as mp
from scipy import integrate, special
from numpy.polynomial.legendre import leggauss, Legendre
mp.mp.dps = 20

# ---------- (1) W3
def htilde(eta, p):
    def f(u):
        pu, p1u = p*u, p*(1-u)
        return np.exp(-eta*(np.arctan(1/pu)+np.arctan(1/p1u)))*np.cos(0.5*eta*np.log(((1-u)**2*(1+pu**2))/(u**2*(1+p1u**2))))
    return integrate.quad(f, 0, 1, limit=400, epsabs=1e-13, epsrel=1e-12, points=[0.5])[0]
def W3_old(eta, xi):
    gam2 = abs(complex(mp.gamma(1-1j*eta)))**2
    return 4/(np.pi*gam2)*integrate.quad(lambda th: np.sin(th)**2*htilde(eta, xi*np.tan(th)), 0, np.pi/2, limit=200, epsabs=1e-12, epsrel=1e-11)[0]
def Q(eta, p):
    return float(mp.e**(2*eta*mp.atan(p))*mp.re(mp.hyp2f1(-1j*eta, 1j*eta, 1, p*p/(1+p*p))))
def W3_new(eta, xi):
    return 2*np.exp(-np.pi*eta)/np.pi*integrate.quad(lambda th: Q(eta, xi*np.tan(th)) if th < np.pi/2 else Q(eta, 1e12), 0, np.pi/2, limit=200, epsabs=1e-12, epsrel=1e-11)[0]

# ---------- (2) W4^(l)
def cquad(f, a, b, **kw):
    return (integrate.quad(lambda x: f(x).real, a, b, limit=400, epsabs=1e-12, epsrel=1e-11, **kw)[0]
            + 1j*integrate.quad(lambda x: f(x).imag, a, b, limit=400, epsabs=1e-12, epsrel=1e-11, **kw)[0])
def L_eta(eta, c):
    ie = 1j*eta
    f = lambda t: -1j*np.exp(t)*(1+1j/np.exp(t))**ie*(c-1j*np.exp(t))**(-1+ie)*(c+1-1j*np.exp(t))**(-1-ie)
    return cquad(f, -40, 30, points=sorted({np.log(abs(c)), np.log(abs(c+1)), 0.0}))
def W4(eta, xi): return L_eta(eta, -xi) - L_eta(eta, xi)
def M_eta(eta, xi, mu):
    ie = 1j*eta; D = xi*xi - xi*mu
    def f(t):
        s = np.exp(t); den = s*s + 1j*s + D
        return s*(1+1j/s)**ie*(s*s+xi*xi)**ie*den**(-ie)*(2*s/(s*s+xi*xi) - (2*s+1j)/den)
    return cquad(f, -45, 30, points=sorted({np.log(abs(D)) if abs(D) > 1e-300 else -30.0, np.log(xi), 0.0}))
def W4l_fourier(eta, xi, l):
    if l == 0: return W4(eta, xi)
    dP = Legendre.basis(l).deriv()
    return W4(eta, xi) + cquad(lambda mu: dP(mu)*(M_eta(eta, xi, -mu) - M_eta(eta, xi, mu)), 0.0, 1.0, points=[xi] if xi < 1 else None)
def W4l_radial(eta, xis, ells, R=600.0, rho0=0.5):
    sig = {l: float(mp.arg(mp.gamma(l+1+1j*eta))) for l in set(ells) | {0}}
    Ls = sorted(set(ells) | {0})
    tx, tw = leggauss(64); t = 0.5*(tx+1); rr = rho0*t*t; wr = 0.5*tw*2*rho0*t
    F = {l: np.array([float(mp.coulombf(l, eta, r)) for r in rr]) for l in Ls}
    G0 = np.array([float(mp.coulombg(0, eta, r)) for r in rr])
    small = {(xi, l): np.sum(wr*special.spherical_jn(l, 2*xi*rr)*F[l]*(G0-1j*F[0])) for xi in xis for l in ells}
    y0 = []
    for l in Ls: y0 += [float(mp.coulombf(l, eta, rho0)), float(mp.diff(lambda x: mp.coulombf(l, eta, x), rho0))]
    y0 += [float(mp.coulombg(0, eta, rho0)), float(mp.diff(lambda x: mp.coulombg(0, eta, x), rho0))]
    pairs = [(xi, l) for xi in xis for l in ells]; y0 += [0.0]*(2*len(pairs))
    idx = {l: 2*i for i, l in enumerate(Ls)}; gi = 2*len(Ls)
    def rhs(r, y):
        dy = np.empty_like(y)
        for l in Ls: k = idx[l]; dy[k] = y[k+1]; dy[k+1] = -(1-2*eta/r-l*(l+1)/r**2)*y[k]
        dy[gi] = y[gi+1]; dy[gi+1] = -(1-2*eta/r)*y[gi]
        for p, (xi, l) in enumerate(pairs):
            jl = special.spherical_jn(l, 2*xi*r)
            dy[gi+2+2*p] = jl*y[idx[l]]*y[gi]; dy[gi+3+2*p] = -jl*y[idx[l]]*y[idx[0]]
        return dy
    yR = integrate.solve_ivp(rhs, (rho0, R), np.array(y0), method='DOP853', rtol=1e-11, atol=1e-13).y[:, -1]
    def T(om, beta):   # int_R^inf e^{i om rho} rho^{i beta - 1} d rho (Abel limit)
        s = mp.mpc(0, -om); a = mp.mpc(0, beta)
        return complex(mp.power(s, -a)*mp.gammainc(a, s*R)) if beta != 0 else complex(mp.e1(s*R))
    out = {}
    for p, (xi, l) in enumerate(pairs):
        dl = sig[l]-sig[0]-l*np.pi/2; c = sig[l]+sig[0]-l*np.pi/2; h = l*np.pi/2; k2 = complex(mp.power(2, 2j*eta))
        tail = -(1/(8*xi))*(np.exp(1j*(dl-h))*T(2*xi, 0) - np.exp(1j*(dl+h))*T(-2*xi, 0)
                            - np.exp(-1j*(c+h))*k2*T(2*xi-2, 2*eta) + np.exp(-1j*(c-h))*k2*T(-2*xi-2, 2*eta))
        out[(xi, l)] = -8*xi*np.exp(1j*(sig[l]-sig[0]))*(small[(xi, l)] + yR[gi+2+2*p] + 1j*yR[gi+3+2*p] + tail)
    return out


# ---------- (5) W4 (l = 0): reflection identity (one real integral over [0, 1] and one 2F1)
def W4_reflection(eta, xi):
    def f(t):                                   # v = 1 - e^-t
        v = -np.expm1(-t); a = 1+(xi-1)*v; b = 1+xi*v
        return 2*np.exp(-t)*np.cos(eta*(np.log(a/b)+t))/(a*b)
    pts = sorted({min(40.0, max(1e-9, x)) for x in (1/xi, 1.0, abs(np.log(xi))+1.0)})
    I = integrate.quad(f, 0, 60, limit=800, epsabs=1e-13, epsrel=1e-12, points=pts)[0]
    Ac = 2*np.pi*eta/np.expm1(2*np.pi*eta)
    z = mp.mpc(1/xi**2, -mp.mpf(10)**(-25))     # xi^-2 - i0 (the cut matters for xi < 1)
    return -I - Ac/xi**2*complex(mp.power(1+1/mp.mpf(xi), 2j*eta)*mp.hyp2f1(1+1j*eta, 1+1j*eta, 2, z))

# ---------- (6) W4^(l): single-integral form (the forward recurrence in l loses ~|2 zeta|^(2l) here: 200 digits)
def W4l_single(eta, xi, lmax, dps=200):
    gx, gw = leggauss(12)
    edges = np.sort(np.unique(np.concatenate([np.arange(-34.0, 18.01, 0.75), [np.log(xi), 0.5*np.log(xi), 0.0]])))
    out = {l: mp.mpc(0) for l in range(0, lmax+1, 2)}
    with mp.workdps(dps):
        ie = mp.mpc(0, eta); x = mp.mpf(xi)
        for a, b in zip(edges[:-1], edges[1:]):
            for u, w in zip(gx, gw):
                s = mp.exp(mp.mpf(0.5*(b-a)*u + 0.5*(b+a))); A = s*s + x*x
                zeta = x + (s*s + 1j*s)/x; dzeta = (2*s + 1j)/x
                Pi = [((zeta-1)**(-ie) - (zeta+1)**(-ie))/ie]
                Pi.append(zeta*Pi[0] - ((zeta+1)**(1-ie) - (zeta-1)**(1-ie))/(1-ie))
                for l in range(1, lmax):
                    Pi.append(((2*l+1)*zeta*Pi[l] - (l+ie)*Pi[l-1])/(l+1-ie))
                dPi = [-(zeta-1)**(-1-ie) + (zeta+1)**(-1-ie)]
                dPi += [((l-ie)*zeta*Pi[l] - (l+ie)*Pi[l-1])/(zeta*zeta-1) for l in range(1, lmax+1)]
                pref = (1+1j/s)**ie*(A/x)**ie*s*(0.5*(b-a)*w)      # t = ln s
                for l in out:
                    out[l] += pref*(ie*(2*s/A)*Pi[l] + dPi[l]*dzeta)
    return {l: complex(v) for l, v in out.items()}

if __name__ == "__main__":
    for eta in [0.3, 1.0, -0.5]:
        for xi in [0.1, 0.9, 2.0]:
            print(f"W3 eta={eta} xi={xi}: nested {W3_old(eta, xi):.12f}  Nicholson {W3_new(eta, xi):.12f}")
    for eta in [0.0171, 0.3, 1.0, 1.71]:
        for xi in [0.01, 0.4, 0.999, 1.6, 30.0]:
            a = W4(eta, xi); b = W4_reflection(eta, xi)
            print(f"W4 eta={eta} xi={xi}: L(-xi)-L(xi) {a:.12f}  reflection {b:.12f}  |diff| {abs(a-b):.1e}")
    for eta in [0.3, 1.0]:
        rad = W4l_radial(eta, [0.4, 1.6], [0, 2, 4])
        for xi in [0.4, 1.6]:
            sgl = W4l_single(eta, xi, 4)
            for l in [0, 2, 4]:
                a = W4l_fourier(eta, xi, l); b = rad[(xi, l)]; c = sgl[l]
                print(f"W4^({l}) eta={eta} xi={xi}: Fourier {a:.7f}  radial {b:.7f}  |diff| {abs(a-b):.1e}"
                      f"  single-integral {c:.12f}  |diff| {abs(a-c):.1e}")

# ---------- (3) Eq. (pw) vs the C++ code (decomp_output.txt), Gaussian source with PCMS radii (6.05, 3.50, 4.50) fm
def check_pw():
    HBARC = 197.3269804; M_P = 938.27208816; AEM = 1/137.035999084; aB = 2*HBARC/(AEM*M_P); f0, d0 = 7.82, 2.77
    Rp = np.array([6.05, 3.50, 4.50])
    D = lambda x, y, z: np.exp(-0.25*((x/Rp[0])**2+(y/Rp[1])**2+(z/Rp[2])**2))/((4*np.pi)**1.5*Rp.prod())
    mux, muw = leggauss(96); phx = np.linspace(0, 2*np.pi, 128, endpoint=False); s = np.sqrt(1-mux**2)
    def D_ell(r, axis):
        c = [0, 0, 0]; o = [i for i in range(3) if i != axis]
        c[axis] = r*mux[:, None]; c[o[0]] = r*s[:, None]*np.cos(phx)[None, :]; c[o[1]] = r*s[:, None]*np.sin(phx)[None, :]
        Dbar = D(*c).mean(axis=1)
        return np.array([(2*l+1)/2*np.sum(muw*special.eval_legendre(l, mux)*Dbar) for l in range(0, 11, 2)])
    rx, rw = leggauss(160); rr = 35.0*(rx+1); wr = 35.0*rw
    for kM in [20, 40]:
        k = kM/HBARC; eta = 1/(k*aB); Ac = 2*np.pi*eta/(np.exp(2*np.pi*eta)-1)
        fc = 1/(1/f0 + 0.5*d0*k*k - (2/aB)*(float(mp.re(mp.digamma(1+1j*eta)))-np.log(eta)) - 1j*k*Ac)
        ells = list(range(0, 11, 2)); sig = {l: float(mp.arg(mp.gamma(l+1+1j*eta))) for l in ells}
        Fl = {l: np.array([float(mp.coulombf(l, eta, k*r)) for r in rr]) for l in ells}
        Hm = np.array([float(mp.coulombg(0, eta, k*r)) for r in rr]) - 1j*Fl[0]
        for ax, name in enumerate(['out', 'side', 'long']):
            Dl = np.array([D_ell(r, ax) for r in rr])
            interf = sum((4*np.pi*Ac/k)*(-1)**(l//2)*np.sum(wr*Dl[:, j]*Fl[l]*np.real(np.exp(1j*(sig[l]-sig[0]))*np.conj(fc)*Hm)) for j, l in enumerate(ells))
            strong2 = 2*np.pi*Ac**2*abs(fc)**2*np.sum(wr*Dl[:, 0]*np.abs(Hm)**2)
            print(f"k={kM} {name}: interference {interf:+.5f}, |f_c|^2 term {strong2:.5f}")

# ---------- (4) Eq. (U0)
def check_U0():
    for eta in [0.1, 0.8, 1.7]:
        for rho in [0.3, 2.0, 9.0]:
            U0 = mp.hyperu(1-1j*eta, 2, 2j*rho); Hm = mp.coulombg(0, eta, rho) - 1j*mp.coulombf(0, eta, rho)
            rhs = mp.e**(1j*mp.arg(mp.gamma(1+1j*eta)))*mp.e**(-mp.pi*eta/2)*mp.e**(1j*rho)*Hm/(2j*rho)
            print(f"U0 eta={eta} rho={rho}: rel. diff {float(abs(U0-rhs)/abs(U0)):.1e}")

if __name__ == "__main__":
    check_pw(); check_U0()
