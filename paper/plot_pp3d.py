import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import os
import matplotlib.pyplot as plt
os.makedirs("figures", exist_ok=True)

FIG_DIR = "figures"
DATA_DIR = "data"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "legend.frameon": False,
    "figure.dpi": 180,
})

# =============================================================================
# FIG 1: 1D slices along q_out, q_side, q_long for alpha = 1.2, 1.6, 2.0
# =============================================================================
slices = {}
with open(f"{DATA_DIR}/slices_alpha.csv") as f:
    for r in csv.DictReader(f):
        key = (float(r["alpha"]), r["mode"])
        slices.setdefault(key, []).append((float(r["q_mev"]), float(r["C_out"]), float(r["C_side"]), float(r["C_long"])))
for k in slices:
    slices[k] = np.array(slices[k])

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
colors = {1.2: "#3b0f70", 1.6: "#21918c", 2.0: "#5ec962"}
styles = {1.2: "-", 1.6: "-.", 2.0: "--"}
xlabels = [r"$q_{\mathrm{out}}$ [MeV/$c$]", r"$q_{\mathrm{side}}$ [MeV/$c$]", r"$q_{\mathrm{long}}$ [MeV/$c$]"]
panel_tags = ["a", "b", "c"]

for iax, ax in enumerate(axes):
    ax.axhline(1.0, color="#cccccc", lw=0.9, zorder=0)
    for alpha in [1.2, 1.6, 2.0]:
        arr = slices[(alpha, "full")]
        ax.plot(arr[:, 0], arr[:, iax + 1], color=colors[alpha], ls=styles[alpha], lw=1.9,
                label=rf"$\alpha = {alpha:.1f}$")
    arr_c = slices[(1.6, "coul_only")]
    ax.plot(arr_c[:, 0], arr_c[:, iax + 1], color="#666666", ls=":", lw=1.4,
            label=r"Coulomb + QS ($\alpha=1.6$)")
    ax.set_xlabel(xlabels[iax])
    ax.set_xlim(0, 200)
    ax.set_ylim(0.50, 1.48)
    ax.text(-0.10, 1.04, panel_tags[iax], transform=ax.transAxes, fontsize=12, fontweight="bold")

axes[0].set_ylabel(r"$C_{pp}(\mathbf{q})$")
axes[0].legend(loc="lower right", fontsize=8.5)
fig.suptitle(r"$pp$ 3D Lévy slices: $R_{\mathrm{out}}=4.5,\; R_{\mathrm{side}}=3.5,\; R_{\mathrm{long}}=4.0$ fm, $\beta_T=0.70,\; \lambda=0.7$", fontsize=10, y=1.03)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/pp3d_slices_alpha.png", bbox_inches="tight")
fig.savefig(f"{FIG_DIR}/pp3d_slices_alpha.pdf", bbox_inches="tight")
plt.close(fig)

# =============================================================================
# FIG 2: Full 3D vs Spherical-FSI Approximations (slices + beta_T scan)
# =============================================================================
ap_slices = {}
with open(f"{DATA_DIR}/approx_slices.csv") as f:
    for r in csv.DictReader(f):
        ap_slices.setdefault(r["axis"], []).append([
            float(r["q_mev"]), float(r["C_full"]), float(r["C_sphRMS"]),
            float(r["C_sphRMS_hyb"]), float(r["C_sphGeom_hyb"]), float(r["C_l0_hyb"])
        ])
for k in ap_slices:
    ap_slices[k] = np.array(ap_slices[k])

bscan = []
with open(f"{DATA_DIR}/approx_beta_scan.csv") as f:
    for r in csv.DictReader(f):
        bscan.append([float(r[c]) for c in ["beta_T","rms_A","max_A","rms_B_rms","max_B_rms","rms_B_geom","max_B_geom","rms_l0","max_l0"]])
bscan = np.array(bscan)

fig = plt.figure(figsize=(12.4, 4.6))
gs = fig.add_gridspec(2, 4, height_ratios=[2.3, 1.0], hspace=0.10, wspace=0.28)

for iax, (aname, xlab, tag) in enumerate([("out", r"$q_{\mathrm{out}}$ [MeV/$c$]", "a"),
                                           ("side", r"$q_{\mathrm{side}}$ [MeV/$c$]", "b"),
                                           ("long", r"$q_{\mathrm{long}}$ [MeV/$c$]", "c")]):
    ax = fig.add_subplot(gs[0, iax])
    axr = fig.add_subplot(gs[1, iax], sharex=ax)
    arr = ap_slices[aname]
    q, cf, cA, cBr, cBg, c0 = arr[:,0], arr[:,1], arr[:,2], arr[:,3], arr[:,4], arr[:,5]

    ax.axhline(1.0, color="#cccccc", lw=0.8)
    ax.plot(q, cf, color="#1f4e99", lw=2.1, label="Full 3D")
    ax.plot(q, cBr, color="#d95f02", ls="--", lw=1.6, label=r"Sph. $R_{\mathrm{RMS}}$ + 3D $f(2\mathbf{k})$")
    ax.plot(q, c0, color="#1b9e77", ls="-.", lw=1.5, label=r"$\ell=0$ FSI + 3D $f(2\mathbf{k})$")
    ax.set_ylim(0.55, 1.42)
    ax.set_xlim(0, 180)
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.text(-0.14, 1.04, tag, transform=ax.transAxes, fontsize=11, fontweight="bold")
    if iax == 0:
        ax.set_ylabel(r"$C_{pp}(\mathbf{q})$")
        ax.legend(loc="lower right", fontsize=7.5)

    axr.axhline(0.0, color="#aaaaaa", lw=0.8)
    axr.plot(q, 100*(cBr - cf)/cf, color="#d95f02", ls="--", lw=1.5)
    axr.plot(q, 100*(c0 - cf)/cf, color="#1b9e77", ls="-.", lw=1.4)
    axr.set_xlabel(xlab)
    axr.set_ylim(-6.5, 6.5)
    if iax == 0:
        axr.set_ylabel("Rel. err [%]")

# Panel d: beta_T scan of max and RMS relative error
axd = fig.add_subplot(gs[:, 3])
bt = bscan[:, 0]
axd.plot(bt, 100*bscan[:, 4], "o-", color="#d95f02", lw=1.8, ms=4, label=r"Max: Sph. $R_{\mathrm{RMS}}$ + 3D $f$")
axd.plot(bt, 100*bscan[:, 6], "s--", color="#7570b3", lw=1.6, ms=4, label=r"Max: Sph. $R_{\mathrm{geom}}$ + 3D $f$")
axd.plot(bt, 100*bscan[:, 8], "^-.", color="#1b9e77", lw=1.6, ms=4, label=r"Max: $\ell=0$ FSI + 3D $f$")
axd.plot(bt, 100*bscan[:, 3], "o:", color="#d95f02", lw=1.2, ms=3, alpha=0.7, label=r"RMS: Sph. $R_{\mathrm{RMS}}$ + 3D $f$")
axd.plot(bt, 100*bscan[:, 7], "^:", color="#1b9e77", lw=1.2, ms=3, alpha=0.7, label=r"RMS: $\ell=0$ FSI + 3D $f$")
axd.set_xlabel(r"Pair transverse velocity $\beta_T$")
axd.set_ylabel(r"Relative error vs. full 3D [%]")
axd.set_xlim(0.0, 0.92)
axd.set_ylim(0.0, 12.0)
axd.text(-0.18, 1.02, "d", transform=axd.transAxes, fontsize=11, fontweight="bold")
axd.legend(loc="upper left", fontsize=7.2)
axd.grid(alpha=0.25)

fig.suptitle(r"Full 3D vs. spherical-FSI approximations ($R=(4.5,3.5,4.0)$ fm, $\alpha=1.4$, $\beta_T=0.75$ in a–c, $\lambda=0.7$)", fontsize=10, y=1.02)
fig.savefig(f"{FIG_DIR}/pp3d_approx_comparison.png", bbox_inches="tight")
fig.savefig(f"{FIG_DIR}/pp3d_approx_comparison.pdf", bbox_inches="tight")
plt.close(fig)

# =============================================================================
# FIG 3: 2D cross-term maps (q_out, q_long) and (q_out, q_side)
# =============================================================================
planes = {"out_long": [], "out_side": []}
with open(f"{DATA_DIR}/crossterm_2d.csv") as f:
    for r in csv.DictReader(f):
        planes[r["plane"]].append((float(r["q1"]), float(r["q2"]), float(r["C_diag"]), float(r["C_cross"]), float(r["diff"])))

fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2))
for row_i, (pname, ylbl, tag1, tag2, subtitle) in enumerate([
    ("out_long", r"$q_{\mathrm{long}}$ [MeV/$c$]", "a", "b", r"$(q_{\mathrm{out}}, q_{\mathrm{long}})$, $R_{\mathrm{ol}}^2 = -6$ fm$^2$"),
    ("out_side", r"$q_{\mathrm{side}}$ [MeV/$c$]", "c", "d", r"$(q_{\mathrm{out}}, q_{\mathrm{side}})$, $R_{\mathrm{os}}^2 = +4$ fm$^2$"),
]):
    arr = np.array(planes[pname])
    N = int(round(np.sqrt(len(arr))))
    q1 = arr[:,0].reshape(N, N)
    q2 = arr[:,1].reshape(N, N)
    Cc = arr[:,3].reshape(N, N)
    Df = arr[:,4].reshape(N, N)

    ax1 = axes[row_i, 0]
    im1 = ax1.pcolormesh(q1, q2, Cc, shading="auto", cmap="viridis", vmin=0.80, vmax=1.28)
    ax1.contour(q1, q2, Cc, levels=[0.95, 1.05, 1.15, 1.22], colors="white", linewidths=0.7, alpha=0.8)
    ax1.set_xlabel(r"$q_{\mathrm{out}}$ [MeV/$c$]")
    ax1.set_ylabel(ylbl)
    ax1.set_aspect("equal")
    ax1.set_title(rf"$C_{{\mathrm{{cross}}}}$: {subtitle}", fontsize=9.5)
    ax1.text(-0.14, 1.04, tag1, transform=ax1.transAxes, fontsize=11, fontweight="bold")
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.set_label(r"$C_{pp}$")

    ax2 = axes[row_i, 1]
    vmax = np.nanmax(np.abs(Df))
    im2 = ax2.pcolormesh(q1, q2, Df, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax2.set_xlabel(r"$q_{\mathrm{out}}$ [MeV/$c$]")
    ax2.set_ylabel(ylbl)
    ax2.set_aspect("equal")
    ax2.set_title(r"$C_{\mathrm{cross}} - C_{\mathrm{diag}}$", fontsize=9.5)
    ax2.text(-0.14, 1.04, tag2, transform=ax2.transAxes, fontsize=11, fontweight="bold")
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.set_label(r"$\Delta C_{pp}$")

fig.tight_layout()
fig.savefig(f"{FIG_DIR}/pp3d_crossterms_2d.png", bbox_inches="tight")
fig.savefig(f"{FIG_DIR}/pp3d_crossterms_2d.pdf", bbox_inches="tight")
plt.close(fig)

# =============================================================================
# FIG 4: Exact 3D finite-range validity limits vs alpha and aspect ratio
# =============================================================================
fr_data = {}
with open(f"{DATA_DIR}/fr_limits_3d.csv") as f:
    for r in csv.DictReader(f):
        fr_data.setdefault(r["aspect"], []).append((
            float(r["alpha"]), float(r["Rgeom_5pct"]), float(r["Rmin_5pct"]),
            float(r["Rgeom_10pct"]), float(r["Rmin_10pct"])
        ))
for k in fr_data:
    fr_data[k] = np.array(fr_data[k])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
cols = ["#1f4e99", "#21918c", "#d95f02", "#7a0177"]
mkrs = ["o", "s", "^", "D"]
for (aname, arr), col, mk in zip(fr_data.items(), cols, mkrs):
    ax1.plot(arr[:,0], arr[:,1], f"{mk}-", color=col, lw=1.8, ms=5, label=aname)
    ax2.plot(arr[:,0], arr[:,3], f"{mk}--", color=col, lw=1.8, ms=5, label=aname)

for ax, pct, tag in [(ax1, "5%", "a"), (ax2, "10%", "b")]:
    ax.set_xlabel(r"Lévy index $\alpha$")
    ax.set_ylabel(r"Minimum $R_{\mathrm{geom}} = (\det \mathbf{R}_{\mathrm{PCMS}})^{1/3}$ [fm]")
    ax.set_title(f"{pct} finite-range accuracy limit at peak ($k^*=20$ MeV/$c$)", fontsize=9.5)
    ax.set_xlim(0.95, 2.05)
    ax.set_ylim(1.0, 5.2)
    ax.grid(alpha=0.25)
    ax.text(-0.12, 1.04, tag, transform=ax.transAxes, fontsize=11, fontweight="bold")

ax1.legend(loc="upper right", fontsize=8.2)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/pp3d_fr_limits.png", bbox_inches="tight")
fig.savefig(f"{FIG_DIR}/pp3d_fr_limits.pdf", bbox_inches="tight")
plt.close(fig)
print("Generated all 4 figures successfully!")
