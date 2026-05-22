"""
=============================================================================
Physics Immersion 2026 — Cosmic Ray Position Distribution Simulator
=============================================================================
Scintillator: 5 x 5 x 25 cm³  (x, y, z centred at 0)
Two PSPMTs (one per end), each split into 4 quadrants:

    Face-on quadrant layout:
        B(-x,+y) | A(+x,+y)
        ----------+----------
        C(-x,-y) | D(+x,-y)

Attenuation:
    I_L(z) = I₀ · exp(-(z + LZ/2) / λ)
    I_R(z) = I₀ · exp(-(LZ/2 - z) / λ)

Anger-logic:
    Δx = [(A+D)−(B+C)] / Σ  →  x = Δx·(LX/2)
    Δy = [(A+B)−(C+D)] / Σ  →  y = Δy·(LY/2)
    z  = −(λ/2)·ln(Q_L / Q_R)
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.special import erf

LX, LY, LZ = 5.0, 5.0, 25.0
ATTN_LENGTH = 15.0
PMT_SIGMA   = 0.05
LIGHT_YIELD = 5000
SIGMA_LIGHT = 2.0
N_MUONS     = 50_000
RNG_SEED    = 50


# ============================================================================
# Hit sampling
# ============================================================================

def sample_uniform_hits(n, rng):
    return (rng.uniform(-LX/2, LX/2, n),
            rng.uniform(-LY/2, LY/2, n),
            rng.uniform(-LZ/2, LZ/2, n))


def sample_nonuniform_hits(n, rng):
    x_hits, y_hits, z_hits = [], [], []
    SIGMA_BEAM = 1.5
    generated  = 0
    while generated < n:
        batch     = min(10 * n, 500_000)
        theta_try = rng.uniform(0, np.pi / 2, batch)
        keep      = rng.uniform(0, 1, batch) < np.cos(theta_try) ** 2
        theta     = theta_try[keep]
        phi       = rng.uniform(0, 2 * np.pi, len(theta))
        x0 = rng.normal(0, SIGMA_BEAM, len(theta))
        y0 = np.full(len(theta), LY / 2)
        z0 = rng.normal(0, SIGMA_BEAM, len(theta))
        dx =  np.sin(theta) * np.cos(phi)
        dy = -np.cos(theta)
        dz =  np.sin(theta) * np.sin(phi)
        t_min = np.full(len(theta), -1e9)
        t_max = np.full(len(theta),  1e9)
        for pos0, d, lo, hi in [(x0,dx,-LX/2,LX/2),
                                  (y0,dy,-LY/2,LY/2),
                                  (z0,dz,-LZ/2,LZ/2)]:
            with np.errstate(divide='ignore', invalid='ignore'):
                t1 = np.where(np.abs(d)>1e-12,(lo-pos0)/d, 1e9)
                t2 = np.where(np.abs(d)>1e-12,(hi-pos0)/d,-1e9)
            t_min = np.maximum(t_min, np.minimum(t1,t2))
            t_max = np.minimum(t_max, np.maximum(t1,t2))
        valid = t_max > t_min + 1e-6
        t_mid = 0.5*(t_min[valid]+t_max[valid])
        x_hits.append(x0[valid]+t_mid*dx[valid])
        y_hits.append(y0[valid]+t_mid*dy[valid])
        z_hits.append(z0[valid]+t_mid*dz[valid])
        generated += valid.sum()
    return (np.concatenate(x_hits)[:n],
            np.concatenate(y_hits)[:n],
            np.concatenate(z_hits)[:n])


# ============================================================================
# Physics models
# ============================================================================

def attenuated_light(z, side):
    dist = (z + LZ/2) if side == 'left' else (LZ/2 - z)
    return LIGHT_YIELD * np.exp(-dist / ATTN_LENGTH)


def quadrant_fractions(x, y):
    s        = SIGMA_LIGHT * np.sqrt(2)
    fx_right = 0.5*(1+erf(x/s));  fx_left = 1.0-fx_right
    fy_top   = 0.5*(1+erf(y/s));  fy_bot  = 1.0-fy_top
    return fx_right*fy_top, fx_left*fy_top, fx_left*fy_bot, fx_right*fy_bot


def pspmt_signals(x, y, z, rng):
    fA,fB,fC,fD = quadrant_fractions(x, y)
    I_L = attenuated_light(z, 'left')
    I_R = attenuated_light(z, 'right')
    def noisy(I, f): return np.maximum(I*f*rng.normal(1,PMT_SIGMA,len(I)), 1e-9)
    LA,LB,LC,LD = noisy(I_L,fA),noisy(I_L,fB),noisy(I_L,fC),noisy(I_L,fD)
    RA,RB,RC,RD = noisy(I_R,fA),noisy(I_R,fB),noisy(I_R,fC),noisy(I_R,fD)
    Q_L = LA+LB+LC+LD
    Q_R = RA+RB+RC+RD
    dx_L = ((LA+LD)-(LB+LC))/Q_L;  dy_L = ((LA+LB)-(LC+LD))/Q_L
    dx_R = ((RA+RD)-(RB+RC))/Q_R;  dy_R = ((RA+RB)-(RC+RD))/Q_R
    x_reco = 0.5*(dx_L+dx_R)*(LX/2)
    y_reco = 0.5*(dy_L+dy_R)*(LY/2)
    eps    = 1e-9
    z_reco = -(ATTN_LENGTH/2.0)*np.log((Q_L+eps)/(Q_R+eps))
    return (dict(LA=LA,LB=LB,LC=LC,LD=LD,RA=RA,RB=RB,RC=RC,RD=RD),
            x_reco, y_reco, z_reco)


# ============================================================================
# Run
# ============================================================================

def run_simulation():
    rng = np.random.default_rng(RNG_SEED)
    print("Uniform hits ...")
    xu,yu,zu = sample_uniform_hits(N_MUONS, rng)
    print("Non-uniform hits ...")
    xn,yn,zn = sample_nonuniform_hits(N_MUONS, rng)
    print("PSPMT signals ...")
    sig_u,xr_u,yr_u,zr_u = pspmt_signals(xu,yu,zu, rng)
    sig_n,xr_n,yr_n,zr_n = pspmt_signals(xn,yn,zn, rng)
    return dict(xu=xu,yu=yu,zu=zu,xr_u=xr_u,yr_u=yr_u,zr_u=zr_u,sig_u=sig_u,
                xn=xn,yn=yn,zn=zn,xr_n=xr_n,yr_n=yr_n,zr_n=zr_n,sig_n=sig_n)


# ============================================================================
# Style
# ============================================================================

PALETTE = {
    "bg":"#0d1117","panel":"#161b22","uniform":"#58a6ff","nonunif":"#f78166",
    "green":"#3fb950","grid":"#21262d","text":"#e6edf3","subtext":"#8b949e",
}
QUAD_COLORS = {"A":"#f0c040","B":"#58a6ff","C":"#f78166","D":"#3fb950"}

def style_ax(ax):
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["subtext"], labelsize=9)
    for sp in ax.spines.values(): sp.set_edgecolor(PALETTE["grid"])
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    ax.grid(color=PALETTE["grid"], linewidth=0.5, linestyle="--", alpha=0.7)

def tag(ax, txt):
    ax.text(0.02, 0.96, txt, transform=ax.transAxes, fontsize=8,
            color="white", fontweight="bold", va="top",
            bbox=dict(facecolor="black", alpha=0.4, edgecolor="none"))


# ============================================================================
# Plot 1 — z distributions
# ============================================================================

def plot_distributions(d):
    fig = plt.figure(figsize=(16, 10), facecolor=PALETTE["bg"])
    fig.suptitle("Physics Immersion 2026 — Cosmic Ray Position Distributions\n"
                 "5 × 5 × 25 cm³ Plastic Scintillator",
                 color=PALETTE["text"], fontsize=15, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32,
                           left=0.07, right=0.97, top=0.91, bottom=0.08)
    z_edges = np.linspace(-LZ/2, LZ/2, 51)

    # Row 0 — 1D z histograms
    for col, (key_t, key_r, color, title) in enumerate([
        ('zu','zr_u', PALETTE["uniform"],  "1D — Uniform distribution"),
        ('zn','zr_n', PALETTE["nonunif"], "1D — Non-uniform (cos²θ + Gaussian beam)"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        ax.hist(d[key_t], bins=z_edges, color=color, alpha=0.85,
                label="True", histtype="stepfilled")
        ax.hist(d[key_r], bins=z_edges, color="white", alpha=0.55,
                label="Reco", histtype="step", linewidth=1.5)
        ax.axvline(0, color="white", lw=0.8, linestyle="--", alpha=0.4)
        ax.set(xlabel="z (cm)", ylabel="Counts", title=title)
        ax.set_xlim(-LZ/2, LZ/2)
        ax.legend(fontsize=8, facecolor=PALETTE["panel"],
                  labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
        style_ax(ax)

    # Row 1 — Reco vs True scatter
    for col, (key_t, key_r, color, title) in enumerate([
        ('zu','zr_u', PALETTE["uniform"],  "Reco vs True z — Uniform"),
        ('zn','zr_n', PALETTE["nonunif"], "Reco vs True z — Non-uniform"),
    ]):
        ax = fig.add_subplot(gs[1, col])
        ax.scatter(d[key_t][:3000], d[key_r][:3000],
                   s=2, alpha=0.3, color=color, rasterized=True)
        ax.plot([-LZ/2, LZ/2], [-LZ/2, LZ/2],
                color="white", lw=1.5, linestyle="--", label="Ideal")
        ax.set_xlim(-LZ/2, LZ/2); ax.set_ylim(-LZ/2, LZ/2)
        ax.axhline(0, color="white", lw=0.5, alpha=0.3)
        ax.axvline(0, color="white", lw=0.5, alpha=0.3)
        ax.set(xlabel="True z (cm)", ylabel="Reco z (cm)", title=title)
        ax.legend(fontsize=8, facecolor=PALETTE["panel"],
                  labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
        style_ax(ax)

    fig.text(0.97, 0.01, "Figure 1", ha="right", va="bottom",
             fontsize=10, color=PALETTE["subtext"],
             fontstyle="italic")
    plt.savefig("plot1_distributions.png", dpi=150,
                bbox_inches="tight", facecolor=PALETTE["bg"])
    print("Saved → plot1_distributions.png")


# ============================================================================
# Plot 2 — PSPMT quadrant signals + x/y/z reconstruction histograms
# ============================================================================

def plot_pspmt(d, mode='nonunif'):
    label  = "Non-uniform" if mode == 'nonunif' else "Uniform"
    color  = PALETTE["nonunif"] if mode == 'nonunif' else PALETTE["uniform"]
    sig    = d['sig_n']  if mode == 'nonunif' else d['sig_u']
    x_true = d['xn']     if mode == 'nonunif' else d['xu']
    y_true = d['yn']     if mode == 'nonunif' else d['yu']
    z_true = d['zn']     if mode == 'nonunif' else d['zu']
    x_reco = d['xr_n']   if mode == 'nonunif' else d['xr_u']
    y_reco = d['yr_n']   if mode == 'nonunif' else d['yr_u']
    z_reco = d['zr_n']   if mode == 'nonunif' else d['zr_u']

    fig = plt.figure(figsize=(20, 16), facecolor=PALETTE["bg"])
    fig.suptitle(
        f"Physics Immersion 2026 — 4-Quadrant PSPMT Signals & Reconstruction  [{label}]\n"
        r"Layout: B(−x,+y) | A(+x,+y) / C(−x,−y) | D(+x,−y)"
        "     "
        r"Δx=[(A+D)−(B+C)]/Σ   Δy=[(A+B)−(C+D)]/Σ   z=−(λ/2)·ln(Q_L/Q_R)",
        color=PALETTE["text"], fontsize=11, fontweight="bold", y=0.99)

    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.38,
                           left=0.06, right=0.97, top=0.93, bottom=0.06)

    all_quad = np.concatenate([sig[k] for k in ['LA','LB','LC','LD','RA','RB','RC','RD']])
    q_half   = np.percentile(all_quad, 98)
    q_edges  = np.linspace(-q_half, q_half, 61)

    # Rows 0 & 1 — quadrant signal histograms
    for row, (side, keys) in enumerate([('Left',  ['LA','LB','LC','LD']),
                                         ('Right', ['RA','RB','RC','RD'])]):
        for col, qkey in enumerate(keys):
            qname = qkey[1]
            ax    = fig.add_subplot(gs[row, col])
            vals  = sig[qkey] - np.mean(sig[qkey])
            ax.hist(vals, bins=q_edges, color=QUAD_COLORS[qname],
                    alpha=0.85, histtype="stepfilled")
            ax.axvline(0, color="white", lw=1.2, linestyle="--", alpha=0.7)
            x_side = "+x" if qname in ("A","D") else "−x"
            y_side = "+y" if qname in ("A","B") else "−y"
            ax.set_title(f"{side} PSPMT — Quadrant {qname}  ({x_side}, {y_side})",
                         color=PALETTE["text"], fontsize=10)
            ax.set(xlabel="Signal − mean  (a.u.)", ylabel="Counts")
            ax.set_xlim(-q_half, q_half)
            ax.annotate(x_side, xy=(0.97,0.05), xycoords="axes fraction",
                        fontsize=9, color="white", ha="right",
                        bbox=dict(facecolor=QUAD_COLORS[qname],alpha=0.45,edgecolor="none",pad=2))
            ax.annotate(y_side, xy=(0.03,0.93), xycoords="axes fraction",
                        fontsize=9, color="white", ha="left", va="top",
                        bbox=dict(facecolor=QUAD_COLORS[qname],alpha=0.45,edgecolor="none",pad=2))
            style_ax(ax)

    def reco_hist(ax, true_vals, reco_vals, edges, reco_color,
                  xlabel, title, lo_lbl, lo_col, hi_lbl, hi_col):
        ax.hist(true_vals, bins=edges, color="white", alpha=0.45,
                label="True", histtype="step", linewidth=1.5)
        ax.hist(reco_vals, bins=edges, color=reco_color, alpha=0.75,
                label="Reco", histtype="stepfilled")
        ax.axvline(0, color="white", lw=0.8, linestyle="--", alpha=0.35)
        ax.set_xlim(edges[0], edges[-1])
        ax.set(xlabel=xlabel, ylabel="Counts", title=title)
        ax.annotate(lo_lbl, xy=(0.02, 0.88), xycoords="axes fraction",
                    fontsize=8, color=lo_col, ha="left")
        ax.annotate(hi_lbl, xy=(0.98, 0.88), xycoords="axes fraction",
                    fontsize=8, color=hi_col, ha="right")
        ax.legend(fontsize=8, facecolor=PALETTE["panel"],
                  labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
        style_ax(ax)

    ax_x = fig.add_subplot(gs[2, 0])
    reco_hist(ax_x, x_true, x_reco, np.linspace(-LX/2,LX/2,51),
              PALETTE["green"], "x (cm)", "Reconstructed x position",
              "← −x  (B,C)", QUAD_COLORS["B"], "(A,D)  +x →", QUAD_COLORS["A"])

    ax_y = fig.add_subplot(gs[2, 1])
    reco_hist(ax_y, y_true, y_reco, np.linspace(-LY/2,LY/2,51),
              PALETTE["green"], "y (cm)", "Reconstructed y position",
              "← −y  (C,D)", QUAD_COLORS["C"], "(A,B)  +y →", QUAD_COLORS["A"])

    ax_z = fig.add_subplot(gs[2, 2])
    reco_hist(ax_z, z_true, z_reco, np.linspace(-LZ/2,LZ/2,51),
              color, "z (cm)", "Reconstructed z position",
              "← Left PSPMT", PALETTE["uniform"], "Right PSPMT →", PALETTE["nonunif"])

    fig_num = 2 if mode == 'uniform' else 3
    fig.text(0.97, 0.01, f"Figure {fig_num}", ha="right", va="bottom",
             fontsize=10, color=PALETTE["subtext"],
             fontstyle="italic")
    fname = f"plot2_pspmt_{mode}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    print(f"Saved → {fname}")


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    data = run_simulation()
    plot_distributions(data)
    plot_pspmt(data, mode='uniform')
    plot_pspmt(data, mode='nonunif')
    print("\nDone.")