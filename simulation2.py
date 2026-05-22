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

def make_ratio_plot(ax_top, ax_ratio,
                    sim_data, exp_data,
                    bins, sim_color,
                    title, xlabel):

    # Histograms
    sim_counts, edges = np.histogram(sim_data, bins=bins)
    exp_counts, _     = np.histogram(exp_data, bins=bins)

    centers = 0.5 * (edges[:-1] + edges[1:])

    # ---------------- TOP PANEL ----------------
    ax_top.hist(sim_data, bins=bins,
                color=sim_color,
                alpha=0.75,
                label="Simulation",
                histtype="stepfilled")

    ax_top.hist(exp_data, bins=bins,
                color="white",
                linewidth=1.5,
                label="Experiment",
                histtype="step")

    ax_top.set_title(title)
    ax_top.set_ylabel("Counts")

    ax_top.legend(fontsize=8,
                  facecolor=PALETTE["panel"],
                  labelcolor=PALETTE["text"],
                  edgecolor=PALETTE["grid"])

    style_ax(ax_top)

    # ---------------- RATIO PANEL ----------------
    ratio = exp_counts / np.maximum(sim_counts, 1)

    ax_ratio.plot(centers, ratio,
                  marker='o',
                  linestyle='-',
                  markersize=4,
                  color='white')

    ax_ratio.axhline(1.0,
                     color=sim_color,
                     linestyle='--',
                     linewidth=1.2)

    ax_ratio.set_ylim(0, 2)

    ax_ratio.set_xlabel(xlabel)
    ax_ratio.set_ylabel("Data/Sim")

    style_ax(ax_ratio)

def plot_distributions(d):

    # --------------------------------------------------
    # FAKE experimental data for testing
    # Replace these later with REAL detector data
    # --------------------------------------------------

    rng = np.random.default_rng(123)

    exp_uniform = d['zr_u'] + rng.normal(0, 0.3, len(d['zr_u']))
    exp_nonunif = d['zr_n'] + rng.normal(0, 0.3, len(d['zr_n']))

    fig = plt.figure(figsize=(16, 12),
                     facecolor=PALETTE["bg"])

    fig.suptitle(
        "Simulation vs Experimental Comparison",
        color=PALETTE["text"],
        fontsize=16,
        fontweight="bold"
    )

    gs = gridspec.GridSpec(
        4, 2,
        height_ratios=[3,1,3,1],
        hspace=0.35,
        wspace=0.28
    )

    z_edges = np.linspace(-LZ/2, LZ/2, 51)

    # ==================================================
    # UNIFORM
    # ==================================================

    ax_u_top   = fig.add_subplot(gs[0,0])
    ax_u_ratio = fig.add_subplot(gs[1,0])

    make_ratio_plot(
        ax_u_top,
        ax_u_ratio,
        d['zr_u'],         # simulation
        exp_uniform,       # experiment
        z_edges,
        PALETTE["uniform"],
        "Uniform z Distribution",
        "z (cm)"
    )

    # ==================================================
    # NONUNIFORM
    # ==================================================

    ax_n_top   = fig.add_subplot(gs[0,1])
    ax_n_ratio = fig.add_subplot(gs[1,1])

    make_ratio_plot(
        ax_n_top,
        ax_n_ratio,
        d['zr_n'],
        exp_nonunif,
        z_edges,
        PALETTE["nonunif"],
        "Non-uniform z Distribution",
        "z (cm)"
    )

    # ==================================================
    # SCATTER PLOTS
    # ==================================================

    ax_sc1 = fig.add_subplot(gs[2:,0])

    ax_sc1.scatter(
        d['zu'][:3000],
        d['zr_u'][:3000],
        s=2,
        alpha=0.3,
        color=PALETTE["uniform"]
    )

    ax_sc1.plot(
        [-LZ/2, LZ/2],
        [-LZ/2, LZ/2],
        linestyle='--',
        color='white'
    )

    ax_sc1.set_title("Reco vs True — Uniform")
    ax_sc1.set_xlabel("True z")
    ax_sc1.set_ylabel("Reco z")

    style_ax(ax_sc1)

    # -------------------------

    ax_sc2 = fig.add_subplot(gs[2:,1])

    ax_sc2.scatter(
        d['zn'][:3000],
        d['zr_n'][:3000],
        s=2,
        alpha=0.3,
        color=PALETTE["nonunif"]
    )

    ax_sc2.plot(
        [-LZ/2, LZ/2],
        [-LZ/2, LZ/2],
        linestyle='--',
        color='white'
    )

    ax_sc2.set_title("Reco vs True — Non-uniform")
    ax_sc2.set_xlabel("True z")
    ax_sc2.set_ylabel("Reco z")

    style_ax(ax_sc2)

    plt.savefig(
        "plot1_ratio_comparison.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=PALETTE["bg"]
    )

    print("Saved → plot1_ratio_comparison.png")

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
        mu  = np.mean(reco_vals)
        sig = np.std(reco_vals)
        ax.axvline(mu,       color="#ffdd57", lw=1.8, linestyle="-",  label=f"Mean")
        ax.axvline(mu - sig, color="#ffdd57", lw=1.0, linestyle=":",  label=f"±1σ")
        ax.axvline(mu + sig, color="#ffdd57", lw=1.0, linestyle=":")
        ax.axvline(0,        color="white",   lw=0.8, linestyle="--", alpha=0.35)
        ax.text(0.97, 0.95,
                f"Mean = {mu:+.3f} cm\nσ    = {sig:.3f} cm",
                transform=ax.transAxes, fontsize=9, color="#ffdd57",
                va="top", ha="right", fontfamily="monospace",
                bbox=dict(facecolor=PALETTE["bg"], alpha=0.6,
                          edgecolor="#ffdd57", pad=3, linewidth=0.8))
        ax.set_xlim(edges[0], edges[-1])
        ax.set(xlabel=xlabel, ylabel="Counts", title=title)
        ax.annotate(lo_lbl, xy=(0.02,0.88), xycoords="axes fraction",
                    fontsize=8, color=lo_col, ha="left")
        ax.annotate(hi_lbl, xy=(0.98,0.88), xycoords="axes fraction",
                    fontsize=8, color=hi_col, ha="right")
        ax.legend(fontsize=8, facecolor=PALETTE["panel"],
                  labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
        style_ax(ax)

    ax_x = fig.add_subplot(gs[2, 0])
    reco_hist(ax_x, x_true, x_reco, np.linspace(-LX/2,LX/2,51),
              PALETTE["green"], "x (cm)  [0 = centre]", "Reconstructed x position",
              "← −x  (B,C)", QUAD_COLORS["B"], "(A,D)  +x →", QUAD_COLORS["A"])

    ax_y = fig.add_subplot(gs[2, 1])
    reco_hist(ax_y, y_true, y_reco, np.linspace(-LY/2,LY/2,51),
              PALETTE["green"], "y (cm)  [0 = centre]", "Reconstructed y position",
              "← −y  (C,D)", QUAD_COLORS["C"], "(A,B)  +y →", QUAD_COLORS["A"])

    ax_z = fig.add_subplot(gs[2, 2])
    reco_hist(ax_z, z_true, z_reco, np.linspace(-LZ/2,LZ/2,51),
              color, "z (cm)  [0 = centre]", "Reconstructed z position",
              "← Left PSPMT", PALETTE["uniform"], "Right PSPMT →", PALETTE["nonunif"])

    # Summary panel
    ax_s = fig.add_subplot(gs[2, 3])
    ax_s.set_facecolor(PALETTE["panel"])
    for sp in ax_s.spines.values(): sp.set_edgecolor(PALETTE["grid"])
    ax_s.set_xticks([]); ax_s.set_yticks([])
    ax_s.set_title("Reconstructed position summary", color=PALETTE["text"], fontsize=10)
    summary = (
        f"Mode: {label}\n"
        f"N events: {len(x_reco):,}\n\n"
        f"  x = {np.mean(x_reco):+.3f} ± {np.std(x_reco):.3f} cm\n\n"
        f"  y = {np.mean(y_reco):+.3f} ± {np.std(y_reco):.3f} cm\n\n"
        f"  z = {np.mean(z_reco):+.3f} ± {np.std(z_reco):.3f} cm"
    )
    ax_s.text(0.08, 0.72, summary, transform=ax_s.transAxes,
              fontsize=12, color=PALETTE["text"], va="top", ha="left",
              fontfamily="monospace",
              bbox=dict(facecolor=PALETTE["bg"], alpha=0.5,
                        edgecolor="#ffdd57", pad=8))

    fname = f"plot7_pspmt_{mode}.png"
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