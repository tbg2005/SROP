"""
=============================================================================
Physics Immersion 2026 — Cosmic Ray Position Distribution Simulator
=============================================================================
Simulates muon hits inside a 5 x 5 x 25 cm³ plastic scintillator coupled
to two position-sensitive PMTs (one on each end), each with 4 quadrants:

    Quadrant layout (face-on view of each PSPMT):
        B | A
        -----
        C | D

Light attenuation along the bar (z-axis):
    I(z) = I₀ · exp(-z / λ)          left  PSPMT (z = 0)
    I(z) = I₀ · exp(-(L-z) / λ)      right PSPMT (z = LZ)

Each quadrant receives a fraction of that light depending on the (x,y)
hit position relative to the quadrant centre (Gaussian light spread).

4-Quadrant Anger-logic reconstruction (per PSPMT face):
    Δx = [(A+D) − (B+C)] / (A+B+C+D)
    Δy = [(A+B) − (C+D)] / (A+B+C+D)

z reconstruction (log-ratio between left and right total signals):
    z_reco = L/2 − (λ/2) · ln(Q_left / Q_right)

Outputs
-------
  Plot 1 — position distributions (existing):
    • 1D z: uniform vs non-uniform (true + reco overlay)
    • Reco vs True scatter: uniform + non-uniform

  Plot 2 — PSPMT signals & reconstruction (new):
    • Quadrant signals A,B,C,D for left and right PSPMTs
    • Reconstructed x, y, z vs true values
    • 2D reconstructed (x,y) hit map on PSPMT face
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Detector geometry
# ---------------------------------------------------------------------------
LX = 5.0    # cm  (x-width)
LY = 5.0    # cm  (y-height)
LZ = 25.0   # cm  (z-length, PSPMTs at z=0 and z=LZ)

# ---------------------------------------------------------------------------
# Optical / PMT parameters
# ---------------------------------------------------------------------------
ATTN_LENGTH   = 15.0   # cm   — bulk attenuation length λ
PMT_SIGMA     = 0.05   # relative Gaussian charge resolution per quadrant
LIGHT_YIELD   = 5000   # photon units at zero distance (split across 4 quadrants)
SIGMA_LIGHT   = 2.5    # cm — Gaussian spread of scintillation light on PMT face

# ---------------------------------------------------------------------------
# Simulation parameters
# ---------------------------------------------------------------------------
N_MUONS  = 50_000
RNG_SEED = 50


# ============================================================================
# Hit sampling
# ============================================================================

def sample_uniform_hits(n, rng):
    """Uniform distribution across the full scintillator volume."""
    return (rng.uniform(-LX/2, LX/2, n),
            rng.uniform(-LY/2, LY/2, n),
            rng.uniform(-LZ/2, LZ/2, n))


def sample_nonuniform_hits(n, rng):
    """
    Realistic cosmic-ray muon distribution.
    Angular: dN/dΩ ∝ cos²θ  (acceptance-rejection).
    Spatial: Gaussian beam profile σ=1.5 cm on top face.
    Hit position: midpoint of in-volume track segment.
    """
    x_hits, y_hits, z_hits = [], [], []
    SIGMA_BEAM = 1.5
    generated  = 0

    while generated < n:
        batch     = min(10 * n, 500_000)
        theta_try = rng.uniform(0, np.pi / 2, batch)
        keep      = rng.uniform(0, 1, batch) < np.cos(theta_try) ** 2
        theta     = theta_try[keep]
        phi       = rng.uniform(0, 2 * np.pi, len(theta))

        x0 = rng.normal(LX / 2, SIGMA_BEAM, len(theta))
        y0 = np.full(len(theta), LY)
        z0 = rng.normal(LZ / 2, SIGMA_BEAM, len(theta))

        dx =  np.sin(theta) * np.cos(phi)
        dy = -np.cos(theta)
        dz =  np.sin(theta) * np.sin(phi)

        t_min = np.full(len(theta), -1e9)
        t_max = np.full(len(theta),  1e9)
        for pos0, d, lo, hi in [(x0, dx, 0, LX),
                                  (y0, dy, 0, LY),
                                  (z0, dz, 0, LZ)]:
            with np.errstate(divide='ignore', invalid='ignore'):
                t1 = np.where(np.abs(d) > 1e-12, (lo - pos0) / d,  1e9)
                t2 = np.where(np.abs(d) > 1e-12, (hi - pos0) / d, -1e9)
            t_min = np.maximum(t_min, np.minimum(t1, t2))
            t_max = np.minimum(t_max, np.maximum(t1, t2))

        valid = t_max > t_min + 1e-6
        t_mid = 0.5 * (t_min[valid] + t_max[valid])
        x_hits.append(x0[valid] + t_mid * dx[valid])
        y_hits.append(y0[valid] + t_mid * dy[valid])
        z_hits.append(z0[valid] + t_mid * dz[valid])
        generated += valid.sum()

    return (np.concatenate(x_hits)[:n],
            np.concatenate(y_hits)[:n],
            np.concatenate(z_hits)[:n])


# ============================================================================
# Light attenuation model
# ============================================================================

def attenuated_light(z, side='left'):
    if side == 'left':
        return LIGHT_YIELD * np.exp(-(z + LZ/2) / ATTN_LENGTH)
    else:
        return LIGHT_YIELD * np.exp(-((LZ/2) - z) / ATTN_LENGTH)


# ============================================================================
# 4-Quadrant PSPMT signal generation
# ============================================================================

def quadrant_fractions(x, y):
    """
    Compute the fraction of light collected by each quadrant A,B,C,D
    based on a 2D Gaussian light spot centred at (x, y) on the PSPMT face.

    Quadrant layout (face-on):
        B (x<cx, y>cy) | A (x>cx, y>cy)
        ----------------+----------------
        C (x<cx, y<cy) | D (x>cx, y<cy)

    cx, cy = LX/2, LY/2  (centre of PSPMT face)

    Each quadrant fraction = integral of Gaussian over its half-plane,
    approximated via erf().
    """
    from scipy.special import erf

    cx, cy = 0, 0
    s      = SIGMA_LIGHT * np.sqrt(2)

    # Fraction to the right (x > cx) and left (x < cx)
    fx_right = 0.5 * (1 + erf((x - cx) / s))
    fx_left  = 1.0 - fx_right

    # Fraction above (y > cy) and below (y < cy)
    fy_top   = 0.5 * (1 + erf((y - cy) / s))
    fy_bot   = 1.0 - fy_top

    fA = fx_right * fy_top    # top-right
    fB = fx_left  * fy_top    # top-left
    fC = fx_left  * fy_bot    # bottom-left
    fD = fx_right * fy_bot    # bottom-right

    return fA, fB, fC, fD


def pspmt_signals(x, y, z, rng):
    """
    Generate the 8 quadrant signals (4 per PSPMT end) and reconstruct
    (x_reco, y_reco, z_reco) using the Anger-logic formula.

    Attenuation
    -----------
    I_left (z) = I₀ · exp(-z / λ)
    I_right(z) = I₀ · exp(-(LZ-z) / λ)

    Quadrant signals (per end)
    --------------------------
    Q_A = I_total · fA + noise,  etc.

    Anger-logic reconstruction (applied to each end, then averaged for x,y)
    ------------------------------------------------------------------------
    Δx = [(A+D) − (B+C)] / (A+B+C+D)   → x_reco = cx + Δx · (LX/2)
    Δy = [(A+B) − (C+D)] / (A+B+C+D)   → y_reco = cy + Δy · (LY/2)

    z reconstruction (log-ratio of totals)
    ---------------------------------------
    z_reco = LZ/2 − (λ/2) · ln(Q_left_total / Q_right_total)
    """
    fA, fB, fC, fD = quadrant_fractions(x, y)

    I_L = attenuated_light(z, 'left')
    I_R = attenuated_light(z, 'right')

    def noisy(I, f):
        raw = I * f
        return np.maximum(raw * rng.normal(1, PMT_SIGMA, len(raw)), 1e-9)

    # Left PSPMT quadrant signals
    LA = noisy(I_L, fA)
    LB = noisy(I_L, fB)
    LC = noisy(I_L, fC)
    LD = noisy(I_L, fD)

    # Right PSPMT quadrant signals
    RA = noisy(I_R, fA)
    RB = noisy(I_R, fB)
    RC = noisy(I_R, fC)
    RD = noisy(I_R, fD)

    # Totals per end
    Q_L = LA + LB + LC + LD
    Q_R = RA + RB + RC + RD

    # --- x, y reconstruction (average of left and right Anger logic) ---
    cx, cy = LX / 2, LY / 2

    dx_L = ((LA + LD) - (LB + LC)) / Q_L
    dy_L = ((LA + LB) - (LC + LD)) / Q_L
    dx_R = ((RA + RD) - (RB + RC)) / Q_R
    dy_R = ((RA + RB) - (RC + RD)) / Q_R

    x_reco = cx + 0.5 * (dx_L + dx_R) * (LX / 2)
    y_reco = cy + 0.5 * (dy_L + dy_R) * (LY / 2)

    # --- z reconstruction (log-ratio) ---
    eps    = 1e-9
    z_reco = LZ / 2 - (ATTN_LENGTH / 2.0) * np.log((Q_L + eps) / (Q_R + eps))

    signals = dict(LA=LA, LB=LB, LC=LC, LD=LD,
                   RA=RA, RB=RB, RC=RC, RD=RD)

    return signals, x_reco, y_reco, z_reco


# ============================================================================
# Run simulation
# ============================================================================

def run_simulation():
    rng = np.random.default_rng(RNG_SEED)

    print("Simulating uniform distribution ...")
    xu, yu, zu = sample_uniform_hits(N_MUONS, rng)

    print("Simulating non-uniform (realistic) distribution ...")
    xn, yn, zn = sample_nonuniform_hits(N_MUONS, rng)

    print("Computing 4-quadrant PSPMT signals ...")
    sig_u, xr_u, yr_u, zr_u = pspmt_signals(xu, yu, zu, rng)
    sig_n, xr_n, yr_n, zr_n = pspmt_signals(xn, yn, zn, rng)

    return dict(
        xu=xu, yu=yu, zu=zu, xr_u=xr_u, yr_u=yr_u, zr_u=zr_u, sig_u=sig_u,
        xn=xn, yn=yn, zn=zn, xr_n=xr_n, yr_n=yr_n, zr_n=zr_n, sig_n=sig_n,
    )


# ============================================================================
# Plotting helpers
# ============================================================================

PALETTE = {
    "bg":      "#0d1117",
    "panel":   "#161b22",
    "uniform": "#58a6ff",
    "nonunif": "#f78166",
    "green":   "#3fb950",
    "grid":    "#21262d",
    "text":    "#e6edf3",
    "subtext": "#8b949e",
}
QUAD_COLORS = {"A": "#f0c040", "B": "#58a6ff", "C": "#f78166", "D": "#3fb950"}

def style_ax(ax):
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["subtext"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["grid"])
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    ax.grid(color=PALETTE["grid"], linewidth=0.5, linestyle="--", alpha=0.7)
    
def center_axes(ax, xlim, ylim):
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.axhline(0, color="white", lw=1, alpha=0.4)
    ax.axvline(0, color="white", lw=1, alpha=0.4)


# ============================================================================
# Plot 1 — Position distributions
# ============================================================================

def plot_distributions(d):
    fig = plt.figure(figsize=(16, 10), facecolor=PALETTE["bg"])
    fig.suptitle(
        "Physics Immersion 2026 — Cosmic Ray Position Distributions\n"
        "5 × 5 × 25 cm³ Plastic Scintillator",
        color=PALETTE["text"], fontsize=15, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig,
                           hspace=0.42, wspace=0.32,
                           left=0.07, right=0.97, top=0.91, bottom=0.08)
    z_edges = np.linspace(-LZ/2, LZ/2, 51)

    # 1D z — uniform
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.hist(d['zu'],   bins=z_edges, color=PALETTE["uniform"], alpha=0.85,
             label="True", histtype="stepfilled")
    ax0.hist(d['zr_u'], bins=z_edges, color="white", alpha=0.55,
             label="Reco", histtype="step", linewidth=1.5)
    ax0.set(xlabel="z (cm, centered at 0)", ylabel="Counts",
            title="1D — Uniform distribution")
    ax0.legend(fontsize=8, facecolor=PALETTE["panel"],
               labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax0)

    # 1D z — non-uniform
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.hist(d['zn'],   bins=z_edges, color=PALETTE["nonunif"], alpha=0.85,
             label="True", histtype="stepfilled")
    ax1.hist(d['zr_n'], bins=z_edges, color="white", alpha=0.55,
             label="Reco", histtype="step", linewidth=1.5)
    ax1.set(xlabel="z along bar (cm)", ylabel="Counts",
            title="1D — Non-uniform (cos²θ + Gaussian beam)")
    ax1.legend(fontsize=8, facecolor=PALETTE["panel"],
               labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax1)

    # Reco vs True — uniform
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.scatter(d['zu'][:3000], d['zr_u'][:3000], s=2, alpha=0.3, color=PALETTE["uniform"], rasterized=True)
    center_axes(ax2, LZ/2, LZ/2)
    ax2.plot([-LZ/2, LZ/2], [-LZ/2, LZ/2], color="white", lw=1.5, linestyle="--", label="Ideal")
    ax2.set(xlabel="True z (cm)", ylabel="Reconstructed z (cm)",
            title="Reco vs True — Uniform")
    ax2.legend(fontsize=8, facecolor=PALETTE["panel"],
               labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax2)

    # Reco vs True — non-uniform
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.scatter(d['zn'][:3000], d['zr_n'][:3000], s=2, alpha=0.3, color=PALETTE["nonunif"], rasterized=True)
    center_axes(ax3, LZ/2, LZ/2)
    ax3.plot([-LZ/2, LZ/2], [-LZ/2, LZ/2], color="white", lw=1.5, linestyle="--", label="Ideal")
    ax3.set(xlabel="True z (cm)", ylabel="Reconstructed z (cm)",
            title="Reco vs True — Non-uniform")
    ax3.legend(fontsize=8, facecolor=PALETTE["panel"],
               labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax3)

    plt.savefig("plot1_distributions.png", dpi=150,
                bbox_inches="tight", facecolor=PALETTE["bg"])
    print("Saved → plot1_distributions.png")


# ============================================================================
# Plot 2 — PSPMT signals & x,y,z reconstruction
# ============================================================================

def plot_pspmt(d, mode='nonunif'):
    """
    mode: 'uniform' or 'nonunif'
    Shows quadrant signals + x,y,z reconstruction for chosen distribution.
    """
    label  = "Non-uniform" if mode == 'nonunif' else "Uniform"
    color  = PALETTE["nonunif"] if mode == 'nonunif' else PALETTE["uniform"]
    sig    = d['sig_n']   if mode == 'nonunif' else d['sig_u']
    x_true = d['xn']      if mode == 'nonunif' else d['xu']
    y_true = d['yn']      if mode == 'nonunif' else d['yu']
    z_true = d['zn']      if mode == 'nonunif' else d['zu']
    x_reco = d['xr_n']    if mode == 'nonunif' else d['xr_u']
    y_reco = d['yr_n']    if mode == 'nonunif' else d['yr_u']
    z_reco = d['zr_n']    if mode == 'nonunif' else d['zr_u']

    fig = plt.figure(figsize=(20, 14), facecolor=PALETTE["bg"])
    fig.suptitle(
        f"Physics Immersion 2026 — 4-Quadrant PSPMT Signals & Reconstruction  [{label}]\n"
        f"Quadrant layout (face-on):  B|A / C|D     "
        f"Δx=[(A+D)−(B+C)]/Σ   Δy=[(A+B)−(C+D)]/Σ   "
        f"z = L/2 − (λ/2)·ln(Q_L/Q_R)",
        color=PALETTE["text"], fontsize=12, fontweight="bold", y=0.99)

    gs = gridspec.GridSpec(3, 4, figure=fig,
                           hspace=0.50, wspace=0.38,
                           left=0.06, right=0.97, top=0.93, bottom=0.06)

    q_edges = np.linspace(0, LIGHT_YIELD * 0.8, 60)

    # ---- Row 0: Left PSPMT quadrant signals ----
    for i, q in enumerate(['LA', 'LB', 'LC', 'LD']):
        label_q = q[1]
        ax = fig.add_subplot(gs[0, i])
        ax.hist(sig[q], bins=q_edges, color=QUAD_COLORS[label_q],
                alpha=0.85, histtype="stepfilled")
        ax.set(xlabel="Signal (a.u.)", ylabel="Counts",
               title=f"Left PSPMT — Quadrant {label_q}")
        style_ax(ax)

    # ---- Row 1: Right PSPMT quadrant signals ----
    for i, q in enumerate(['RA', 'RB', 'RC', 'RD']):
        label_q = q[1]
        ax = fig.add_subplot(gs[1, i])
        ax.hist(sig[q], bins=q_edges, color=QUAD_COLORS[label_q],
                alpha=0.85, histtype="stepfilled")
        ax.set(xlabel="Signal (a.u.)", ylabel="Counts",
               title=f"Right PSPMT — Quadrant {label_q}")
        style_ax(ax)

    # ---- Row 2: x reco vs true ----
    ax_x = fig.add_subplot(gs[2, 0])
    ax_x.scatter(x_true[:3000], x_reco[:3000],
                 s=2, alpha=0.3, color=PALETTE["green"], rasterized=True)
    center_axes(ax_x, LX/2, LX/2)
    ax_x.plot([-LX/2, LX/2], [-LX/2, LX/2], color="white", lw=1.5, linestyle="--", label="Ideal")
    ax_x.set(xlabel="True x (cm)", ylabel="Reco x (cm)", title="x reconstruction")
    ax_x.legend(fontsize=8, facecolor=PALETTE["panel"],
                labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax_x)
    ax_x.set_xlim(-LX/2, LX/2)
    ax_x.set_ylim(-LX/2, LX/2)

    # ---- Row 2: y reco vs true ----
    ax_y = fig.add_subplot(gs[2, 1])
    ax_y.scatter(y_true[:3000], y_reco[:3000],
                 s=2, alpha=0.3, color=PALETTE["green"], rasterized=True)
    center_axes(ax_y, LY/2, LY/2)
    ax_y.plot([-LY/2, LY/2], [-LY/2, LY/2], color="white", lw=1.5, linestyle="--", label="Ideal")
    ax_y.set(xlabel="True y (cm)", ylabel="Reco y (cm)", title="y reconstruction")
    ax_y.legend(fontsize=8, facecolor=PALETTE["panel"],
                labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax_y)
    ax_y.set_xlim(-LY/2, LY/2)
    ax_y.set_ylim(-LY/2, LY/2)

    # ---- Row 2: z reco vs true ----
    ax_z = fig.add_subplot(gs[2, 2])
    ax_z.scatter(z_true[:3000], z_reco[:3000],
                 s=2, alpha=0.3, color=color, rasterized=True)
    center_axes(ax_z, LZ/2, LZ/2)
    ax_z.plot([0, LZ], [0, LZ], color="white", lw=1.5, linestyle="--", label="Ideal")
    ax_z.set(xlabel="True z (cm)", ylabel="Reco z (cm)", title="z reconstruction")
    ax_z.legend(fontsize=8, facecolor=PALETTE["panel"],
                labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax_z)
    ax_z.set_xlim(-LZ/2, LZ/2)
    ax_z.set_ylim(-LZ/2, LZ/2)

    # ---- Row 2: 2D reco (x,y) hit map ----
    ax_xy = fig.add_subplot(gs[2, 3])
    cmap   = LinearSegmentedColormap.from_list("xy_cmap", ["#0d1117", color])
    xy_edges = [np.linspace(-LX/2, LX/2, 41), np.linspace(-LY/2, LY/2, 41)]
    H, xe, ye = np.histogram2d(x_reco, y_reco, bins=xy_edges)
    im = ax_xy.pcolormesh(xe, ye, H.T, cmap=cmap, shading="auto")
    cb = fig.colorbar(im, ax=ax_xy, label="Counts")
    cb.ax.yaxis.label.set_color(PALETTE["text"])
    ax_xy.set(xlabel="Reco x (cm)", ylabel="Reco y (cm)",
              title="2D hit map — reco (x, y)")
    ax_xy.set_aspect("equal")
    ax_xy.set_xlim(-LX/2, LX/2)
    ax_xy.set_ylim(-LY/2, LY/2)

    # Draw quadrant dividers on hit map
    ax_xy.axvline(LX / 2, color="white", lw=0.8, linestyle="--", alpha=0.6)
    ax_xy.axhline(LY / 2, color="white", lw=0.8, linestyle="--", alpha=0.6)
    for label_q, px, py in [("A", 3.8, 3.8), ("B", 1.2, 3.8),
                              ("C", 1.2, 1.2), ("D", 3.8, 1.2)]:
        ax_xy.text(px, py, label_q, color="white", fontsize=11,
                   fontweight="bold", ha="center", va="center", alpha=0.8)
    style_ax(ax_xy)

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