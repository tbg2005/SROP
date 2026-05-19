"""
=============================================================================
Physics Immersion 2026 — Cosmic Ray Position Distribution Simulator
=============================================================================
Simulates muon hits inside a 5 x 5 x 25 cm³ plastic scintillator.

Two modes:
  1. Uniform   — muons arrive with no angular preference (isotropic in azimuth,
                 flat in cos²θ; positions drawn uniformly across the face)
  2. Non-uniform — realistic cosmic-ray muon flux:
                   • Angular distribution ~ cos²(θ)  (Gaisser parametrisation)
                   • Spatial beam profile ~ Gaussian (mimics a collimated source
                     or finite-area trigger above the bar)
                   • Energy-loss weighting along the track (Bethe-Bloch proxy)

PMT response is modelled on both ends (left = z=0, right = z=25 cm):
  • Light yield attenuates exponentially with distance from each PMT
  • Gaussian smearing added to simulate photoelectron statistics
  • Position reconstructed via charge-ratio:
        z_reco = L/2 · (Q_R - Q_L) / (Q_R + Q_L) + L/2

Outputs
-------
• 1-D position distribution along z (25 cm axis)      — uniform vs non-uniform
  • 2-D hit map in the x-y plane (5 × 5 cm² face)       — uniform vs non-uniform
  • Reconstructed vs true position along z (non-uniform) — detector smearing
  • PMT charge-ratio distribution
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
LZ = 25.0   # cm  (z-length, PMTs at z=0 and z=LZ)

# ---------------------------------------------------------------------------
# Optical / PMT parameters
# ---------------------------------------------------------------------------
ATTN_LENGTH  = 15.0   # cm   — bulk attenuation length in plastic scintillator
PMT_SIGMA    = 0.05   # relative — PMT charge resolution (Gaussian smearing)
LIGHT_YIELD  = 1000   # arbitrary photon units per muon at zero distance

# ---------------------------------------------------------------------------
# Simulation parameters
# ---------------------------------------------------------------------------
N_MUONS = 50_000      # number of simulated muon tracks
RNG_SEED = 50


# ============================================================================
# Helper functions
# ============================================================================

def sample_uniform_hits(n: int, rng: np.random.Generator):
    """
    Uniform distribution: muons distributed evenly over the top face (x, y)
    and hit positions along z drawn uniformly — equivalent to isotropic
    illumination with no preferred direction.
    """
    x = rng.uniform(0, LX, n)
    y = rng.uniform(0, LY, n)
    z = rng.uniform(0, LZ, n)
    return x, y, z


def sample_nonuniform_hits(n: int, rng: np.random.Generator):
    """
    Non-uniform (realistic) distribution.

    Angular model
    -------------
    Cosmic-ray muons at sea level follow  dN/dΩ ∝ cos²(θ)  where θ is the
    zenith angle.  We sample θ via inverse-CDF of the cos²(θ) sinθ dθ kernel
    (acceptance-rejection is used for simplicity).

    Spatial model
    -------------
    Entry point on the top face (y = LY) is drawn from a 2-D Gaussian centred
    on the middle of the face — mimicking a finite-area muon telescope above
    the bar.  σ = 1.5 cm.

    Track intersection
    ------------------
    Given an entry point and angles (θ, φ), we propagate the straight track
    and find where it exits the scintillator volume.  The 'hit' position along
    z is taken as the midpoint of the in-volume track segment (centre-of-energy
    approximation for a minimum-ionising particle).
    """
    x_hits, y_hits, z_hits = [], [], []
    SIGMA_BEAM = 1.5   # cm, Gaussian beam width on top face

    generated = 0
    while generated < n:
        batch = min(10 * n, 500_000)   # over-generate to account for misses

        # --- zenith angle via acceptance-rejection for cos²θ sinθ ---
        theta_try = rng.uniform(0, np.pi / 2, batch)
        accept_prob = np.cos(theta_try) ** 2
        keep = rng.uniform(0, 1, batch) < accept_prob
        theta = theta_try[keep]

        # --- azimuth uniform in [0, 2π] ---
        phi = rng.uniform(0, 2 * np.pi, len(theta))

        # --- entry point on top face (y = LY) with Gaussian profile ---
        x0 = rng.normal(LX / 2, SIGMA_BEAM, len(theta))
        y0 = np.full(len(theta), LY)
        z0 = rng.normal(LZ / 2, SIGMA_BEAM, len(theta))

        # --- direction cosines (muon travels downward: dy < 0) ---
        dx = np.sin(theta) * np.cos(phi)
        dy = -np.cos(theta)                 # downward
        dz = np.sin(theta) * np.sin(phi)

        # --- find t_entry and t_exit for the box [0,LX]×[0,LY]×[0,LZ] ---
        # Parametric ray: P(t) = (x0,y0,z0) + t*(dx,dy,dz)
        t_min = np.full(len(theta), -1e9)
        t_max = np.full(len(theta),  1e9)

        for pos0, d, lo, hi in [(x0, dx, 0, LX), (y0, dy, 0, LY), (z0, dz, 0, LZ)]:
            with np.errstate(divide='ignore', invalid='ignore'):
                t1 = np.where(np.abs(d) > 1e-12, (lo - pos0) / d,  1e9)
                t2 = np.where(np.abs(d) > 1e-12, (hi - pos0) / d, -1e9)
            t_lo = np.minimum(t1, t2)
            t_hi = np.maximum(t1, t2)
            t_min = np.maximum(t_min, t_lo)
            t_max = np.minimum(t_max, t_hi)

        # keep only tracks that actually pass through the volume
        valid = t_max > t_min + 1e-6
        t_mid = 0.5 * (t_min[valid] + t_max[valid])

        x_hit = x0[valid] + t_mid * dx[valid]
        y_hit = y0[valid] + t_mid * dy[valid]
        z_hit = z0[valid] + t_mid * dz[valid]

        x_hits.append(x_hit)
        y_hits.append(y_hit)
        z_hits.append(z_hit)

        generated += len(x_hit)
        if generated >= n:
            break

    x_all = np.concatenate(x_hits)[:n]
    y_all = np.concatenate(y_hits)[:n]
    z_all = np.concatenate(z_hits)[:n]
    return x_all, y_all, z_all


def pmt_response(z_true: np.ndarray, rng: np.random.Generator):
    """
    Simulate PMT charge signals on both ends.

    Q_L  ∝  exp(-z / λ)           (left PMT at z = 0)
    Q_R  ∝  exp(-(LZ-z) / λ)      (right PMT at z = LZ)

    Gaussian smearing added to each to model photoelectron noise.

    Returns
    -------
    Q_L, Q_R  : charge arrays (arbitrary units)
    z_reco    : reconstructed z position from charge ratio
    """
    Q_L_true = LIGHT_YIELD * np.exp(-z_true / ATTN_LENGTH)
    Q_R_true = LIGHT_YIELD * np.exp(-(LZ - z_true) / ATTN_LENGTH)

    Q_L = Q_L_true * rng.normal(1, PMT_SIGMA, len(z_true))
    Q_R = Q_R_true * rng.normal(1, PMT_SIGMA, len(z_true))

    # Charge-ratio position reconstruction
    eps = 1e-9

    z_reco = (LZ/2 - (ATTN_LENGTH/2.0) * np.log((Q_L + eps)/(Q_R + eps)))
    return Q_L, Q_R, z_reco


# ============================================================================
# Run simulation
# ============================================================================

def run_simulation():
    rng = np.random.default_rng()

    print("Simulating uniform distribution ...")
    xu, yu, zu = sample_uniform_hits(N_MUONS, rng)

    print("Simulating non-uniform (realistic) distribution ...")
    xn, yn, zn = sample_nonuniform_hits(N_MUONS, rng)

    print("Computing PMT response ...")
    QL_u, QR_u, zreco_u = pmt_response(zu, rng)
    QL_n, QR_n, zreco_n = pmt_response(zn, rng)

    return (xu, yu, zu, QL_u, QR_u, zreco_u,
            xn, yn, zn, QL_n, QR_n, zreco_n)


# ============================================================================
# Plotting
# ============================================================================

PALETTE = {
    "bg":       "#0d1117",
    "panel":    "#161b22",
    "uniform":  "#58a6ff",
    "nonunif":  "#f78166",
    "reco":     "#3fb950",
    "grid":     "#21262d",
    "text":     "#e6edf3",
    "subtext":  "#8b949e",
}

def style_ax(ax):
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["subtext"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["grid"])
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    ax.grid(color=PALETTE["grid"], linewidth=0.5, linestyle="--", alpha=0.7)


def make_plots(data):
    (xu, yu, zu, QL_u, QR_u, zreco_u, xn, yn, zn, QL_n, QR_n, zreco_n) = data

    fig = plt.figure(figsize=(18, 14), facecolor=PALETTE["bg"])
    fig.suptitle(
        "Physics Immersion 2026 — Cosmic Ray Position Distributions\n"
        "5 × 5 × 25 cm³ Plastic Scintillator",
        color=PALETTE["text"], fontsize=15, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(3, 4, figure=fig, 
        hspace=0.45, wspace=0.38,
        left=0.06, right=0.97,
        top=0.93, bottom=0.06)

    bins_z  = 50
    bins_xy = 40
    z_edges = np.linspace(0, LZ, bins_z + 1)

    # ------------------------------------------------------------------
    # Row 0 — 1D z distributions
    # ------------------------------------------------------------------
    ax0 = fig.add_subplot(gs[0, :2])
    ax0.hist(zu, bins=z_edges, color=PALETTE["uniform"], alpha=0.85, label="Uniform (true)", histtype="stepfilled")
    ax0.hist(zreco_u, bins=z_edges, color="white", alpha=0.5, label="Uniform (reco)", histtype="step", linewidth=1.5)
    ax0.set_xlabel("z position along bar (cm)")
    ax0.set_ylabel("Counts")
    ax0.set_title("1D — Uniform Distribution")
    ax0.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax0)

    ax1 = fig.add_subplot(gs[0, 2:])
    ax1.hist(zn, bins=z_edges, color=PALETTE["nonunif"], alpha=0.85, label="Non-uniform (true)", histtype="stepfilled")
    ax1.hist(zreco_n, bins=z_edges, color="white", alpha=0.5, label="Non-uniform (reco)", histtype="step", linewidth=1.5)
    ax1.set_xlabel("z position along bar (cm)")
    ax1.set_ylabel("Counts")
    ax1.set_title("1D — Non-Uniform (Realistic cos²θ + Gaussian Beam)")
    ax1.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax1)

    # ------------------------------------------------------------------
    # Row 1 — 2D x-y hit maps
    # ------------------------------------------------------------------
    cmap_u = LinearSegmentedColormap.from_list(
        "unif_cmap", ["#0d1117", PALETTE["uniform"]])
    cmap_n = LinearSegmentedColormap.from_list(
        "nonunif_cmap", ["#0d1117", PALETTE["nonunif"]])

    xy_edges = [np.linspace(0, LX, bins_xy + 1),
                np.linspace(0, LY, bins_xy + 1)]

    ax2 = fig.add_subplot(gs[1, :2])
    H_u, xe, ye = np.histogram2d(xu, yu, bins=xy_edges)
    im2 = ax2.pcolormesh(xe, ye, H_u.T, cmap=cmap_u, shading="auto")
    cb2 = fig.colorbar(im2, ax=ax2, label="Counts")
    cb2.ax.yaxis.label.set_color(PALETTE["text"])
    ax2.set_xlabel("x position (cm)")
    ax2.set_ylabel("y position (cm)")
    ax2.set_title("2D Hit Map — Uniform")
    ax2.set_aspect("equal")
    style_ax(ax2)

    ax3 = fig.add_subplot(gs[1, 2:])
    H_n, xe, ye = np.histogram2d(xn, yn, bins=xy_edges)
    im3 = ax3.pcolormesh(xe, ye, H_n.T, cmap=cmap_n, shading="auto")
    cb3 = fig.colorbar(im3, ax=ax3, label="Counts")
    cb3.ax.yaxis.label.set_color(PALETTE["text"])
    ax3.set_xlabel("x position (cm)")
    ax3.set_ylabel("y position (cm)")
    ax3.set_title("2D Hit Map — Non-Uniform (Gaussian Beam Profile)")
    ax3.set_aspect("equal")
    style_ax(ax3)

    # ------------------------------------------------------------------
    # Row 2 — Reco vs True & Charge ratio
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[2, :2])
    ax4.scatter(zn[:3000], zreco_n[:3000], s=2, alpha=0.3, color=PALETTE["nonunif"], rasterized=True)
    ax4.plot([0, LZ], [0, LZ], color="white", lw=1.5, linestyle="--", label="Ideal (true = reco)")
    ax4.set_xlabel("True z (cm)")
    ax4.set_ylabel("Reconstructed z (cm)")
    ax4.set_title("Reco vs True Position (Non-Uniform)")
    ax4.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax4)

    ax5 = fig.add_subplot(gs[2, 2:])
    ratio_u = (QR_u - QL_u) / (QR_u + QL_u)
    ratio_n = (QR_n - QL_n) / (QR_n + QL_n)
    ax5.hist(ratio_u, bins=60, color=PALETTE["uniform"], alpha=0.7, label="Uniform", histtype="stepfilled", density=True)
    ax5.hist(ratio_n, bins=60, color=PALETTE["nonunif"], alpha=0.7, label="Non-uniform", histtype="stepfilled", density=True)
    ax5.set_xlabel("Charge Ratio  (Q_R − Q_L) / (Q_R + Q_L)")
    ax5.set_ylabel("Normalised Counts")
    ax5.set_title("PMT Charge Ratio Distribution")
    ax5.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["text"], edgecolor=PALETTE["grid"])
    style_ax(ax5)

    out_path = "scintillator_simulation_results.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    print(f"\nPlot saved → {out_path}")
    plt.show()


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    data = run_simulation()
    make_plots(data)
    print("\nDone.")