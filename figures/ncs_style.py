"""
Nature Computational Science high-density editorial figure style system.
Designed for compact, multi-column Nature Portfolio layouts:
- Font: Arial, embedded TrueType (pdf.fonttype = 42)
- Double-column width: 180 mm (7.09 in), compact heights (2.8–6.3 in)
- Jewel-like solid markers with crisp white strokes + subtle KDE half-violins
- Colorblind-safe, high-contrast Nature Computational Science palette
"""

import os
import numpy as np
from scipy.stats import gaussian_kde
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from pathlib import Path
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = os.environ.get("MEASUREMENT_AUDIT_FIGURE_DATA", str(REPOSITORY_ROOT / "data/figure_source"))
OUT_ROOT = os.environ.get("MEASUREMENT_AUDIT_FIGURE_OUT", str(REPOSITORY_ROOT / "results/figures"))
os.makedirs(OUT_ROOT, exist_ok=True)

# ---------------------------------------------------------------------------
# Nature Computational Science Editorial Palette (Colorblind-Safe)
# ---------------------------------------------------------------------------
PALETTE = {
    # Primary jewel tones (saturated, authoritative)
    "indigo":   "#52449C",  # CV Ridge, Real A+B, Original PCA, Consistent e-BH
    "coral":    "#D95338",  # Fixed Ridge, A+A, Partition/FWER
    "teal":     "#186F99",  # Reference, Permuted B, Spectra Cond 1, Versus repeat
    "emerald":  "#188B6A",  # Scaled PCA, U-eBH, positive control
    "amber":    "#D6931E",  # Matched A+A, PLS
    "rose":     "#C23E68",  # Accepted error, Wrong if accepted, Grapevine, switch

    # Soft translucent/tint complements
    "indigo_lt":  "#E5E2F7",
    "coral_lt":   "#FCE1DA",
    "teal_lt":    "#D3EAF5",
    "emerald_lt": "#D0F0E6",
    "amber_lt":   "#FBF0D2",
    "rose_lt":    "#F7D6E1",

    # Deep shades for median bars / bold callouts
    "indigo_dk":  "#33286E",
    "coral_dk":   "#962F1A",
    "teal_dk":    "#0E4A68",
    "emerald_dk": "#0E5C45",
    "amber_dk":   "#8F5F0D",
    "rose_dk":    "#852242",

    # Neutrals
    "ink":       "#161C26",
    "slate":     "#475467",
    "muted":     "#8E9AAB",
    "grid":      "#EEF2F6",
    "connector": "#CBD4E1",
    "card_bg":   "#F6F8FB",
    "card_edge": "#DCE3ED",
    "band":      "#E4E9F1",
    "white":     "#FFFFFF",
}

DOUBLE_COL = 7.09    # 180 mm
ONE_HALF_COL = 4.65  # 118 mm
SINGLE_COL = 3.50    # 89 mm


def apply_ncs_style():
    """Configure matplotlib rcParams for compact Nature Computational Science figures."""
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "axes.unicode_minus": True,

        # Crisp Nature typography (compact yet highly legible at 100% print scale)
        "font.size": 7.0,
        "axes.titlesize": 7.4,
        "axes.titleweight": "medium",
        "axes.labelsize": 7.0,
        "axes.labelcolor": PALETTE["ink"],
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "legend.fontsize": 6.3,
        "legend.frameon": False,
        "legend.handlelength": 1.25,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.9,

        # Spines & ticks
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#263040",
        "axes.linewidth": 0.68,
        "axes.labelpad": 3.0,
        "axes.titlepad": 5.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.62,
        "ytick.major.width": 0.62,
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,

        # Lines & patches
        "lines.linewidth": 1.25,
        "lines.markersize": 3.8,
        "patch.linewidth": 0.60,

        # Editable vector output
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def panel_title(ax, letter, title, x_letter=-0.14, y=1.05, title_x=0.0):
    """Nature-style bold lowercase panel letter + tight title."""
    ax.text(
        x_letter, y, letter,
        transform=ax.transAxes,
        fontsize=9.0, fontweight="bold", color=PALETTE["ink"],
        va="bottom", ha="left", clip_on=False,
    )
    if title:
        ax.text(
            title_x, y, title,
            transform=ax.transAxes,
            fontsize=7.4, fontweight="medium", color=PALETTE["ink"],
            va="bottom", ha="left", clip_on=False,
        )


def style_axis(ax, zero_h=False, zero_v=False, grid_y=False, grid_x=False):
    """Apply crisp subtle reference lines and background grid."""
    if grid_y:
        ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.50, zorder=0)
        ax.set_axisbelow(True)
    if grid_x:
        ax.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.50, zorder=0)
        ax.set_axisbelow(True)
    if zero_h:
        ax.axhline(0, color=PALETTE["muted"], linestyle=(0, (3.0, 2.2)),
                   linewidth=0.70, zorder=1)
    if zero_v:
        ax.axvline(0, color=PALETTE["muted"], linestyle=(0, (3.0, 2.2)),
                   linewidth=0.70, zorder=1)


def beeswarm_offsets(values, width=0.10, n_bins=12):
    """Deterministic symmetric swarm offsets."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n <= 1:
        return np.zeros(n)
    vmin, vmax = np.nanmin(values), np.nanmax(values)
    if vmax == vmin:
        return np.linspace(-width * 0.55, width * 0.55, n)
    bins = np.linspace(vmin, vmax + 1e-9, n_bins + 1)
    bin_idx = np.digitize(values, bins) - 1
    offsets = np.zeros(n)
    for b in np.unique(bin_idx):
        idxs = np.where(bin_idx == b)[0]
        k = len(idxs)
        if k == 1:
            offsets[idxs[0]] = 0.0
        else:
            spread = min(width, width * (k / 5.5))
            pts = np.linspace(-spread, spread, k)
            order = np.argsort(np.abs(pts))
            offsets[idxs] = pts[order]
    return offsets


def draw_half_violin(ax, values, x_pos, side="left", width=0.22,
                     color="#52449C", alpha=0.22, edge_alpha=0.55, zorder=2):
    """Draw a sleek Nature-style vertical half-violin KDE."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 4 or np.std(vals) < 1e-9:
        return
    kde = gaussian_kde(vals, bw_method="scott")
    pad = 0.12 * (vals.max() - vals.min())
    y_grid = np.linspace(vals.min() - pad, vals.max() + pad, 120)
    dens = kde(y_grid)
    if dens.max() <= 0:
        return
    dens = dens / dens.max() * width
    sign = -1.0 if side == "left" else 1.0
    x_curve = x_pos + sign * dens
    ax.fill_betweenx(y_grid, x_pos, x_curve, facecolor=color, alpha=alpha,
                     edgecolor="none", zorder=zorder)
    ax.plot(x_curve, y_grid, color=color, alpha=edge_alpha, lw=0.75, zorder=zorder + 0.2)


def draw_rounded_card(ax, x, y, w, h, fc=None, ec=None, lw=0.68, radius=0.025,
                      zorder=2, accent_color=None, accent_w=0.012):
    """Draw a sleek rounded card with optional left accent stripe."""
    fc = fc or PALETTE["card_bg"]
    ec = ec or PALETTE["card_edge"]
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    if accent_color is not None:
        bar = FancyBboxPatch(
            (x, y), accent_w, h,
            boxstyle=f"round,pad=0.0,rounding_size={min(radius, accent_w/2)}",
            facecolor=accent_color, edgecolor="none", zorder=zorder + 0.5,
        )
        ax.add_patch(bar)
    return patch


def add_footnote(fig, text, x=0.02, y=0.008):
    """Subtle bottom footnote."""
    fig.text(x, y, text, fontsize=5.8, color=PALETTE["slate"],
             ha="left", va="bottom")


def save_figure(fig, name):
    """Save editable vector PDF and 300 DPI PNG."""
    pdf_path = os.path.join(OUT_ROOT, f"{name}.pdf")
    png_path = os.path.join(OUT_ROOT, f"{name}.png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path}")
    return pdf_path, png_path
