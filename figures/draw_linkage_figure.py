"""
Generate restrained, editorial Nature Computational Science Main Figure 4:
"Acquisition choices change accepted material comparisons"
  - Unified black typography (#161C26) throughout all panels
  - Clean white / soft neutral card styling (minimal color accents only where encoding data)
  - Editable Arial vector PDF (pdf.fonttype = 42) + 300 DPI PNG
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from ncs_style import (
    PALETTE, DATA_ROOT, OUT_ROOT, DOUBLE_COL,
    apply_ncs_style, panel_title, style_axis, save_figure,
)

INK = PALETTE["ink"]          # #161C26 (uniform crisp black)
BORDER = "#333D4B"            # crisp neutral border
LIGHT_BORDER = "#C8D0DC"      # subtle card border
CARD_BG = "#F6F8FA"           # very soft neutral fill
ARROW_COL = "#333D4B"         # clean neutral arrow


def _rounded_box(ax, x, y, w, h, fc, ec, lw=0.72, r=0.024, zorder=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _accent_stripe(ax, x, y, w, h, color, r=0.012, zorder=3):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=color, edgecolor="none", zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color=ARROW_COL, lw=0.88, zorder=4):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=3.8,head_width=2.2",
        color=color, linewidth=lw, mutation_scale=1.0, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_figure4_new():
    apply_ncs_style()
    base = os.path.join(DATA_ROOT, "Supplementary_Figure_6")
    df_b = pd.read_csv(os.path.join(base, "panel_b.csv"))
    df_c = pd.read_csv(os.path.join(base, "panel_c.csv"))

    sub = df_c[df_c["contrast"] == "primary_action_only_CV"].copy().sort_values("fold")
    added = (sub["det_added"] / sub["n_batches"]).to_numpy()
    removed = (sub["det_removed"] / sub["n_batches"]).to_numpy()
    flipped = (sub["det_accepted_orientation_flip"] / sub["n_batches"]).to_numpy()

    fig = plt.figure(figsize=(DOUBLE_COL, 2.72))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.48, 1.04, 1.28],
        wspace=0.28,
        left=0.015, right=0.985, top=0.87, bottom=0.14,
    )

    # =========================================================================
    # Panel a: Controlled action-only comparison (restrained editorial schematic)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    panel_title(ax_a, "a", "Controlled action-only comparison", x_letter=-0.01, y=1.05, title_x=0.06)

    # Subtle outer frame
    _rounded_box(ax_a, 0.01, 0.02, 0.98, 0.96, fc="#FFFFFF", ec=LIGHT_BORDER, lw=0.65, r=0.028, zorder=1)

    # 1. Shared LIBS splits (top)
    _rounded_box(ax_a, 0.045, 0.785, 0.91, 0.155, fc=CARD_BG, ec=BORDER, lw=0.68, r=0.022, zorder=2)
    ax_a.text(0.50, 0.890, "Shared LIBS splits (5 folds × 3 oxides × 56 contexts)",
              ha="center", va="center", fontsize=5.85, fontweight="bold", color=INK, zorder=4)
    ax_a.text(0.50, 0.822, "60 fit · 60 calibration · 30 test materials (435 pairs/batch)",
              ha="center", va="center", fontsize=5.45, color=INK, zorder=4)

    # 2. Fixed CV prediction heads (clean neutral box with subtle teal left stripe)
    _rounded_box(ax_a, 0.045, 0.555, 0.91, 0.155, fc="#FFFFFF", ec=BORDER, lw=0.82, r=0.022, zorder=2)
    _accent_stripe(ax_a, 0.045, 0.555, 0.016, 0.155, PALETTE["teal"], r=0.008, zorder=3)
    ax_a.text(0.51, 0.660, "CV-fitted prediction heads (held fixed)",
              ha="center", va="center", fontsize=6.05, fontweight="bold", color=INK, zorder=4)
    ax_a.text(0.51, 0.592, "Identical Repeat and Switch models in both branches",
              ha="center", va="center", fontsize=5.55, color=INK, zorder=4)

    _arrow(ax_a, 0.50, 0.783, 0.50, 0.713)

    # 3. Two action branches (clean white cards, thin left accent bars only, black text)
    _rounded_box(ax_a, 0.045, 0.275, 0.425, 0.195, fc="#FFFFFF", ec=BORDER, lw=0.72, r=0.022, zorder=2)
    _accent_stripe(ax_a, 0.045, 0.275, 0.015, 0.195, PALETTE["coral"], r=0.007, zorder=3)
    ax_a.text(0.265, 0.415, "Fixed-Ridge action",
              ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK, zorder=4)
    ax_a.text(0.265, 0.330, "Consistent e-BH (α = 0.1)\n→ Accepted set $S_{\\mathrm{fixed}}$",
              ha="center", va="center", fontsize=5.4, color=INK, linespacing=1.28, zorder=4)

    _rounded_box(ax_a, 0.530, 0.275, 0.425, 0.195, fc="#FFFFFF", ec=BORDER, lw=0.72, r=0.022, zorder=2)
    _accent_stripe(ax_a, 0.530, 0.275, 0.015, 0.195, PALETTE["indigo"], r=0.007, zorder=3)
    ax_a.text(0.750, 0.415, "CV-Ridge action",
              ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK, zorder=4)
    ax_a.text(0.750, 0.330, "Consistent e-BH (α = 0.1)\n→ Accepted set $S_{\\mathrm{CV}}$",
              ha="center", va="center", fontsize=5.4, color=INK, linespacing=1.28, zorder=4)

    _arrow(ax_a, 0.32, 0.553, 0.26, 0.473)
    _arrow(ax_a, 0.68, 0.553, 0.74, 0.473)
    ax_a.text(0.50, 0.513, "action\nonly", ha="center", va="center", fontsize=5.15,
              fontweight="bold", color=INK, linespacing=1.05, zorder=4)

    # 4. Downstream output box (bottom)
    _rounded_box(ax_a, 0.045, 0.050, 0.91, 0.150, fc=CARD_BG, ec=BORDER, lw=0.72, r=0.022, zorder=2)
    ax_a.text(0.50, 0.155, "Compare accepted test pairs ($S_{\\mathrm{fixed}}$ vs $S_{\\mathrm{CV}}$)",
              ha="center", va="center", fontsize=5.95, fontweight="bold", color=INK, zorder=4)

    # Small colored dots for legend correspondence + uniform black text
    ax_a.scatter([0.125], [0.092], s=14, marker="o", color=PALETTE["emerald"], edgecolor="none", zorder=5)
    ax_a.text(0.150, 0.092, "Added", ha="left", va="center", fontsize=5.65, color=INK, zorder=4)

    ax_a.scatter([0.365], [0.092], s=14, marker="o", color=PALETTE["coral"], edgecolor="none", zorder=5)
    ax_a.text(0.390, 0.092, "Removed", ha="left", va="center", fontsize=5.65, color=INK, zorder=4)

    ax_a.scatter([0.640], [0.092], s=14, marker="D", color=PALETTE["rose"], edgecolor="none", zorder=5)
    ax_a.text(0.665, 0.092, "Sign reversed", ha="left", va="center", fontsize=5.65, color=INK, zorder=4)

    _arrow(ax_a, 0.26, 0.273, 0.34, 0.203)
    _arrow(ax_a, 0.74, 0.273, 0.66, 0.203)

    # =========================================================================
    # Panel b: Training action transitions (restrained 2x2 matrix, black text)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(-0.74, 2.04)
    ax_b.set_ylim(-0.42, 2.26)
    ax_b.axis("off")
    panel_title(ax_b, "b", "Training action transitions", x_letter=-0.04, y=1.05, title_x=0.07)

    mat = np.array([
        [int(df_b.loc[0, "new_repeat"]), int(df_b.loc[0, "new_switch"])],
        [int(df_b.loc[1, "new_repeat"]), int(df_b.loc[1, "new_switch"])],
    ])
    total = mat.sum()  # 840
    changed = mat[0, 1] + mat[1, 0]  # 117

    # Headers in uniform black
    ax_b.text(1.00, 2.18, "CV-Ridge selected action", ha="center", va="center",
              fontsize=6.25, fontweight="bold", color=INK)
    ax_b.text(0.50, 1.98, "Repeat", ha="center", va="center", fontsize=6.0, color=INK)
    ax_b.text(1.50, 1.98, "Switch", ha="center", va="center", fontsize=6.0, color=INK)

    ax_b.text(-0.62, 0.92, "Fixed-Ridge action", ha="center", va="center", rotation=90,
              fontsize=6.25, fontweight="bold", color=INK)
    ax_b.text(-0.06, 1.40, "Repeat", ha="right", va="center", fontsize=6.0, color=INK)
    ax_b.text(-0.06, 0.44, "Switch", ha="right", va="center", fontsize=6.0, color=INK)

    # Subtle neutral-vs-shaded highlight (off-diagonal slightly shaded, crisp border, ALL black text)
    cell_specs = [
        (0, 0, 0.04, 0.96, "#FFFFFF", LIGHT_BORDER, 0.68, "unchanged"),
        (0, 1, 1.04, 0.96, "#ECEFF6", BORDER, 1.05, "Repeat → Switch"),
        (1, 0, 0.04, 0.00, "#ECEFF6", BORDER, 1.05, "Switch → Repeat"),
        (1, 1, 1.04, 0.00, "#FFFFFF", LIGHT_BORDER, 0.68, "unchanged"),
    ]
    for r_i, c_i, x0, y0, fc, ec, lw, lbl in cell_specs:
        val = mat[r_i, c_i]
        pct = 100.0 * val / total
        is_chg = (r_i != c_i)
        _rounded_box(ax_b, x0, y0, 0.92, 0.88, fc=fc, ec=ec, lw=lw, r=0.06, zorder=2)
        ax_b.text(x0 + 0.46, y0 + 0.57, f"{val}", ha="center", va="center",
                  fontsize=9.8 if is_chg else 8.8, fontweight="bold" if is_chg else "medium",
                  color=INK, zorder=3)
        ax_b.text(x0 + 0.46, y0 + 0.31, f"({pct:.1f}%)", ha="center", va="center",
                  fontsize=5.9, color=INK, zorder=3)
        ax_b.text(x0 + 0.46, y0 + 0.13, lbl, ha="center", va="center",
                  fontsize=4.8, fontweight="bold" if is_chg else "normal",
                  color=INK, zorder=3)

    # Bottom summary pill
    _rounded_box(ax_b, 0.02, -0.38, 1.96, 0.27, fc=CARD_BG, ec=BORDER, lw=0.70, r=0.055, zorder=2)
    ax_b.text(1.00, -0.245, f"Changed: {changed} / {total} ({100*changed/total:.1f}%)",
              ha="center", va="center", fontsize=5.8, fontweight="bold", color=INK, zorder=3)

    # =========================================================================
    # Panel c: Action-only accepted-set changes (clean white axes, black text)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[0, 2],
        width_ratios=[1.65, 1.0],
        wspace=0.40,
    )
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    panel_title(ax_c1, "c", "Action-only accepted-set changes", x_letter=-0.30, y=1.05, title_x=-0.14)

    offsets = np.array([-0.11, -0.055, 0.0, 0.055, 0.11])

    # --- c1: Added & Removed ---
    cats_1 = [
        (0, added, PALETTE["emerald"], "#DDF0EA"),
        (1, removed, PALETTE["coral"], "#F9E2DC"),
    ]
    for xpos, vals, col, col_lt in cats_1:
        mean_v = float(np.mean(vals))
        ax_c1.bar(
            xpos, mean_v, width=0.50, color=col_lt, edgecolor=col,
            linewidth=0.88, zorder=2,
        )
        ax_c1.hlines(mean_v, xpos - 0.25, xpos + 0.25, colors=INK, lw=1.35, zorder=4)
        ax_c1.scatter(
            xpos + offsets, vals, s=20, color=col, edgecolor="#FFFFFF",
            linewidth=0.60, zorder=5,
        )
        ax_c1.text(
            xpos, max(vals) + 0.65, f"{mean_v:.1f}",
            ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=INK,
        )

    ax_c1.set_xlim(-0.55, 1.55)
    ax_c1.set_ylim(0, 13.6)
    ax_c1.set_xticks([0, 1])
    ax_c1.set_xticklabels(["Added", "Removed"], fontsize=6.5, color=INK)
    ax_c1.set_ylabel("Pairs per 435-pair batch", fontsize=6.8, color=INK)
    ax_c1.set_yticks([0, 3, 6, 9, 12])
    ax_c1.tick_params(axis="both", colors=INK)
    style_axis(ax_c1, grid_y=True)

    # --- c2: Accepted sign reversed (clean white axis, separate magnified scale) ---
    mean_f = float(np.mean(flipped))
    ax_c2.bar(
        0, mean_f, width=0.46, color="#F3DCE4", edgecolor=PALETTE["rose"],
        linewidth=0.92, zorder=2,
    )
    ax_c2.hlines(mean_f, -0.23, 0.23, colors=INK, lw=1.35, zorder=4)
    ax_c2.scatter(
        offsets * 0.95, flipped, s=22, marker="D", color=PALETTE["rose"],
        edgecolor="#FFFFFF", linewidth=0.60, zorder=5,
    )
    ax_c2.text(
        0, max(flipped) + 0.10, f"{mean_f:.2f}",
        ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=INK,
    )

    ax_c2.set_xlim(-0.52, 0.52)
    ax_c2.set_ylim(0, 2.05)
    ax_c2.set_xticks([0])
    ax_c2.set_xticklabels(["Sign\nreversed"], fontsize=6.5, color=INK)
    ax_c2.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_c2.tick_params(axis="both", colors=INK)
    style_axis(ax_c2, grid_y=True)

    out_pdf, out_png = save_figure(fig, "Figure_4")
    print("Saved:", out_pdf, out_png)


if __name__ == "__main__":
    draw_figure4_new()
