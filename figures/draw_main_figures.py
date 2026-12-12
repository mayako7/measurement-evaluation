"""
Compact, high-density Nature Computational Science redesign of Main Figures 1–6.
Completely independent multi-column editorial layouts with raincloud half-violins,
solid white-stroked markers, shaded spectra, shared axes, and tight spacing.
Reads directly from verified source_data CSVs without altering any data.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

from ncs_style import (
    DATA_ROOT, PALETTE, DOUBLE_COL,
    apply_ncs_style, panel_title, style_axis,
    beeswarm_offsets, draw_half_violin, draw_rounded_card,
    add_footnote, save_figure,
)


def load_csv(fig_name, panel_name):
    return pd.read_csv(os.path.join(DATA_ROOT, fig_name, f"{panel_name}.csv"))


def _raincloud_slope(ax, y0, y1, x0_c=0.0, x1_c=1.0,
                     c0=PALETTE["coral"], c0_dk=PALETTE["coral_dk"],
                     c1=PALETTE["indigo"], c1_dk=PALETTE["indigo_dk"],
                     violin_w=0.23, jitter_w=0.042, dot_s=13,
                     annotate_medians=False):
    """Nature-style paired slope + outer half-violins + solid white-stroked dots + IQR/median."""
    n = len(y0)
    # Outer half-violins
    draw_half_violin(ax, y0, x0_c - 0.06, side="left", width=violin_w, color=c0, alpha=0.22, edge_alpha=0.55)
    draw_half_violin(ax, y1, x1_c + 0.06, side="right", width=violin_w, color=c1, alpha=0.22, edge_alpha=0.55)

    off0 = beeswarm_offsets(y0, width=jitter_w, n_bins=11)
    off1 = beeswarm_offsets(y1, width=jitter_w, n_bins=11)
    x0 = x0_c + off0
    x1 = x1_c + off1

    # Paired connectors
    for i in range(n):
        ax.plot([x0[i], x1[i]], [y0[i], y1[i]],
                color=PALETTE["connector"], lw=0.45, alpha=0.55, zorder=1)

    # Solid jewel markers with crisp white borders
    ax.scatter(x0, y0, s=dot_s, facecolor=c0, edgecolor="white",
               linewidth=0.38, alpha=0.88, zorder=3)
    ax.scatter(x1, y1, s=dot_s, facecolor=c1, edgecolor="white",
               linewidth=0.38, alpha=0.88, zorder=3)

    # IQR thick stem + median bar
    for xc, ys, col_dk in [(x0_c, y0, c0_dk), (x1_c, y1, c1_dk)]:
        q25, med, q75 = np.percentile(ys, [25, 50, 75])
        ax.plot([xc, xc], [q25, q75], color=col_dk, lw=1.6, zorder=4)
        ax.plot([xc - 0.11, xc + 0.11], [med, med], color=col_dk, lw=2.0,
                solid_capstyle="round", zorder=5)

    if annotate_medians:
        m0, m1 = np.median(y0), np.median(y1)
        ax.text(x0_c - 0.14, m0 - 0.35, f"{m0:+.2f}".replace("-", "−"),
                ha="right", va="top", fontsize=6.6, fontweight="bold", color=c0_dk)
        ax.text(x1_c + 0.14, m1 + 0.35, f"{m1:+.2f}",
                ha="left", va="bottom", fontsize=6.6, fontweight="bold", color=c1_dk)


# =============================================================================
# FIGURE 1  (Full-width rich 4-step graphical workflow + compact 2-row data grid)
# Row 0: a (full-width 4-step illustrated Nature workflow schematic)
# Row 1: b (LIBS spectra 52%) | c (LIBS 60/60 refits 48%)
# Row 2: d (3 oxide targets 48%) | e (Raman 26%) | f (Sugarcane 26%)
# =============================================================================
def draw_figure_1():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 6.45))

    gs_a = gridspec.GridSpec(
        1, 1, figure=fig,
        left=0.030, right=0.985, top=0.955, bottom=0.655,
    )
    gs_mid = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.15, 1.0],
        left=0.072, right=0.985, top=0.585, bottom=0.355, wspace=0.28,
    )
    gs_bot = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.82, 0.96, 0.96],
        left=0.072, right=0.985, top=0.275, bottom=0.062, wspace=0.28,
    )

    # --- Panel a: Rich 4-step Nature Computational Science workflow schematic ---
    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")

    panel_title(ax_a, "a", "Two-stage attribution and reliability framework for paired-condition measurements",
                x_letter=0.0, y=1.01, title_x=0.025)

    # Helper to draw a mini stylized spectrum waveform inside a box
    def draw_mini_spectrum(ax, x0, y0, w, h, color, seed=1, peaks=None):
        xs = np.linspace(0, 1, 80)
        ys = 0.10 + 0.08 * np.sin(xs * 6.0 + seed)
        if peaks is None:
            peaks = [(0.18, 0.85, 0.028), (0.36, 0.62, 0.035), (0.64, 0.48, 0.045), (0.84, 0.30, 0.03)]
        for px, ph, pw in peaks:
            ys += ph * np.exp(-0.5 * ((xs - px) / pw) ** 2)
        ys = np.clip(ys / ys.max(), 0, 1)
        xp = x0 + xs * w
        yp = y0 + ys * h
        ax.fill_between(xp, y0, yp, color=color, alpha=0.18, zorder=3)
        ax.plot(xp, yp, color=color, lw=0.85, zorder=4)
        ax.plot([x0, x0 + w], [y0, y0], color=PALETTE["slate"], lw=0.45, zorder=3)

    # Helper to draw a horizontal vector of colored feature tiles
    def draw_feature_tiles(ax, x0, y0, w, h, colors, n_tiles=5):
        gap = 0.0025
        tw = (w - gap * (n_tiles - 1)) / n_tiles
        for i in range(n_tiles):
            c = colors[i % len(colors)]
            ax.add_patch(plt.Rectangle(
                (x0 + i * (tw + gap), y0), tw, h,
                facecolor=c, edgecolor="white", linewidth=0.4, zorder=4,
            ))

    # Step header banners with chevron arrows between 4 stages
    step_xs = [0.00, 0.235, 0.515, 0.765]
    step_ws = [0.215, 0.260, 0.230, 0.235]
    step_titles = [
        ("1. Fixed paired records", PALETTE["teal_dk"]),
        ("2. Acquisition action (+1 obs.)", PALETTE["ink"]),
        ("3. Stage 1: Attribution", PALETTE["coral_dk"]),
        ("4. Stage 2: Reliability", PALETTE["indigo_dk"]),
    ]
    for sx, sw, (stitle, scol) in zip(step_xs, step_ws, step_titles):
        ax_a.text(sx + sw / 2, 0.94, stitle, ha="center", va="center",
                  fontsize=6.5, fontweight="bold", color=scol)

    # Vertical dashed dividers & top chevron arrows between steps
    for div_x in [0.225, 0.505, 0.755]:
        ax_a.plot([div_x, div_x], [0.04, 0.87], color=PALETTE["card_edge"],
                  linestyle=(0, (3, 2.5)), lw=0.85, zorder=1)
        ax_a.text(div_x, 0.94, "»", ha="center", va="center",
                  fontsize=10.5, fontweight="bold", color=PALETTE["slate"])

    # ---- STEP 1: Fixed paired records ----
    draw_rounded_card(ax_a, 0.005, 0.06, 0.205, 0.80,
                      fc=PALETTE["card_bg"], ec=PALETTE["card_edge"], lw=0.7, radius=0.025)
    # Initial A1 card with mini spectrum
    draw_rounded_card(ax_a, 0.018, 0.50, 0.179, 0.31,
                      fc="white", ec=PALETTE["teal"], lw=0.75, radius=0.02)
    ax_a.text(0.028, 0.765, "Condition A", ha="left", va="center",
              fontsize=5.8, fontweight="bold", color=PALETTE["teal_dk"])
    ax_a.text(0.188, 0.765, "$A_1, A_2$", ha="right", va="center",
              fontsize=5.7, color=PALETTE["slate"])
    draw_mini_spectrum(ax_a, 0.028, 0.535, 0.158, 0.18, PALETTE["teal"], seed=1)

    # Condition B1 card with mini spectrum
    draw_rounded_card(ax_a, 0.018, 0.14, 0.179, 0.31,
                      fc="white", ec=PALETTE["indigo"], lw=0.75, radius=0.02)
    ax_a.text(0.028, 0.405, "Condition B", ha="left", va="center",
              fontsize=5.8, fontweight="bold", color=PALETTE["indigo_dk"])
    ax_a.text(0.188, 0.405, "$B_1$", ha="right", va="center",
              fontsize=5.7, color=PALETTE["slate"])
    draw_mini_spectrum(
        ax_a, 0.028, 0.175, 0.158, 0.18, PALETTE["indigo"], seed=3,
        peaks=[(0.14, 0.45, 0.03), (0.42, 0.90, 0.026), (0.58, 0.55, 0.035), (0.78, 0.70, 0.032)],
    )
    ax_a.text(0.107, 0.095, "Same material cohort", ha="center", va="center",
              fontsize=5.5, style="italic", color=PALETTE["slate"])

    # ---- STEP 2: Acquisition action fork ----
    # Shared Initial A1 anchor pill
    draw_rounded_card(ax_a, 0.240, 0.36, 0.068, 0.26,
                      fc=PALETTE["teal_lt"], ec=PALETTE["teal"], lw=0.8, radius=0.02)
    ax_a.text(0.274, 0.53, "Initial", ha="center", va="center",
              fontsize=5.6, color=PALETTE["teal_dk"])
    ax_a.text(0.274, 0.43, "$A_1$", ha="center", va="center",
              fontsize=7.6, fontweight="bold", color=PALETTE["teal_dk"])

    # Top action card: Repeat A2 -> Average(A1, A2)
    draw_rounded_card(ax_a, 0.332, 0.52, 0.162, 0.34,
                      fc=PALETTE["coral_lt"], ec=PALETTE["coral"], lw=0.75, radius=0.02)
    ax_a.text(0.413, 0.805, "Repeat $A_2$", ha="center", va="center",
              fontsize=6.1, fontweight="bold", color=PALETTE["coral_dk"])
    ax_a.text(0.413, 0.695, r"Average $\frac{1}{2}(A_1 + A_2)$", ha="center", va="center",
              fontsize=5.6, color=PALETTE["ink"])
    draw_feature_tiles(ax_a, 0.348, 0.56, 0.130, 0.075,
                       ["#E88873", "#D95338", "#F1A998", "#C4452B", "#E88873", "#D95338"], n_tiles=6)

    # Bottom action card: Second condition B1 -> Concatenate [A1 | B1]
    draw_rounded_card(ax_a, 0.332, 0.12, 0.162, 0.34,
                      fc=PALETTE["indigo_lt"], ec=PALETTE["indigo"], lw=0.75, radius=0.02)
    ax_a.text(0.413, 0.405, "Second condition $B_1$", ha="center", va="center",
              fontsize=6.1, fontweight="bold", color=PALETTE["indigo_dk"])
    ax_a.text(0.413, 0.295, "Concatenate $[A_1 \\,|\\, B_1]$", ha="center", va="center",
              fontsize=5.6, color=PALETTE["ink"])
    # Dual-block feature tiles (teal A + indigo B)
    draw_feature_tiles(ax_a, 0.344, 0.16, 0.064, 0.075,
                       ["#186F99", "#4A9BC2", "#186F99"], n_tiles=3)
    draw_feature_tiles(ax_a, 0.418, 0.16, 0.064, 0.075,
                       ["#52449C", "#7C6EC4", "#52449C"], n_tiles=3)
    ax_a.text(0.413, 0.197, "+", ha="center", va="center", fontsize=6.5, fontweight="bold", color=PALETTE["ink"])

    # Arrows from Step 1 -> Initial A1 -> Fork
    arr_s = dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=PALETTE["slate"], lw=0.85)
    ax_a.annotate("", xy=(0.238, 0.49), xytext=(0.212, 0.49), arrowprops=arr_s)
    ax_a.annotate("", xy=(0.330, 0.67), xytext=(0.309, 0.54), arrowprops=arr_s)
    ax_a.annotate("", xy=(0.330, 0.30), xytext=(0.309, 0.44), arrowprops=arr_s)
    ax_a.text(0.365, 0.065, "Same paired fitting support", ha="center", va="center",
              fontsize=5.5, style="italic", color=PALETTE["slate"])

    # ---- STEP 3: Stage 1 · Attribution ----
    draw_rounded_card(ax_a, 0.518, 0.06, 0.225, 0.80,
                      fc="#FDF7F5", ec=PALETTE["coral"], lw=0.75, radius=0.025)
    # Predictor & coordinate block
    draw_rounded_card(ax_a, 0.530, 0.54, 0.201, 0.27,
                      fc="white", ec=PALETTE["card_edge"], lw=0.65, radius=0.018)
    ax_a.text(0.630, 0.745, "Predictor & coordinates", ha="center", va="center",
              fontsize=5.8, fontweight="bold", color=PALETTE["ink"])
    ax_a.text(0.630, 0.625, "Fixed vs. CV Ridge\nOriginal vs. scaled PCs",
              ha="center", va="center", fontsize=5.4, color=PALETTE["slate"], linespacing=1.25)

    # Mini reversal contrast graphic inside Step 3
    draw_rounded_card(ax_a, 0.530, 0.12, 0.201, 0.35,
                      fc="white", ec=PALETTE["card_edge"], lw=0.65, radius=0.018)
    ax_a.text(0.630, 0.425, "Directional contrast", ha="center", va="center",
              fontsize=5.6, fontweight="bold", color=PALETTE["ink"])
    # Mini zero line + flipped dots
    ax_a.plot([0.545, 0.715], [0.27, 0.27], color=PALETTE["muted"], linestyle="--", lw=0.6, zorder=3)
    for dy0, dy1 in [(-0.07, 0.06), (-0.09, 0.04), (-0.05, 0.08)]:
        ax_a.plot([0.585, 0.675], [0.27 + dy0, 0.27 + dy1], color=PALETTE["connector"], lw=0.65, zorder=3)
    ax_a.scatter([0.585]*3, [0.20, 0.18, 0.22], s=14, facecolor=PALETTE["coral"], edgecolor="white", lw=0.4, zorder=4)
    ax_a.scatter([0.675]*3, [0.33, 0.31, 0.35], s=14, facecolor=PALETTE["indigo"], edgecolor="white", lw=0.4, zorder=4)
    ax_a.text(0.585, 0.145, "−", ha="center", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["coral_dk"])
    ax_a.text(0.675, 0.145, "+", ha="center", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["indigo_dk"])

    ax_a.annotate("", xy=(0.630, 0.475), xytext=(0.630, 0.535), arrowprops=arr_s)
    ax_a.annotate("", xy=(0.517, 0.67), xytext=(0.495, 0.67), arrowprops=arr_s)
    ax_a.annotate("", xy=(0.517, 0.30), xytext=(0.495, 0.30), arrowprops=arr_s)

    # ---- STEP 4: Stage 2 · Reliability ----
    draw_rounded_card(ax_a, 0.768, 0.06, 0.227, 0.80,
                      fc="#F6F5FC", ec=PALETTE["indigo"], lw=0.75, radius=0.025)
    # Error-target calibration pill
    draw_rounded_card(ax_a, 0.780, 0.56, 0.203, 0.25,
                      fc="white", ec=PALETTE["card_edge"], lw=0.65, radius=0.018)
    ax_a.text(0.881, 0.745, "Error-target control", ha="center", va="center",
              fontsize=5.8, fontweight="bold", color=PALETTE["indigo_dk"])
    ax_a.text(0.881, 0.630, "FWER · e-BH / U-eBH FDR\nDisjoint-pair intervals",
              ha="center", va="center", fontsize=5.3, color=PALETTE["slate"], linespacing=1.25)

    # Mini physical-unit interval acceptance graphic
    draw_rounded_card(ax_a, 0.780, 0.12, 0.203, 0.37,
                      fc="white", ec=PALETTE["card_edge"], lw=0.65, radius=0.018)
    ax_a.text(0.881, 0.440, "Physical-unit decision", ha="center", va="center",
              fontsize=5.6, fontweight="bold", color=PALETTE["ink"])
    # Gray threshold band + vertical zero
    ax_a.add_patch(plt.Rectangle((0.835, 0.15), 0.022, 0.23, fc=PALETTE["band"], ec="none", zorder=2))
    ax_a.plot([0.846, 0.846], [0.15, 0.38], color=PALETTE["muted"], linestyle="--", lw=0.6, zorder=3)
    # Accepted example (clear of band)
    ax_a.errorbar([0.922], [0.33], xerr=0.032, fmt="D", ms=3.2, color=PALETTE["emerald"],
                  mfc=PALETTE["emerald"], mec="white", mew=0.4, elinewidth=1.0, capsize=1.8, zorder=4)
    ax_a.text(0.790, 0.33, "Accept", ha="left", va="center", fontsize=5.2, fontweight="bold", color=PALETTE["emerald_dk"])
    # Abstained example (crosses band)
    ax_a.errorbar([0.858], [0.21], xerr=0.032, fmt="D", ms=3.2, color=PALETTE["rose"],
                  mfc="white", mec=PALETTE["rose"], mew=0.8, elinewidth=1.0, capsize=1.8, zorder=4)
    ax_a.text(0.790, 0.21, "Abstain", ha="left", va="center", fontsize=5.2, fontweight="bold", color=PALETTE["rose_dk"])

    ax_a.annotate("", xy=(0.881, 0.495), xytext=(0.881, 0.555), arrowprops=arr_s)
    ax_a.annotate("", xy=(0.767, 0.49), xytext=(0.744, 0.49), arrowprops=arr_s)

    # --- Panel b: Measured LIBS spectra (shaded area under curve) ---
    ax_b = fig.add_subplot(gs_mid[0, 0])
    df_b = load_csv("Figure_1", "panel_b")
    for cond, label, col, fill_a in [
        ("earth|3mj", "Earth 3 mJ", PALETTE["teal"], 0.14),
        ("mars|9mj",  "Mars 9 mJ",  PALETTE["indigo"], 0.10),
    ]:
        sub = df_b[df_b["condition"] == cond].sort_values("spectral_coordinate")
        ax_b.fill_between(sub["spectral_coordinate"], 0, sub["display_normalized_signal"],
                          color=col, alpha=fill_a, zorder=1)
        ax_b.plot(sub["spectral_coordinate"], sub["display_normalized_signal"],
                  color=col, lw=0.72, label=label, zorder=2)
    ax_b.set_xlim(df_b["spectral_coordinate"].min(), df_b["spectral_coordinate"].max())
    ax_b.set_ylim(-0.02, 1.06)
    ax_b.set_yticks([0.0, 0.5, 1.0])
    ax_b.set_xticks([300, 400, 500, 600, 700, 800])
    ax_b.set_xlabel("Wavelength (nm)")
    ax_b.set_ylabel("Response / peak")
    style_axis(ax_b, grid_y=True)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white",
                edgecolor=PALETTE["card_edge"], framealpha=0.92, borderpad=0.25)
    panel_title(ax_b, "b", "Representative LIBS spectra", x_letter=-0.14, y=1.06)

    # --- Panel c: LIBS all 60 refits reverse ---
    ax_c = fig.add_subplot(gs_mid[0, 1])
    df_c = load_csv("Figure_1", "panel_c")
    piv_c = df_c.pivot(index="repetition", columns="model", values="value").dropna()
    _raincloud_slope(ax_c, piv_c["ridge10"].values, piv_c["ridge_cv6"].values,
                     annotate_medians=True)
    ax_c.set_xlim(-0.56, 1.56)
    ax_c.set_ylim(-3.6, 2.7)
    ax_c.set_yticks([-2, 0, 2])
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Fixed Ridge", "CV Ridge"])
    ax_c.set_ylabel("Second − repeat (pp)")
    style_axis(ax_c, zero_h=True, grid_y=True)
    panel_title(ax_c, "c", "LIBS accuracy contrast (60/60 flip)", x_letter=-0.16, y=1.06)

    # --- Panel d: Oxide targets decomposition ---
    ax_d = fig.add_subplot(gs_bot[0, 0])
    df_d = load_csv("Figure_1", "panel_d")
    targets = [("K2O", r"K$_2$O"), ("Na2O", r"Na$_2$O"), ("P2O5", r"P$_2$O$_5$")]
    centers = [0.0, 1.55, 3.10]
    dx = 0.27

    for idx, (tkey, tlabel) in enumerate(targets):
        sub = df_d[df_d["task"] == tkey].sort_values("repetition")
        y0, y1 = sub["ridge10"].values, sub["ridge_cv6"].values
        cx = centers[idx]
        _raincloud_slope(ax_d, y0, y1, x0_c=cx - dx, x1_c=cx + dx,
                         violin_w=0.19, jitter_w=0.032, dot_s=10)
        n_rev = int(np.sum((y0 * y1) < 0))
        ax_d.text(cx, 4.65, f"{n_rev}/60", ha="center", va="center",
                  fontsize=6.3, fontweight="bold", color=PALETTE["ink"],
                  bbox=dict(boxstyle="round,pad=0.20", facecolor=PALETTE["card_bg"],
                            edgecolor=PALETTE["card_edge"], lw=0.55))

    ax_d.set_xlim(-0.68, 3.78)
    ax_d.set_ylim(-5.5, 5.5)
    ax_d.set_yticks([-5.0, -2.5, 0.0, 2.5, 5.0])
    ax_d.set_xticks(centers)
    ax_d.set_xticklabels([t[1] for t in targets], fontsize=7.0)
    ax_d.set_ylabel("Difference (pp)")
    style_axis(ax_d, zero_h=True, grid_y=True)

    leg_d = [
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=PALETTE["coral"],
               mec="white", mew=0.5, label="Fixed Ridge"),
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=PALETTE["indigo"],
               mec="white", mew=0.5, label="CV Ridge"),
    ]
    ax_d.legend(handles=leg_d, loc="lower right", ncol=2, frameon=True,
                facecolor="white", edgecolor=PALETTE["card_edge"], framealpha=0.92,
                borderpad=0.22)
    panel_title(ax_d, "d", "LIBS oxide-target decomposition",
                x_letter=-0.12, y=1.06)

    # --- Panel e: Raman ---
    ax_e = fig.add_subplot(gs_bot[0, 1])
    df_e = load_csv("Figure_1", "panel_e")
    piv_e = df_e.pivot(index="repetition", columns="model", values="value").dropna()
    _raincloud_slope(ax_e, piv_e["ridge10"].values, piv_e["ridge_cv6"].values,
                     violin_w=0.22, jitter_w=0.04, dot_s=11)
    ax_e.set_xlim(-0.50, 1.50)
    ax_e.set_ylim(-4.2, 9.2)
    ax_e.set_yticks([0, 5])
    ax_e.set_xticks([0, 1])
    ax_e.set_xticklabels(["Fixed Ridge", "CV Ridge"])
    ax_e.set_ylabel("Difference (pp)")
    style_axis(ax_e, zero_h=True, grid_y=True)
    panel_title(ax_e, "e", "Raman contrast", x_letter=-0.22, y=1.06)

    # --- Panel f: Sugarcane ---
    ax_f = fig.add_subplot(gs_bot[0, 2])
    df_f = load_csv("Figure_1", "panel_f")
    piv_f = df_f.pivot(index="repetition", columns="model", values="value").dropna()
    _raincloud_slope(ax_f, piv_f["ridge10"].values, piv_f["ridge_cv6"].values,
                     violin_w=0.22, jitter_w=0.04, dot_s=11)
    ax_f.set_xlim(-0.50, 1.50)
    ax_f.set_ylim(-11.5, 10.2)
    ax_f.set_yticks([-10, -5, 0, 5, 10])
    ax_f.set_xticks([0, 1])
    ax_f.set_xticklabels(["Fixed Ridge", "CV Ridge"])
    ax_f.set_ylabel("Difference (pp)")
    style_axis(ax_f, zero_h=True, grid_y=True)
    panel_title(ax_f, "f", "Sugarcane contrast", x_letter=-0.22, y=1.06)

    save_figure(fig, "Figure_1")


# =============================================================================
# FIGURE 2  (Visual geometric schematic in a + 4-col middle row + 5-fold strip)
# =============================================================================
def draw_figure_2():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 5.55))

    gs_top = gridspec.GridSpec(1, 1, figure=fig, left=0.035, right=0.985, top=0.955, bottom=0.715)
    gs_mid = gridspec.GridSpec(
        1, 4, figure=fig, width_ratios=[0.85, 0.85, 1.15, 1.15],
        left=0.072, right=0.985, top=0.635, bottom=0.355, wspace=0.30,
    )
    gs_bot = gridspec.GridSpec(1, 1, figure=fig, left=0.185, right=0.925, top=0.235, bottom=0.075)

    # --- Panel a: Rich visual-geometric schematic of the two Ridge identities ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    panel_title(ax_a, "a", "Matched-information Ridge identities",
                x_letter=0.0, y=1.02, title_x=0.025)

    arr_s = dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=PALETTE["slate"], lw=0.85)

    # ---- LEFT CARD: Feature duplication control ----
    draw_rounded_card(ax_a, 0.005, 0.04, 0.478, 0.92,
                      fc="#FDF7F5", ec=PALETTE["coral"], lw=0.78, radius=0.03)
    ax_a.text(0.024, 0.85, "1. Feature duplication control", ha="left", va="center",
              fontsize=6.6, fontweight="bold", color=PALETTE["coral_dk"])
    ax_a.text(0.465, 0.85, "Same information · scaled kernel", ha="right", va="center",
              fontsize=5.6, style="italic", color=PALETTE["slate"])

    # Visual: [A] -> [A | A] feature tiles
    def _tiles(x0, y0, w, h, cols):
        gap = 0.0025
        tw = (w - gap * (len(cols) - 1)) / len(cols)
        for i, c in enumerate(cols):
            ax_a.add_patch(plt.Rectangle((x0 + i * (tw + gap), y0), tw, h,
                                         fc=c, ec="white", lw=0.4, zorder=4))

    draw_rounded_card(ax_a, 0.022, 0.42, 0.105, 0.31, fc="white", ec=PALETTE["card_edge"], lw=0.6, radius=0.018)
    ax_a.text(0.074, 0.65, "Repeat $A$", ha="center", va="center", fontsize=5.6, fontweight="bold", color=PALETTE["ink"])
    _tiles(0.032, 0.47, 0.085, 0.11, ["#D95338", "#E88873", "#C4452B", "#E88873"])

    ax_a.annotate("", xy=(0.156, 0.575), xytext=(0.130, 0.575), arrowprops=arr_s)

    draw_rounded_card(ax_a, 0.160, 0.42, 0.175, 0.31, fc="white", ec=PALETTE["coral"], lw=0.7, radius=0.018)
    ax_a.text(0.247, 0.65, "Duplicated $[A \\,|\\, A]$", ha="center", va="center", fontsize=5.6, fontweight="bold", color=PALETTE["coral_dk"])
    _tiles(0.170, 0.47, 0.072, 0.11, ["#D95338", "#E88873", "#C4452B"])
    _tiles(0.252, 0.47, 0.072, 0.11, ["#D95338", "#E88873", "#C4452B"])
    ax_a.text(0.247, 0.525, "+", ha="center", va="center", fontsize=6.2, fontweight="bold", color=PALETTE["ink"])

    # Penalty matching badge on right of left card
    ax_a.annotate("", xy=(0.362, 0.575), xytext=(0.338, 0.575), arrowprops=arr_s)
    draw_rounded_card(ax_a, 0.365, 0.42, 0.102, 0.31, fc=PALETTE["amber_lt"], ec=PALETTE["amber"], lw=0.7, radius=0.018)
    ax_a.text(0.416, 0.63, r"Match $2\alpha$", ha="center", va="center", fontsize=5.8, fontweight="bold", color=PALETTE["amber_dk"])
    ax_a.text(0.416, 0.49, "Gain = 0", ha="center", va="center", fontsize=5.5, color=PALETTE["ink"])

    # Formula pill at bottom of left card
    draw_rounded_card(ax_a, 0.022, 0.11, 0.445, 0.23, fc="white", ec=PALETTE["card_edge"], lw=0.6, radius=0.018)
    ax_a.text(0.245, 0.225, r"$H(2K,\;\alpha) = H(K,\;\alpha / 2)$   $\longrightarrow$   restores repeat predictions",
              ha="center", va="center", fontsize=6.4, color=PALETTE["ink"])

    # ---- RIGHT CARD: Invertible coordinate transform (PCA ellipse -> unit circle) ----
    draw_rounded_card(ax_a, 0.517, 0.04, 0.478, 0.92,
                      fc="#F6F5FC", ec=PALETTE["indigo"], lw=0.78, radius=0.03)
    ax_a.text(0.536, 0.85, "2. Invertible coordinate transform", ha="left", va="center",
              fontsize=6.6, fontweight="bold", color=PALETTE["indigo_dk"])
    ax_a.text(0.978, 0.85, "Same span · altered shrinkage", ha="right", va="center",
              fontsize=5.6, style="italic", color=PALETTE["slate"])

    # Mini ellipse (Original PCs: anisotropic variance)
    draw_rounded_card(ax_a, 0.534, 0.40, 0.165, 0.35, fc="white", ec=PALETTE["indigo"], lw=0.7, radius=0.018)
    ax_a.text(0.616, 0.695, "Original PCs", ha="center", va="center", fontsize=5.6, fontweight="bold", color=PALETTE["indigo_dk"])
    th = np.linspace(0, 2 * np.pi, 80)
    cx1, cy1 = 0.616, 0.525
    # Axes cross
    ax_a.plot([cx1 - 0.068, cx1 + 0.068], [cy1, cy1], color=PALETTE["grid"], lw=0.7, zorder=2)
    ax_a.plot([cx1, cx1], [cy1 - 0.095, cy1 + 0.095], color=PALETTE["grid"], lw=0.7, zorder=2)
    # Elongated ellipse (PC1 >> PC2)
    ex1, ey1 = cx1 + 0.058 * np.cos(th), cy1 + 0.042 * np.sin(th)
    ax_a.fill(ex1, ey1, facecolor=PALETTE["indigo_lt"], edgecolor=PALETTE["indigo"], lw=0.95, zorder=3)
    # Isotropic Ridge penalty circle dashed
    rx1, ry1 = cx1 + 0.028 * np.cos(th), cy1 + 0.068 * np.sin(th)
    ax_a.plot(rx1, ry1, color=PALETTE["coral"], linestyle="--", lw=0.75, zorder=4)
    ax_a.text(cx1 + 0.042, cy1 - 0.078, "PC1", fontsize=4.8, color=PALETTE["slate"], ha="center")

    # Transform arrow X -> XT
    ax_a.annotate("", xy=(0.752, 0.575), xytext=(0.703, 0.575), arrowprops=arr_s)
    ax_a.text(0.727, 0.645, r"$X \to XT$", ha="center", va="center", fontsize=5.8, fontweight="bold", color=PALETTE["ink"])

    # Mini unit circle (Scaled PCs: unit variance)
    draw_rounded_card(ax_a, 0.755, 0.40, 0.165, 0.35, fc="white", ec=PALETTE["emerald"], lw=0.7, radius=0.018)
    ax_a.text(0.837, 0.695, "Scaled PCs", ha="center", va="center", fontsize=5.6, fontweight="bold", color=PALETTE["emerald_dk"])
    cx2, cy2 = 0.837, 0.525
    ax_a.plot([cx2 - 0.068, cx2 + 0.068], [cy2, cy2], color=PALETTE["grid"], lw=0.7, zorder=2)
    ax_a.plot([cx2, cx2], [cy2 - 0.095, cy2 + 0.095], color=PALETTE["grid"], lw=0.7, zorder=2)
    # Isotropic unit circle (aspect corrected visually: fig is ~7.1 x 1.33 in, ratio ~5.3)
    ex2, ey2 = cx2 + 0.032 * np.cos(th), cy2 + 0.078 * np.sin(th)
    ax_a.fill(ex2, ey2, facecolor=PALETTE["emerald_lt"], edgecolor=PALETTE["emerald"], lw=0.95, zorder=3)
    rx2, ry2 = cx2 + 0.024 * np.cos(th), cy2 + 0.058 * np.sin(th)
    ax_a.plot(rx2, ry2, color=PALETTE["coral"], linestyle="--", lw=0.75, zorder=4)

    # Small dashed legend for Ridge ball
    ax_a.plot([0.927, 0.946], [0.61, 0.61], color=PALETTE["coral"], linestyle="--", lw=0.8)
    ax_a.text(0.950, 0.61, r"$\ell_2$", ha="left", va="center", fontsize=5.4, color=PALETTE["coral_dk"])
    ax_a.text(0.955, 0.51, "ball", ha="center", va="center", fontsize=5.0, color=PALETTE["slate"])

    # Formula pill at bottom of right card
    draw_rounded_card(ax_a, 0.534, 0.11, 0.445, 0.23, fc="white", ec=PALETTE["card_edge"], lw=0.6, radius=0.018)
    ax_a.text(0.756, 0.225, r"$M = (TT^{\top})^{-1}$   $\longrightarrow$   relative shrinkage changes under Ridge",
              ha="center", va="center", fontsize=6.4, color=PALETTE["ink"])

    # --- Panel b: A+A vs Matched A+A ---
    ax_b = fig.add_subplot(gs_mid[0, 0])
    df_b = load_csv("Figure_2", "panel_b")
    for idx, (act, col, col_dk) in enumerate([
        ("AA_blocks", PALETTE["coral"], PALETTE["coral_dk"]),
        ("AA_matched_penalty", PALETTE["amber"], PALETTE["amber_dk"]),
    ]):
        vals = df_b[df_b["action"] == act]["advantage_pp"].values
        offs = np.linspace(-0.09, 0.09, len(vals))
        ax_b.scatter(idx + offs, vals, s=22, facecolor=col, edgecolor="white",
                     linewidth=0.5, zorder=3)
        m = np.mean(vals)
        ax_b.plot([idx - 0.22, idx + 0.22], [m, m], color=col_dk, lw=2.0,
                  solid_capstyle="round", zorder=4)
        ax_b.text(idx, max(vals) + 0.09 if m > 0.01 else 0.10,
                  f"{m:+.2f}", ha="center", va="bottom", fontsize=6.6,
                  fontweight="bold", color=col_dk)
    ax_b.set_xlim(-0.5, 1.5)
    ax_b.set_ylim(-0.25, 0.78)
    ax_b.set_yticks([-0.25, 0.0, 0.25, 0.50, 0.75])
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["A+A", "Matched\nA+A"], fontsize=6.2)
    ax_b.set_ylabel("Gain over repeat (pp)")
    style_axis(ax_b, zero_h=True, grid_y=True)
    panel_title(ax_b, "b", "Duplication control", x_letter=-0.30, y=1.06)

    # --- Panel c: Permuted B vs Real A+B ---
    ax_c = fig.add_subplot(gs_mid[0, 1])
    df_c = load_csv("Figure_2", "panel_c")
    for idx, (act, col, col_dk) in enumerate([
        ("permuted_B", PALETTE["teal"], PALETTE["teal_dk"]),
        ("real_AB", PALETTE["indigo"], PALETTE["indigo_dk"]),
    ]):
        vals = df_c[df_c["action"] == act]["advantage_pp"].values
        offs = np.linspace(-0.09, 0.09, len(vals))
        ax_c.scatter(idx + offs, vals, s=22, facecolor=col, edgecolor="white",
                     linewidth=0.5, zorder=3)
        m = np.mean(vals)
        ax_c.plot([idx - 0.22, idx + 0.22], [m, m], color=col_dk, lw=2.0,
                  solid_capstyle="round", zorder=4)
        ax_c.text(idx, max(vals) + 0.26, f"{m:+.2f}".replace("-", "−"),
                  ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=col_dk)
    ax_c.set_xlim(-0.5, 1.5)
    ax_c.set_ylim(-3.8, 2.2)
    ax_c.set_yticks([-2, 0, 2])
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Perm.\nB", "Real\nA+B"], fontsize=6.2)
    style_axis(ax_c, zero_h=True, grid_y=True)
    panel_title(ax_c, "c", "Pairing control", x_letter=-0.26, y=1.06)

    # --- Panels d & e: Penalty response curves ---
    series_spec = [
        ("real_AB",            "Real A+B",    PALETTE["indigo"], "-",  "o", 4),
        ("AA_blocks",          "A+A",         PALETTE["coral"],  "-",  "s", 3),
        ("permuted_B",         "Permuted B",  PALETTE["teal"],   "-",  "^", 3),
        ("AA_matched_penalty", "Matched A+A", PALETTE["amber"],  "--", "D", 5),
    ]
    for col_i, pfile, letter, title in [
        (2, "panel_d", "d", "Original PCA coordinates"),
        (3, "panel_e", "e", "Unit-variance PCA coordinates"),
    ]:
        ax_p = fig.add_subplot(gs_mid[0, col_i])
        df_p = load_csv("Figure_2", pfile)
        for skey, slbl, col, ls, mk, zo in series_spec:
            sub = df_p[df_p["series"] == skey].sort_values("x")
            ax_p.plot(sub["x"], sub["y"], color=col, linestyle=ls, lw=1.35,
                      marker=mk, markersize=3.5, markerfacecolor=col,
                      markeredgecolor="white", markeredgewidth=0.45, label=slbl, zorder=zo)
        ax_p.set_ylim(-11.5, 2.8)
        ax_p.set_yticks([-10, -5, 0])
        ax_p.set_xticks([-4, -2, 0])
        ax_p.set_xlabel(r"$\log_{10}$ penalty")
        if col_i == 2:
            ax_p.set_ylabel("Gain (pp)")
        else:
            ax_p.set_yticklabels([])
        style_axis(ax_p, zero_h=True, grid_y=True)
        panel_title(ax_p, letter, title, x_letter=-0.20 if col_i == 2 else -0.14, y=1.06)

    leg_handles = [
        Line2D([0], [0], color=col, linestyle=ls, lw=1.3, marker=mk, markersize=4.0,
               markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.45, label=slbl)
        for _, slbl, col, ls, mk, _ in series_spec
    ]
    fig.legend(handles=leg_handles, loc="center", bbox_to_anchor=(0.74, 0.285),
               ncol=4, frameon=False, fontsize=6.2, columnspacing=0.8)

    # --- Panel f: Wider scalar search (ALL 5 FOLDS VISIBLE) ---
    ax_f = fig.add_subplot(gs_bot[0, 0])
    df_f = load_csv("Figure_2", "panel_f")
    rows = [
        ("original",         "CV_BASE6", "Original, 6 candidates", PALETTE["indigo"],  PALETTE["indigo_dk"]),
        ("original",         "CV_WIDE",  "Original, 9 candidates", PALETTE["indigo"],  PALETTE["indigo_dk"]),
        ("pc_unit_variance", "CV_BASE6", "Scaled, 6 candidates",   PALETTE["emerald"], PALETTE["emerald_dk"]),
        ("pc_unit_variance", "CV_WIDE",  "Scaled, 9 candidates",   PALETTE["emerald"], PALETTE["emerald_dk"]),
    ]
    y_positions = [3, 2, 1, 0]
    ax_f.axhspan(1.5, 3.5, color=PALETTE["card_bg"], alpha=0.85, zorder=0)

    for ypos, (rep, sett, rlbl, col, col_dk) in zip(y_positions, rows):
        sub = df_f[(df_f["representation"] == rep) & (df_f["setting"] == sett)]
        vals = sub["advantage_pp"].values
        y_jit = np.linspace(-0.08, 0.08, len(vals))
        # Subtle range bar behind dots
        ax_f.plot([vals.min(), vals.max()], [ypos, ypos], color=col, alpha=0.25, lw=2.2, zorder=2)
        ax_f.scatter(vals, ypos + y_jit, s=24, facecolor=col, edgecolor="white",
                     linewidth=0.55, zorder=3)
        m = np.mean(vals)
        ax_f.plot([m, m], [ypos - 0.28, ypos + 0.28], color=col_dk, lw=2.2,
                  solid_capstyle="round", zorder=4)
        ax_f.text(1.28, ypos, f"{m:+.2f}".replace("-", "−"),
                  ha="left", va="center", fontsize=6.8, fontweight="bold",
                  color=col_dk, clip_on=False)

    ax_f.set_xlim(-0.72, 1.24)
    ax_f.set_ylim(-0.55, 3.55)
    ax_f.set_yticks(y_positions)
    ax_f.set_yticklabels([r[2] for r in rows])
    ax_f.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax_f.set_xlabel("Real A+B gain over repeat (pp)")
    style_axis(ax_f, zero_v=True, grid_x=True)
    panel_title(ax_f, "f", "Penalty-grid sensitivity across outer folds",
                x_letter=-0.20, y=1.08)

    save_figure(fig, "Figure_2")


# =============================================================================
# FIGURE 3  (Rich chronological hold-out workflow in a + 3-col mid + shared e,f)
# =============================================================================
def draw_figure_3():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 5.55))

    gs_top = gridspec.GridSpec(1, 1, figure=fig, left=0.035, right=0.985, top=0.955, bottom=0.725)
    gs_mid = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[0.95, 1.02, 1.08],
        left=0.075, right=0.985, top=0.640, bottom=0.385, wspace=0.28,
    )
    gs_bot = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.0, 1.08],
        left=0.135, right=0.985, top=0.285, bottom=0.075, wspace=0.14,
    )

    # --- Panel a: Rich chronological mango hold-out workflow ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    panel_title(ax_a, "a", "Chronological mango hold-out protocol",
                x_letter=0.0, y=1.02, title_x=0.025)

    # Stage 1 (2015 Training / Fitting & Selection)
    draw_rounded_card(ax_a, 0.005, 0.06, 0.345, 0.88,
                      fc="#F3F9FC", ec=PALETTE["teal"], lw=0.8, radius=0.03)
    draw_rounded_card(ax_a, 0.018, 0.72, 0.105, 0.16,
                      fc=PALETTE["teal"], ec="none", lw=0, radius=0.025)
    ax_a.text(0.070, 0.80, "2015", ha="center", va="center",
              fontsize=6.8, fontweight="bold", color="white")
    ax_a.text(0.138, 0.80, "Fit and select", ha="left", va="center",
              fontsize=6.6, fontweight="bold", color=PALETTE["teal_dk"])

    # Mini NIR spectrum inside 2015 card
    draw_rounded_card(ax_a, 0.018, 0.16, 0.135, 0.50,
                      fc="white", ec=PALETTE["card_edge"], lw=0.6, radius=0.018)
    xs = np.linspace(0, 1, 60)
    ys1 = 0.25 + 0.55 * np.exp(-((xs - 0.62) / 0.22) ** 2) - 0.18 * np.exp(-((xs - 0.28) / 0.15) ** 2)
    ys2 = 0.30 + 0.48 * np.exp(-((xs - 0.65) / 0.24) ** 2) - 0.12 * np.exp(-((xs - 0.30) / 0.16) ** 2)
    ax_a.fill_between(0.028 + xs * 0.115, 0.21, 0.21 + ys1 * 0.32, color=PALETTE["teal"], alpha=0.14, zorder=3)
    ax_a.plot(0.028 + xs * 0.115, 0.21 + ys1 * 0.32, color=PALETTE["teal"], lw=0.9, zorder=4)
    ax_a.plot(0.028 + xs * 0.115, 0.21 + ys2 * 0.32, color=PALETTE["indigo"], lw=0.85, linestyle="--", zorder=4)
    ax_a.text(0.085, 0.585, "Paired NIR", ha="center", va="center", fontsize=5.3, color=PALETTE["slate"])

    # 2015 cohort & model badges
    draw_rounded_card(ax_a, 0.164, 0.43, 0.173, 0.23,
                      fc="white", ec=PALETTE["card_edge"], lw=0.6, radius=0.018)
    ax_a.text(0.250, 0.545, "503 fitting fruits", ha="center", va="center",
              fontsize=5.8, fontweight="bold", color=PALETTE["ink"])
    draw_rounded_card(ax_a, 0.164, 0.16, 0.173, 0.23,
                      fc="white", ec=PALETTE["card_edge"], lw=0.6, radius=0.018)
    ax_a.text(0.250, 0.275, "Fit Ridge · PLS · rule", ha="center", va="center",
              fontsize=5.5, color=PALETTE["slate"])

    # Vertical dashed strict hold-out boundary + frozen badge
    ax_a.plot([0.398, 0.398], [0.02, 0.96], color=PALETTE["coral"],
              linestyle=(0, (3, 2.2)), lw=1.0, zorder=2)
    draw_rounded_card(ax_a, 0.356, 0.40, 0.084, 0.22,
                      fc=PALETTE["coral_lt"], ec=PALETTE["coral"], lw=0.75, radius=0.02, zorder=4)
    ax_a.text(0.398, 0.51, "Models\nfrozen", ha="center", va="center",
              fontsize=5.4, fontweight="bold", color=PALETTE["coral_dk"], zorder=5)

    # Held-out outer frame covering 2017 & 2018
    draw_rounded_card(ax_a, 0.448, 0.06, 0.547, 0.88,
                      fc="#F7F6FC", ec=PALETTE["indigo"], lw=0.8, radius=0.03)
    ax_a.text(0.722, 0.865, "Strict chronological hold-out (outside fitting and selection)",
              ha="center", va="center", fontsize=5.8, fontweight="bold", color=PALETTE["indigo_dk"])

    # 2017 sub-card
    draw_rounded_card(ax_a, 0.462, 0.13, 0.280, 0.65,
                      fc="white", ec=PALETTE["indigo"], lw=0.7, radius=0.022)
    draw_rounded_card(ax_a, 0.474, 0.58, 0.072, 0.14,
                      fc=PALETTE["indigo"], ec="none", lw=0, radius=0.02)
    ax_a.text(0.510, 0.65, "2017", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
    ax_a.text(0.556, 0.65, "Held-out harvest", ha="left", va="center", fontsize=6.0, fontweight="bold", color=PALETTE["indigo_dk"])
    ax_a.text(0.602, 0.46, "212 primary test fruits", ha="center", va="center", fontsize=5.7, fontweight="bold", color=PALETTE["ink"])
    # Two cohort chips inside 2017
    draw_rounded_card(ax_a, 0.474, 0.19, 0.125, 0.18, fc=PALETTE["indigo_lt"], ec="none", lw=0, radius=0.015)
    ax_a.text(0.536, 0.28, "High / Mid / Low", ha="center", va="center", fontsize=5.1, color=PALETTE["indigo_dk"])
    draw_rounded_card(ax_a, 0.606, 0.19, 0.124, 0.18, fc=PALETTE["teal_lt"], ec="none", lw=0, radius=0.015)
    ax_a.text(0.668, 0.28, "Thermal 2017", ha="center", va="center", fontsize=5.1, color=PALETTE["teal_dk"])

    # Arrow 2017 -> 2018
    arr_s = dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=PALETTE["slate"], lw=0.85)
    ax_a.annotate("", xy=(0.768, 0.45), xytext=(0.745, 0.45), arrowprops=arr_s)

    # 2018 sub-card
    draw_rounded_card(ax_a, 0.770, 0.13, 0.212, 0.65,
                      fc="white", ec=PALETTE["emerald"], lw=0.7, radius=0.022)
    draw_rounded_card(ax_a, 0.782, 0.58, 0.072, 0.14,
                      fc=PALETTE["emerald"], ec="none", lw=0, radius=0.02)
    ax_a.text(0.818, 0.65, "2018", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
    ax_a.text(0.862, 0.65, "Thermal cohort", ha="left", va="center", fontsize=5.8, fontweight="bold", color=PALETTE["emerald_dk"])
    ax_a.text(0.876, 0.45, "Instrument 15006", ha="center", va="center", fontsize=5.6, color=PALETTE["ink"])
    draw_rounded_card(ax_a, 0.784, 0.19, 0.184, 0.18, fc=PALETTE["emerald_lt"], ec="none", lw=0, radius=0.015)
    ax_a.text(0.876, 0.28, "Low  ↔  Mid  ↔  High", ha="center", va="center", fontsize=5.2, fontweight="bold", color=PALETTE["emerald_dk"])

    # --- Panel b: Primary instrument comparison ---
    ax_b = fig.add_subplot(gs_mid[0, 0])
    df_b = load_csv("Figure_3", "panel_b")
    orig = df_b[df_b["representation"] == "original"].set_index(["A", "B"])["advantage_pp"]
    scal = df_b[df_b["representation"] == "pc_unit_variance"].set_index(["A", "B"])["advantage_pp"]
    for idx_key in orig.index:
        ax_b.plot([0, 1], [orig.loc[idx_key], scal.loc[idx_key]],
                  color=PALETTE["connector"], lw=1.0, zorder=1)
    ax_b.scatter(np.zeros(len(orig)), orig.values, s=26, facecolor=PALETTE["indigo"],
                 edgecolor="white", linewidth=0.55, zorder=3)
    ax_b.scatter(np.ones(len(scal)), scal.values, s=26, facecolor=PALETTE["emerald"],
                 edgecolor="white", linewidth=0.55, zorder=3)
    m0, m1 = orig.mean(), scal.mean()
    ax_b.plot([-0.18, 0.18], [m0, m0], color=PALETTE["indigo_dk"], lw=2.1, solid_capstyle="round", zorder=4)
    ax_b.plot([0.82, 1.18], [m1, m1], color=PALETTE["emerald_dk"], lw=2.1, solid_capstyle="round", zorder=4)
    ax_b.text(-0.22, m0, f"{m0:+.2f}".replace("-", "−"), ha="right", va="center",
              fontsize=6.6, fontweight="bold", color=PALETTE["indigo_dk"])
    ax_b.text(1.22, m1, f"{m1:+.2f}", ha="left", va="center",
              fontsize=6.6, fontweight="bold", color=PALETTE["emerald_dk"])
    ax_b.set_xlim(-0.68, 1.68)
    ax_b.set_ylim(-1.2, 2.15)
    ax_b.set_yticks([-1, 0, 1, 2])
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Original", "Scaled"])
    ax_b.set_ylabel("Difference (pp)")
    style_axis(ax_b, zero_h=True, grid_y=True)
    panel_title(ax_b, "b", "Primary instrument pair (2017)", x_letter=-0.24, y=1.06)

    # --- Panel c: Other instrument temperatures ---
    ax_c = fig.add_subplot(gs_mid[0, 1])
    df_c = load_csv("Figure_3", "panel_c")
    for ci, (coh, clbl) in enumerate([("instrument_low", "Low"), ("instrument_mid", "Mid")]):
        for rep, dx, col, col_dk in [
            ("original", -0.15, PALETTE["indigo"], PALETTE["indigo_dk"]),
            ("pc_unit_variance", 0.15, PALETTE["emerald"], PALETTE["emerald_dk"]),
        ]:
            vals = df_c[(df_c["cohort"] == coh) & (df_c["representation"] == rep)]["advantage_pp"].values
            ax_c.scatter(np.full(len(vals), ci + dx), vals, s=24, facecolor=col,
                         edgecolor="white", linewidth=0.55, zorder=3)
            m = np.mean(vals)
            ax_c.plot([ci + dx - 0.10, ci + dx + 0.10], [m, m], color=col_dk,
                      lw=2.0, solid_capstyle="round", zorder=4)
    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_ylim(-4.5, 3.8)
    ax_c.set_yticks([-4, -2, 0, 2])
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Low", "Mid"])
    style_axis(ax_c, zero_h=True, grid_y=True)
    leg_c = [
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=PALETTE["indigo"],
               mec="white", mew=0.5, label="Original"),
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=PALETTE["emerald"],
               mec="white", mew=0.5, label="Scaled"),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", ncol=2, frameon=True,
                facecolor="white", edgecolor=PALETTE["card_edge"], framealpha=0.92,
                borderpad=0.22)
    panel_title(ax_c, "c", "Low- and mid-temperature pairs", x_letter=-0.20, y=1.06)

    # --- Panel d: Temperature comparisons by harvest ---
    ax_d = fig.add_subplot(gs_mid[0, 2])
    df_d = load_csv("Figure_3", "panel_d")
    for yi, yr in enumerate([2017, 2018]):
        for rep, dx, col, col_dk in [
            ("original", -0.16, PALETTE["indigo"], PALETTE["indigo_dk"]),
            ("pc_unit_variance", 0.16, PALETTE["emerald"], PALETTE["emerald_dk"]),
        ]:
            vals = df_d[(df_d["test_year"] == yr) & (df_d["representation"] == rep)]["advantage_pp"].values
            offs = beeswarm_offsets(vals, width=0.045, n_bins=8)
            ax_d.scatter(yi + dx + offs, vals, s=20, facecolor=col,
                         edgecolor="white", linewidth=0.45, zorder=3)
            m = np.mean(vals)
            ax_d.plot([yi + dx - 0.10, yi + dx + 0.10], [m, m], color=col_dk,
                      lw=2.0, solid_capstyle="round", zorder=4)
    ax_d.set_xlim(-0.55, 1.55)
    ax_d.set_ylim(-6.5, 4.4)
    ax_d.set_yticks([-5.0, -2.5, 0.0, 2.5])
    ax_d.set_xticks([0, 1])
    ax_d.set_xticklabels(["2017", "2018"])
    style_axis(ax_d, zero_h=True, grid_y=True)
    panel_title(ax_d, "d", "Within-instrument thermal pairs", x_letter=-0.20, y=1.06)

    # --- Panel e & f: Side-by-side sharing the exact 5 cohort rows! ---
    e_groups = [
        ("instrument_high",   2017, "High 2017"),
        ("instrument_low",    2017, "Low 2017"),
        ("instrument_mid",    2017, "Mid 2017"),
        ("temperature_15006", 2017, "Thermal 2017"),
        ("temperature_15006", 2018, "Thermal 2018"),
    ]
    y_pos = [4, 3, 2, 1, 0]

    ax_e = fig.add_subplot(gs_bot[0, 0])
    df_e = load_csv("Figure_3", "panel_e")
    for yp in [3, 1]:
        ax_e.axhspan(yp - 0.5, yp + 0.5, color=PALETTE["card_bg"], alpha=0.8, zorder=0)
    for yp, (coh, yr, lbl) in zip(y_pos, e_groups):
        vals = df_e[(df_e["cohort"] == coh) & (df_e["test_year"] == yr)]["advantage_pp"].values
        ax_e.plot([vals.min(), vals.max()], [yp, yp], color=PALETTE["amber"], alpha=0.28, lw=2.0, zorder=2)
        ax_e.scatter(vals, np.full(len(vals), yp), s=22, facecolor=PALETTE["amber"],
                     edgecolor="white", linewidth=0.5, zorder=3)
        m = np.mean(vals)
        ax_e.plot([m, m], [yp - 0.28, yp + 0.28], color=PALETTE["amber_dk"],
                  lw=2.1, solid_capstyle="round", zorder=4)
    ax_e.set_ylim(-0.55, 4.55)
    ax_e.set_yticks(y_pos)
    ax_e.set_yticklabels([g[2] for g in e_groups])
    ax_e.set_xlim(-7.8, 9.2)
    ax_e.set_xticks([-5, 0, 5])
    ax_e.set_xlabel("Difference (pp)")
    style_axis(ax_e, zero_v=True, grid_x=True)
    panel_title(ax_e, "e", "Original-coordinate PLS predictor", x_letter=-0.26, y=1.07)

    ax_f = fig.add_subplot(gs_bot[0, 1])
    df_f = load_csv("Figure_3", "panel_f")
    f_prefixes = [
        "instrument_high_2017", "instrument_low_2017", "instrument_mid_2017",
        "temperature_15006_2017", "temperature_15006_2018",
    ]
    for yp in [3, 1]:
        ax_f.axhspan(yp - 0.5, yp + 0.5, color=PALETTE["card_bg"], alpha=0.8, zorder=0)
    for yp, prefix in zip(y_pos, f_prefixes):
        v_rep = df_f[df_f["label"] == f"{prefix}_always_repeat"]["y"].values[0]
        v_sw  = df_f[df_f["label"] == f"{prefix}_always_switch"]["y"].values[0]
        ax_f.plot([v_rep, v_sw], [yp, yp], color=PALETTE["connector"], lw=1.2, zorder=2)
        ax_f.scatter([v_rep], [yp - 0.08], s=28, facecolor=PALETTE["teal"],
                     edgecolor="white", linewidth=0.55, zorder=3)
        ax_f.scatter([v_sw],  [yp + 0.08], s=28, facecolor=PALETTE["rose"],
                     edgecolor="white", linewidth=0.55, zorder=3)
    ax_f.set_ylim(-0.55, 4.55)
    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels([])
    ax_f.set_xlim(-1.45, 1.65)
    ax_f.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax_f.set_xlabel("Four-view rule advantage (pp)")
    style_axis(ax_f, zero_v=True, grid_x=True)
    leg_f = [
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=PALETTE["teal"],
               mec="white", mew=0.5, label="vs. repeat"),
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=PALETTE["rose"],
               mec="white", mew=0.5, label="vs. 2nd cond."),
    ]
    ax_f.legend(handles=leg_f, loc="upper right", ncol=1, frameon=True,
                facecolor="white", edgecolor=PALETTE["card_edge"], framealpha=0.92,
                fontsize=5.9, borderpad=0.24)
    panel_title(ax_f, "f", "Fixed four-view rule versus static actions", x_letter=-0.06, y=1.07)

    save_figure(fig, "Figure_3")


# =============================================================================
# FIGURE 4  (Compact 3-row editorial grid: 7.09 x 6.05 in)
# Row 0: a (Raman spectra) | b (Coverage raincloud) | c (Errors scatter)
# Row 1: d (Observed FDP 34%) | e (Compact structured bar-table 66%)
# Row 2: f (Calibration allocation 44%) | g1 (Blocks 28%) | g2 (Pairs 28%)
# =============================================================================
def draw_figure_5():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 5.90))

    gs_r0 = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.05, 1.12, 0.95],
        left=0.072, right=0.985, top=0.940, bottom=0.690, wspace=0.32,
    )
    gs_r1 = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[0.95, 1.85],
        left=0.072, right=0.985, top=0.590, bottom=0.345, wspace=0.22,
    )
    gs_r2 = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.45, 0.85, 0.85],
        left=0.072, right=0.985, top=0.245, bottom=0.072, wspace=0.34,
    )

    # --- Panel a: Raman spectra ---
    ax_a = fig.add_subplot(gs_r0[0, 0])
    df_a = load_csv("Figure_5", "panel_a")
    for cond, col, fa in [("Anton532", PALETTE["teal"], 0.12),
                          ("Timegate", PALETTE["indigo"], 0.10)]:
        sub = df_a[df_a["condition"] == cond].sort_values("spectral_coordinate")
        ax_a.fill_between(sub["spectral_coordinate"], 0, sub["display_normalized_signal"],
                          color=col, alpha=fa, zorder=1)
        ax_a.plot(sub["spectral_coordinate"], sub["display_normalized_signal"],
                  color=col, lw=0.85, label=cond, zorder=2)
    ax_a.set_xlim(df_a["spectral_coordinate"].min(), df_a["spectral_coordinate"].max())
    ax_a.set_ylim(-0.02, 1.06)
    ax_a.set_yticks([0.0, 0.5, 1.0])
    ax_a.set_xticks([500, 1000, 1500])
    ax_a.set_xlabel(r"Raman shift (cm$^{-1}$)")
    ax_a.set_ylabel("Response / peak")
    style_axis(ax_a, grid_y=True)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white",
                edgecolor=PALETTE["card_edge"], framealpha=0.92, borderpad=0.22)
    panel_title(ax_a, "a", "Representative Raman spectra", x_letter=-0.22, y=1.06)

    # --- Panel b: Coverage and accepted conclusions (Raincloud + Primary diamonds) ---
    ax_b = fig.add_subplot(gs_r0[0, 1])
    df_b = load_csv("Figure_5", "panel_b")
    refits = df_b[df_b["evidence_level"] == "complete_refit"]
    prim = df_b[df_b["evidence_level"] == "primary_analysis"]

    b_specs = [
        (0, "coverage",              "Coverage",       "Covered",  "n=60", PALETTE["teal"],   PALETTE["teal_dk"]),
        (1, "certification",         "Certified",      "Accepted", "n=60", PALETTE["indigo"], PALETTE["indigo_dk"]),
        (2, "pooled_accepted_error", "Accepted error", "Wrong if\nacc.", "n=24", PALETTE["rose"], PALETTE["rose_dk"]),
    ]
    for xi, m_ref, m_pri, xlbl, nlbl, col, col_dk in b_specs:
        vals = refits[refits["metric"] == m_ref]["percent"].dropna().values
        draw_half_violin(ax_b, vals, xi - 0.08, side="left", width=0.22, color=col, alpha=0.20, edge_alpha=0.5)
        offs = beeswarm_offsets(vals, width=0.075, n_bins=10)
        ax_b.scatter(xi - 0.02 + offs, vals, s=11, facecolor=col, edgecolor="white",
                     linewidth=0.35, alpha=0.88, zorder=3)
        med = np.median(vals)
        ax_b.plot([xi - 0.16, xi + 0.10], [med, med], color=col_dk, lw=1.9,
                  solid_capstyle="round", zorder=4)
        pval = prim[prim["metric"] == m_pri]["percent"].values[0]
        ax_b.scatter([xi + 0.24], [pval], s=32, marker="D", facecolor=col_dk,
                     edgecolor="white", linewidth=0.65, zorder=5)
        ax_b.text(xi, 108, nlbl, ha="center", va="bottom", fontsize=5.8, color=PALETTE["slate"])

    ax_b.set_xlim(-0.55, 2.55)
    ax_b.set_ylim(-5, 118)
    ax_b.set_yticks([0, 50, 100])
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels([s[3] for s in b_specs], fontsize=6.1)
    ax_b.set_ylabel("Percent")
    style_axis(ax_b, grid_y=True)
    panel_title(ax_b, "b", "Coverage and accepted error", x_letter=-0.22, y=1.06)

    # --- Panel c: Errors within nonempty accepted sets ---
    ax_c = fig.add_subplot(gs_r0[0, 2])
    df_c = load_csv("Figure_5", "panel_c")
    ax_c.scatter(df_c["n_certified"], df_c["pooled_accepted_error"] * 100.0,
                 s=22, facecolor=PALETTE["rose"], edgecolor="white",
                 linewidth=0.45, alpha=0.88, zorder=3)
    ax_c.set_xlim(-2, 45)
    ax_c.set_ylim(-5, 106)
    ax_c.set_yticks([0, 50, 100])
    ax_c.set_xticks([0, 20, 40])
    ax_c.set_xlabel("Accepted comparisons")
    ax_c.set_ylabel("Wrong if accepted (%)")
    style_axis(ax_c, grid_y=True)
    ax_c.text(0.05, 0.94, "24 nonempty\n36 empty", transform=ax_c.transAxes,
              ha="left", va="top", fontsize=6.0, color=PALETTE["ink"],
              bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["card_bg"],
                        edgecolor=PALETTE["card_edge"], lw=0.55))
    panel_title(ax_c, "c", "Nonempty accepted sets", x_letter=-0.24, y=1.06)

    # --- Panel d: Observed FDP (grouped bars + caps) ---
    ax_d = fig.add_subplot(gs_r1[0, 0])
    df_d = load_csv("Figure_5", "panel_d")
    fams = [("RAMAN", "R"), ("LIBS", "L"), ("WHEAT", "W"), ("WVAPOL", "G")]
    ax_d.axhline(10.0, color=PALETTE["muted"], linestyle=(0, (3.0, 2.2)), lw=0.80, zorder=1)
    bw = 0.30
    for fi, (fk, fl) in enumerate(fams):
        v_ebh  = df_d[df_d["label"] == f"{fk} LeeRen_eBH_consistent"]["y"].values[0]
        v_uebh = df_d[df_d["label"] == f"{fk} LeeRen_UeBH_consistent"]["y"].values[0]
        ax_d.bar(fi - bw / 2 - 0.02, v_ebh, width=bw, facecolor=PALETTE["indigo"],
                 edgecolor="white", linewidth=0.5, alpha=0.90, zorder=3)
        ax_d.bar(fi + bw / 2 + 0.02, v_uebh, width=bw, facecolor=PALETTE["emerald"],
                 edgecolor="white", linewidth=0.5, alpha=0.90, zorder=3)
    ax_d.set_xlim(-0.55, 3.55)
    ax_d.set_ylim(0, 11.8)
    ax_d.set_yticks([0, 2.5, 5.0, 7.5, 10.0])
    ax_d.set_xticks(range(4))
    ax_d.set_xticklabels([f[1] for f in fams])
    ax_d.set_ylabel("Mean FDP (%)")
    style_axis(ax_d, grid_y=True)
    leg_d = [
        Line2D([0], [0], marker="s", ls="none", ms=4.5, mfc=PALETTE["indigo"],
               mec="none", label="e-BH"),
        Line2D([0], [0], marker="s", ls="none", ms=4.5, mfc=PALETTE["emerald"],
               mec="none", label="U-eBH"),
    ]
    ax_d.legend(handles=leg_d, loc="upper left", ncol=2, frameon=True,
                facecolor="white", edgecolor=PALETTE["card_edge"], framealpha=0.92,
                borderpad=0.22)
    panel_title(ax_d, "d", "Observed false-discovery proportion", x_letter=-0.22, y=1.06)

    # --- Panel e: Pure graphical grouped bar plot (no embedded table!) ---
    ax_e = fig.add_subplot(gs_r1[0, 1])
    df_e = load_csv("Figure_5", "panel_e")
    e_fams = [("RAMAN", "Raman"), ("LIBS", "LIBS"), ("WHEAT", "Wheat"), ("WVAPOL", "Grapevine")]
    e_methods = [
        ("LeeRen_Partition",       "Partition / FWER", PALETTE["coral"],   "s", -0.27),
        ("LeeRen_eBH_consistent",  "Consistent e-BH",  PALETTE["indigo"],  "o", -0.09),
        ("LeeRen_UeBH_consistent", "U-eBH",            PALETTE["emerald"], "o",  0.09),
        ("accepted-pair risk",     "Pair risk",        PALETTE["teal"],    "D",  0.27),
    ]
    bw_e = 0.16
    for fi, (fk, flbl) in enumerate(e_fams):
        for suffix, mlbl, col, mk, dx in e_methods:
            val = df_e[df_e["label"] == f"{fk} {suffix}"]["y"].values[0]
            if val > 0:
                ax_e.bar(fi + dx, val, width=bw_e, facecolor=col, edgecolor="white",
                         linewidth=0.5, alpha=0.90, zorder=3)
                ax_e.text(fi + dx, val + 2.2, f"{val:.1f}", ha="center", va="bottom",
                          fontsize=5.6, fontweight="bold", color=col)
            else:
                ax_e.scatter([fi + dx], [1.4], s=18, marker=mk, facecolor=col,
                             edgecolor="white", linewidth=0.45, zorder=4)

    ax_e.set_xlim(-0.55, 3.55)
    ax_e.set_ylim(0, 118)
    ax_e.set_yticks([0, 25, 50, 75, 100])
    ax_e.set_xticks(range(4))
    ax_e.set_xticklabels([f[1] for f in e_fams])
    ax_e.set_ylabel("Accepted (%)")
    style_axis(ax_e, grid_y=True)

    leg_e = [
        Line2D([0], [0], marker="s", ls="none", ms=4.2, mfc=PALETTE["coral"], mec="none", label="FWER (0%)"),
        Line2D([0], [0], marker="s", ls="none", ms=4.5, mfc=PALETTE["indigo"], mec="none", label="Consistent e-BH"),
        Line2D([0], [0], marker="s", ls="none", ms=4.5, mfc=PALETTE["emerald"], mec="none", label="U-eBH"),
        Line2D([0], [0], marker="D", ls="none", ms=4.0, mfc=PALETTE["teal"], mec="none", label="Pair risk (0%)"),
    ]
    ax_e.legend(handles=leg_e, loc="upper left", ncol=2, frameon=True,
                facecolor="white", edgecolor=PALETTE["card_edge"], framealpha=0.92,
                fontsize=5.6, borderpad=0.22, columnspacing=0.8)
    panel_title(ax_e, "e", "Accepted comparisons by error target (level or risk 0.1)",
                x_letter=-0.12, y=1.06)

    # --- Panel f: Calibration allocation ---
    ax_f = fig.add_subplot(gs_r2[0, 0])
    df_f = load_csv("Figure_5", "panel_f")
    f_specs = [
        ("WHEAT",  "Wheat",     PALETTE["emerald"], "o"),
        ("WVAPOL", "Grapevine", PALETTE["rose"],    "s"),
        ("LIBS",   "LIBS",      PALETTE["indigo"],  "^"),
        ("RAMAN",  "Raman",     PALETTE["teal"],    "D"),
    ]
    for fk, flbl, col, mk in f_specs:
        sub = df_f[df_f["family"] == fk].sort_values("calibration_fraction")
        xs = sub["calibration_fraction"].values * 100
        ys = sub["accepted_percent"].values
        ax_f.plot(xs, ys, color=col, lw=1.45, marker=mk, markersize=4.0,
                  markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        ax_f.text(77.5, ys[-1], flbl, ha="left", va="center", fontsize=6.3,
                  fontweight="bold", color=col)
    ax_f.set_xlim(21, 97)
    ax_f.set_ylim(-5, 108)
    ax_f.set_xticks([25, 50, 75])
    ax_f.set_yticks([0, 50, 100])
    ax_f.set_xlabel("Training share for calibration (%)")
    ax_f.set_ylabel("Accepted (%)")
    style_axis(ax_f, grid_y=True)
    panel_title(ax_f, "f", "Calibration-split sensitivity (U-eBH)", x_letter=-0.16, y=1.07)

    # --- Panel g: Calibration resources (g1 & g2) ---
    df_g = load_csv("Figure_5", "panel_g")
    fam_order = [("RAMAN", "R"), ("LIBS", "L"), ("WHEAT", "W"), ("WVAPOL", "G")]

    ax_g1 = fig.add_subplot(gs_r2[0, 1])
    ax_g1.axhline(9, color=PALETTE["coral"], linestyle=(0, (3.0, 2.2)), lw=0.85, zorder=1)
    for fi, (fk, fl) in enumerate(fam_order):
        row = df_g[df_g["family"] == fk].iloc[0]
        lo, hi = row["blocks_min"], row["blocks_max"]
        if hi > lo:
            ax_g1.vlines(fi, lo, hi, color=PALETTE["coral"], lw=2.0, zorder=2)
        ax_g1.scatter([fi], [0.5 * (lo + hi)], s=26, facecolor=PALETTE["coral"],
                      edgecolor="white", linewidth=0.55, zorder=3)
    ax_g1.text(3.35, 9.0, "9", ha="left", va="center", fontsize=6.4,
               fontweight="bold", color=PALETTE["coral_dk"])
    ax_g1.set_xlim(-0.5, 3.6)
    ax_g1.set_ylim(0, 10.6)
    ax_g1.set_yticks([0, 5, 9])
    ax_g1.set_xticks(range(4))
    ax_g1.set_xticklabels([f[1] for f in fam_order])
    ax_g1.set_ylabel("Full-batch blocks")
    style_axis(ax_g1, grid_y=True)
    panel_title(ax_g1, "g", "Calibration resource budgets", x_letter=-0.30, y=1.07)

    ax_g2 = fig.add_subplot(gs_r2[0, 2])
    ax_g2.axhline(47, color=PALETTE["teal"], linestyle=(0, (3.0, 2.2)), lw=0.85, zorder=1)
    for fi, (fk, fl) in enumerate(fam_order):
        row = df_g[df_g["family"] == fk].iloc[0]
        lo, hi = row["potential_pairs_min"], row["potential_pairs_max"]
        if hi > lo:
            ax_g2.vlines(fi, lo, hi, color=PALETTE["teal"], lw=2.0, zorder=2)
        ax_g2.scatter([fi], [0.5 * (lo + hi)], s=26, facecolor=PALETTE["teal"],
                      edgecolor="white", linewidth=0.55, zorder=3)
    ax_g2.text(3.35, 47.0, "47", ha="left", va="center", fontsize=6.4,
               fontweight="bold", color=PALETTE["teal_dk"])
    ax_g2.set_xlim(-0.5, 3.6)
    ax_g2.set_ylim(0, 56)
    ax_g2.set_yticks([0, 25, 47])
    ax_g2.set_xticks(range(4))
    ax_g2.set_xticklabels([f[1] for f in fam_order])
    ax_g2.set_ylabel("Potential disjoint pairs")
    style_axis(ax_g2, grid_y=True)

    save_figure(fig, "Figure_5")


# =============================================================================
# FIGURE 5  (Compact 3-row matrix: 7.09 x 5.65 in)
# =============================================================================
def draw_figure_6():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 5.45))

    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.075, right=0.980, top=0.935, bottom=0.690, wspace=0.25,
    )
    gs_bot = gridspec.GridSpec(
        2, 3, figure=fig,
        left=0.075, right=0.980, top=0.590, bottom=0.078,
        hspace=0.46, wspace=0.30, height_ratios=[0.95, 1.15],
    )

    # --- Panel a: Wheat NIR ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    df_a = load_csv("Figure_6", "panel_a")
    for cond, col, fa in [("A1", PALETTE["teal"], 0.10), ("C1", PALETTE["indigo"], 0.08)]:
        sub = df_a[df_a["condition"] == cond].sort_values("spectral_coordinate")
        ax_a.fill_between(sub["spectral_coordinate"], 0, sub["display_normalized_signal"],
                          color=col, alpha=fa, zorder=1)
        ax_a.plot(sub["spectral_coordinate"], sub["display_normalized_signal"],
                  color=col, lw=1.40, label=cond, zorder=2)
    ax_a.set_xlim(df_a["spectral_coordinate"].min(), df_a["spectral_coordinate"].max())
    ax_a.set_ylim(-1.08, 1.08)
    ax_a.set_yticks([-1.0, 0.0, 1.0])
    ax_a.set_xlabel("Wavelength (nm)")
    ax_a.set_ylabel("Response / peak")
    style_axis(ax_a, zero_h=True, grid_y=True)
    ax_a.legend(loc="lower right", ncol=2, frameon=True, facecolor="white",
                edgecolor=PALETTE["card_edge"], framealpha=0.92, borderpad=0.22)
    panel_title(ax_a, "a", "Representative wheat NIR spectra", x_letter=-0.14, y=1.06)

    # --- Panel b: Grapevine NIR ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    df_b = load_csv("Figure_6", "panel_b")
    for cond, col, fa in [("MicroNIR", PALETTE["teal"], 0.10), ("NeoSpectra", PALETTE["indigo"], 0.08)]:
        sub = df_b[df_b["condition"] == cond].sort_values("spectral_coordinate")
        ax_b.fill_between(sub["spectral_coordinate"], 0, sub["display_normalized_signal"],
                          color=col, alpha=fa, zorder=1)
        ax_b.plot(sub["spectral_coordinate"], sub["display_normalized_signal"],
                  color=col, lw=1.40, label=cond, zorder=2)
    ax_b.set_xlim(df_b["spectral_coordinate"].min(), df_b["spectral_coordinate"].max())
    ax_b.set_ylim(-0.02, 1.06)
    ax_b.set_yticks([0.0, 0.5, 1.0])
    ax_b.set_xlabel("Wavelength (nm)")
    ax_b.set_ylabel("Response / peak")
    style_axis(ax_b, grid_y=True)
    ax_b.legend(loc="lower right", ncol=2, frameon=True, facecolor="white",
                edgecolor=PALETTE["card_edge"], framealpha=0.92, borderpad=0.22)
    ax_b.text(0.97, 0.94, "Same paired spectra → LMA & WQ",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=6.0,
              fontweight="bold", color=PALETTE["teal_dk"],
              bbox=dict(boxstyle="round,pad=0.20", facecolor=PALETTE["teal_lt"],
                        edgecolor=PALETTE["teal"], lw=0.45))
    panel_title(ax_b, "b", "Representative grapevine leaf NIR spectra", x_letter=-0.14, y=1.06)

    # --- Panels c, d, e: Example pair intervals ---
    pair_specs = [
        (0, "panel_c", "c", "Wheat protein",      "Protein (pp)",        (-6.5, 6.5), [-6.5, 0.0, 6.5]),
        (1, "panel_d", "d", "Leaf mass per area", r"LMA (mg cm$^{-2}$)", (-4.4, 4.4), [-4.4, 0.0, 4.4]),
        (2, "panel_e", "e", "Leaf water quantity","WQ (mg per disc)",    (-75, 75),   [-75, 0, 75]),
    ]
    for ci, pfile, letter, title, xlabel, xlim, xticks in pair_specs:
        ax = fig.add_subplot(gs_bot[0, ci])
        df = load_csv("Figure_6", pfile)
        delta = df["declared_difference"].iloc[0]
        ax.axvspan(-delta, delta, color=PALETTE["band"], alpha=0.9, zorder=0)
        ax.axvline(0, color=PALETTE["muted"], linestyle=(0, (3, 2.2)), lw=0.72, zorder=1)
        ax.axhline(1.5, color=PALETTE["grid"], lw=0.80, zorder=0)

        y_map = [3, 2, 1, 0]
        for idx, row in df.iterrows():
            yp = y_map[idx]
            val, lo, hi = row["value"], row["lo"], row["hi"]
            if "ref" in row["label"]:
                ax.scatter([val], [yp], s=26, marker="o", facecolor=PALETTE["teal"],
                           edgecolor="white", linewidth=0.55, zorder=4)
            else:
                ax.errorbar(
                    [val], [yp], xerr=[[val - lo], [hi - val]],
                    fmt="D", markersize=4.2, color=PALETTE["indigo"],
                    markerfacecolor=PALETTE["indigo"], markeredgecolor="white",
                    markeredgewidth=0.55, elinewidth=1.25, capsize=2.4, capthick=0.95,
                    zorder=4,
                )
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(-0.55, 3.55)
        ax.set_yticks(y_map)
        ax.set_yticklabels(df["label"].tolist(), fontsize=6.2)
        ax.set_xlabel(xlabel)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        panel_title(ax, letter, title, x_letter=-0.22, y=1.07)

    # --- Panels f, g, h: Threshold & reference error sensitivity ---
    thresh_specs = [
        (0, "panel_f", "f", 0.14, "0.14", "Difference (pp)",           (0, 1.0),  (0, 52), [0, 25, 50], "Accepted (%)"),
        (1, "panel_g", "g", 0.50, "0.5",  r"Difference (mg cm$^{-2}$)", (0, 1.0), (0, 31), [0, 15, 30], ""),
        (2, "panel_h", "h", 5.00, "5",    "Difference (mg per disc)", (0, 10.0), (0, 31), [0, 15, 30], ""),
    ]
    curve_colors = [PALETTE["teal"], PALETTE["indigo"], PALETTE["rose"]]

    for ci, pfile, letter, vmark, vlbl, xlabel, xlim, ylim, yticks, ylabel in thresh_specs:
        ax = fig.add_subplot(gs_bot[1, ci])
        df = load_csv("Figure_6", pfile)
        series_list = list(dict.fromkeys(df["series"].tolist()))
        for si, sname in enumerate(series_list):
            sub = df[df["series"] == sname].sort_values("x")
            ax.plot(sub["x"], sub["y"], color=curve_colors[si], lw=1.45,
                    label=sname.replace("=", " = "), zorder=3)
        ax.axvline(vmark, color=PALETTE["muted"], linestyle=(0, (3, 2.2)), lw=0.80, zorder=1)
        ax.text(vmark + (xlim[1] - xlim[0]) * 0.03, ylim[1] * 0.93, vlbl,
                ha="left", va="top", fontsize=6.4, fontweight="bold", color=PALETTE["slate"])
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)
        style_axis(ax, grid_y=True)
        ax.legend(loc="upper right", frameon=True, facecolor="white",
                  edgecolor=PALETTE["card_edge"], framealpha=0.92, borderpad=0.22,
                  fontsize=5.9, handlelength=1.1)
        panel_title(ax, letter, "Threshold and reference-error sensitivity", x_letter=-0.22, y=1.07)

    save_figure(fig, "Figure_6")



if __name__ == "__main__":
    from draw_linkage_figure import draw_figure4_new
    draw_figure_1()
    draw_figure_2()
    draw_figure_3()
    draw_figure4_new()
    draw_figure_5()
    draw_figure_6()
    print("All 6 main figures generated successfully.")
