"""
Compact, high-density Nature Computational Science redesign of Supplementary Figures 1–7.
Multi-column editorial grids, raincloud half-violins, solid white-stroked markers,
shaded spectral curves, and tight spacing.
Reads directly from verified source_data CSVs without altering any data.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

from ncs_style import (
    DATA_ROOT, PALETTE, DOUBLE_COL, ONE_HALF_COL,
    apply_ncs_style, panel_title, style_axis,
    beeswarm_offsets, draw_half_violin, draw_rounded_card,
    add_footnote, save_figure,
)


def load_csv(fig_name, panel_name):
    return pd.read_csv(os.path.join(DATA_ROOT, fig_name, f"{panel_name}.csv"))


# =============================================================================
# SUPPLEMENTARY FIGURE 1  (Compact single-panel: 4.65 x 3.10 in)
# =============================================================================
def draw_supp_1():
    apply_ncs_style()
    fig, ax = plt.subplots(figsize=(ONE_HALF_COL, 2.90))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.84, bottom=0.24)

    df = load_csv("Supplementary_Figure_1", "panel_a")
    fams = [("RAMAN", "Raman"), ("LIBS", "LIBS"), ("SUGARCANE", "Sugarcane")]
    bw = 0.28

    for fi, (fk, fl) in enumerate(fams):
        v_eq = df[df["label"] == f"{fk} Equal-fold"]["y"].values[0]
        v_wt = df[df["label"] == f"{fk} Across-fold weighted"]["y"].values[0]

        ax.bar(fi - bw / 2 - 0.02, v_eq, width=bw, facecolor=PALETTE["coral"],
               edgecolor="white", lw=0.6, alpha=0.88, zorder=3)
        ax.bar(fi + bw / 2 + 0.02, v_wt, width=bw, facecolor=PALETTE["indigo"],
               edgecolor="white", lw=0.6, alpha=0.88, zorder=3)

        ax.text(fi - bw / 2 - 0.02, v_eq + 2.5, f"{v_eq:.1f}%", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color=PALETTE["coral_dk"])
        ax.text(fi + bw / 2 + 0.02, v_wt + 2.5, f"{v_wt:.0f}%", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color=PALETTE["indigo_dk"])

    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(range(3))
    ax.set_xticklabels([f[1] for f in fams], fontsize=7.0)
    ax.set_ylabel("Available (%)")
    style_axis(ax, grid_y=True)
    panel_title(ax, "a", "Bootstrap endpoint availability (5,000 draws)", x_letter=-0.14, y=1.07)

    handles = [
        Patch(facecolor=PALETTE["coral"], edgecolor="none", label="Equal-fold accuracy"),
        Patch(facecolor=PALETTE["indigo"], edgecolor="none", label="Across-fold pair-weighted"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, frameon=False, fontsize=6.4)

    save_figure(fig, "Supplementary_Figure_1")


# =============================================================================
# SUPPLEMENTARY FIGURE 2  (Compact 1-row 3-column strip: 7.09 x 2.65 in!)
# =============================================================================
def draw_supp_2():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 2.65))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.05, 1.05, 1.25],
        left=0.070, right=0.985, top=0.84, bottom=0.20, wspace=0.26,
    )

    series_spec = [
        ("real_AB",    "Real A+B",   PALETTE["indigo"], "o"),
        ("AA_blocks",  "A+A",        PALETTE["coral"],  "s"),
        ("permuted_B", "Permuted B", PALETTE["teal"],   "^"),
    ]

    for col_i, (pfile, letter, title) in enumerate([
        ("panel_a", "a", "Original PCA coordinates"),
        ("panel_b", "b", "Unit-variance PCA coordinates"),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        df = load_csv("Supplementary_Figure_2", pfile)
        for skey, slbl, col, mk in series_spec:
            sub = df[df["series"] == skey].sort_values("x")
            ax.plot(sub["x"], sub["y"], color=col, lw=1.35, marker=mk, markersize=3.5,
                    markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.45,
                    label=slbl, zorder=3)
        ax.set_ylim(-11.5, 2.5)
        ax.set_yticks([-10, -5, 0])
        ax.set_xticks([-4, -2, 0])
        ax.set_xlabel(r"$\log_{10}$ normalized penalty")
        if col_i == 0:
            ax.set_ylabel("Accuracy gain (pp)")
            ax.legend(loc="lower right", frameon=True, facecolor="white",
                      edgecolor=PALETTE["card_edge"], framealpha=0.92,
                      fontsize=5.8, borderpad=0.22)
        else:
            ax.set_yticklabels([])
        style_axis(ax, zero_h=True, grid_y=True)
        panel_title(ax, letter, title, x_letter=-0.20 if col_i == 0 else -0.10, y=1.07)

    # Panel c: CV-selected controls, every fold
    ax_c = fig.add_subplot(gs[0, 2])
    df_c = load_csv("Supplementary_Figure_2", "panel_c")
    cats = [("real_AB", "Real\nA+B"), ("AA_blocks", "A+A"), ("permuted_B", "Perm.\nB")]

    for ci, (ckey, clbl) in enumerate(cats):
        for rep, dx, col, col_dk in [
            ("original", -0.16, PALETTE["indigo"],  PALETTE["indigo_dk"]),
            ("scaled",    0.16, PALETTE["emerald"], PALETTE["emerald_dk"]),
        ]:
            sub = df_c[df_c["label"].str.startswith(f"{rep}_{ckey}_")]
            if len(sub) == 0:
                k = "purple" if rep == "original" else "green"
                sub = df_c[(df_c["label"].str.contains(ckey)) & (df_c["key"] == k)]
            vals = sub["y"].values
            offs = np.linspace(-0.055, 0.055, len(vals))
            ax_c.scatter(ci + dx + offs, vals, s=20, facecolor=col,
                         edgecolor="white", linewidth=0.45, zorder=3)
            m = np.mean(vals)
            ax_c.plot([ci + dx - 0.11, ci + dx + 0.11], [m, m], color=col_dk,
                      lw=1.9, solid_capstyle="round", zorder=4)

    ax_c.set_xlim(-0.55, 2.55)
    ax_c.set_ylim(-11.5, 2.5)
    ax_c.set_yticks([-10, -5, 0])
    ax_c.set_yticklabels([])
    ax_c.set_xticks(range(3))
    ax_c.set_xticklabels([c[1] for c in cats], fontsize=6.4)
    style_axis(ax_c, zero_h=True, grid_y=True)
    leg_c = [
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc=PALETTE["indigo"],
               mec="white", mew=0.45, label="Original"),
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc=PALETTE["emerald"],
               mec="white", mew=0.45, label="Scaled"),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", ncol=2, frameon=True,
                facecolor="white", edgecolor=PALETTE["card_edge"], framealpha=0.92,
                fontsize=5.8, borderpad=0.22)
    panel_title(ax_c, "c", "Cross-validated controls across folds", x_letter=-0.10, y=1.07)

    save_figure(fig, "Supplementary_Figure_2")


# =============================================================================
# SUPPLEMENTARY FIGURE 3  (Compact 2-row editorial grid: 7.09 x 4.55 in!)
# Row 0: a (System-average rainclouds 50%) | b (LIBS target rainclouds 50%)
# Row 1: c (Training-CV action selection 10th-90th range)
# =============================================================================
def draw_supp_3():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 4.55))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.075, right=0.985, top=0.925, bottom=0.485, wspace=0.24,
    )
    gs_bot = gridspec.GridSpec(
        1, 1, figure=fig,
        left=0.175, right=0.985, top=0.355, bottom=0.105,
    )

    # Panel a: System-average contrasts
    ax_a = fig.add_subplot(gs_top[0, 0])
    df_a = load_csv("Supplementary_Figure_3", "panel_a")
    sys_list = [("RAMAN", "Raman"), ("LIBS", "LIBS"), ("SUGARCANE", "Sugarcane")]
    for si, (sk, sl) in enumerate(sys_list):
        for mkey, dx, side, col, col_dk in [
            ("ridge10",   -0.16, "left",  PALETTE["coral"],  PALETTE["coral_dk"]),
            ("ridge_cv6",  0.16, "right", PALETTE["indigo"], PALETTE["indigo_dk"]),
        ]:
            vals = df_a[df_a["label"].str.startswith(f"{sk}_{mkey}_")]["y"].values
            draw_half_violin(ax_a, vals, si + dx + (-0.04 if side == "left" else 0.04),
                             side=side, width=0.16, color=col, alpha=0.20, edge_alpha=0.5)
            offs = beeswarm_offsets(vals, width=0.045, n_bins=11)
            ax_a.scatter(si + dx + offs, vals, s=9, facecolor=col,
                         edgecolor="white", linewidth=0.3, alpha=0.88, zorder=3)
            med = np.median(vals)
            ax_a.plot([si + dx - 0.10, si + dx + 0.10], [med, med],
                      color=col_dk, lw=1.9, solid_capstyle="round", zorder=4)
    ax_a.set_xlim(-0.58, 2.58)
    ax_a.set_ylim(-11.2, 9.2)
    ax_a.set_yticks([-10, -5, 0, 5])
    ax_a.set_xticks(range(3))
    ax_a.set_xticklabels([s[1] for s in sys_list])
    ax_a.set_ylabel("Accuracy difference (pp)")
    style_axis(ax_a, zero_h=True, grid_y=True)
    panel_title(ax_a, "a", "System-average acquisition contrasts", x_letter=-0.16, y=1.06)

    # Panel b: LIBS target-level contrasts
    ax_b = fig.add_subplot(gs_top[0, 1])
    df_b = load_csv("Supplementary_Figure_3", "panel_b")
    ox_list = [("K2O", r"K$_2$O"), ("Na2O", r"Na$_2$O"), ("P2O5", r"P$_2$O$_5$")]
    for oi, (ok, ol) in enumerate(ox_list):
        for mkey, dx, side, col, col_dk in [
            ("ridge10",   -0.16, "left",  PALETTE["coral"],  PALETTE["coral_dk"]),
            ("ridge_cv6",  0.16, "right", PALETTE["indigo"], PALETTE["indigo_dk"]),
        ]:
            vals = df_b[(df_b["label"].str.startswith(f"{ok}_")) &
                        (df_b["label"].str.endswith(f"_{mkey}"))]["y"].values
            draw_half_violin(ax_b, vals, oi + dx + (-0.04 if side == "left" else 0.04),
                             side=side, width=0.16, color=col, alpha=0.20, edge_alpha=0.5)
            offs = beeswarm_offsets(vals, width=0.045, n_bins=11)
            ax_b.scatter(oi + dx + offs, vals, s=9, facecolor=col,
                         edgecolor="white", linewidth=0.3, alpha=0.88, zorder=3)
            med = np.median(vals)
            ax_b.plot([oi + dx - 0.10, oi + dx + 0.10], [med, med],
                      color=col_dk, lw=1.9, solid_capstyle="round", zorder=4)
    ax_b.set_xlim(-0.58, 2.58)
    ax_b.set_ylim(-5.6, 4.2)
    ax_b.set_yticks([-4, -2, 0, 2, 4])
    ax_b.set_xticks(range(3))
    ax_b.set_xticklabels([o[1] for o in ox_list])
    style_axis(ax_b, zero_h=True, grid_y=True)
    leg_ab = [
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=PALETTE["coral"],
               mec="white", mew=0.5, label="Fixed Ridge"),
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=PALETTE["indigo"],
               mec="white", mew=0.5, label="CV Ridge"),
    ]
    ax_b.legend(handles=leg_ab, loc="upper right", bbox_to_anchor=(1.0, 1.18),
                ncol=2, frameon=False)
    panel_title(ax_b, "b", "LIBS oxide-target contrasts", x_letter=-0.12, y=1.06)

    # Panel c: Training-CV action selection
    ax_c = fig.add_subplot(gs_bot[0, 0])
    df_c = load_csv("Supplementary_Figure_3", "panel_c")
    labels_c = [lbl.replace("Libs", "LIBS") for lbl in df_c["label"].tolist()]
    y_pos = list(range(len(df_c) - 1, -1, -1))
    for yp in [4, 2, 0]:
        ax_c.axhspan(yp - 0.5, yp + 0.5, color=PALETTE["card_bg"], alpha=0.8, zorder=0)
    for idx, row in df_c.iterrows():
        yp = y_pos[idx]
        is_rep = "repeat" in row["label"].lower()
        col = PALETTE["coral"] if is_rep else PALETTE["indigo"]
        ax_c.hlines(yp, row["lo"], row["hi"], color=col, lw=2.0, alpha=0.85, zorder=2)
        ax_c.scatter([row["value"]], [yp], s=30, facecolor=col,
                     edgecolor="white", linewidth=0.6, zorder=3)
    ax_c.set_ylim(-0.6, len(df_c) - 0.4)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(labels_c, fontsize=6.4)
    ax_c.set_xlim(-2.4, 5.8)
    ax_c.set_xticks([-2, 0, 2, 4, 6])
    ax_c.set_xlabel("Advantage (pp)")
    style_axis(ax_c, zero_v=True, grid_x=True)
    panel_title(ax_c, "c", "Training-CV action selection (10th–90th percentile range)",
                x_letter=-0.18, y=1.08)

    save_figure(fig, "Supplementary_Figure_3")


# =============================================================================
# SUPPLEMENTARY FIGURE 4  (Compact 1-row 3-column strip: 7.09 x 2.75 in!)
# =============================================================================
def draw_supp_4():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 2.75))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[0.95, 1.15, 1.10],
        left=0.070, right=0.985, top=0.84, bottom=0.18, wspace=0.25,
    )

    # Panel a: LIBS all penalty-grid contrasts
    ax_a = fig.add_subplot(gs[0, 0])
    df_a = load_csv("Supplementary_Figure_4", "panel_a")
    a_groups = [
        ("original_CV_BASE6_",         "Orig\n6",   PALETTE["indigo"],  PALETTE["indigo_dk"]),
        ("original_CV_WIDE_",          "Orig\n9",   PALETTE["indigo"],  PALETTE["indigo_dk"]),
        ("pc_unit_variance_CV_BASE6_", "Scal.\n6",  PALETTE["emerald"], PALETTE["emerald_dk"]),
        ("pc_unit_variance_CV_WIDE_",  "Scal.\n9",  PALETTE["emerald"], PALETTE["emerald_dk"]),
    ]
    for gi, (pref, glbl, col, col_dk) in enumerate(a_groups):
        vals = df_a[df_a["label"].str.startswith(pref)]["y"].values
        offs = np.linspace(-0.09, 0.09, len(vals))
        ax_a.scatter(gi + offs, vals, s=20, facecolor=col, edgecolor="white",
                     linewidth=0.45, zorder=3)
        m = np.mean(vals)
        ax_a.plot([gi - 0.22, gi + 0.22], [m, m], color=col_dk, lw=1.9,
                  solid_capstyle="round", zorder=4)
    ax_a.set_xlim(-0.55, 3.55)
    ax_a.set_ylim(-0.85, 1.40)
    ax_a.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_a.set_xticks(range(4))
    ax_a.set_xticklabels([g[1] for g in a_groups], fontsize=6.1)
    ax_a.set_ylabel("Accuracy gain (pp)")
    style_axis(ax_a, zero_h=True, grid_y=True)
    panel_title(ax_a, "a", "LIBS penalty-grid contrasts", x_letter=-0.24, y=1.07)

    # Panel b: Mango chronological contrasts
    ax_b = fig.add_subplot(gs[0, 1])
    df_b = load_csv("Supplementary_Figure_4", "panel_b")
    cohs = [
        ("instrument_high_2017",   "Hi17"),
        ("instrument_low_2017",    "Lo17"),
        ("instrument_mid_2017",    "Mi17"),
        ("temperature_15006_2017", "T17"),
        ("temperature_15006_2018", "T18"),
    ]
    methods = [
        ("original",         "Orig", -0.18, PALETTE["indigo"],  "o"),
        ("pc_unit_variance", "Scal",  0.00, PALETTE["emerald"], "s"),
        ("PLS_original_PCs", "PLS",   0.18, PALETTE["amber"],   "D"),
    ]
    for ci, (ck, cl) in enumerate(cohs):
        for mk_name, mlbl, dx, col, mk in methods:
            val = df_b[df_b["label"] == f"{ck}_{mk_name}"]["y"].values[0]
            ax_b.vlines(ci + dx, 0, val, color=col, lw=1.1, alpha=0.65, zorder=2)
            ax_b.scatter([ci + dx], [val], s=22, marker=mk, facecolor=col,
                         edgecolor="white", linewidth=0.45, zorder=3)
    ax_b.set_xlim(-0.55, 4.55)
    ax_b.set_ylim(-3.2, 1.2)
    ax_b.set_yticks([-3, -2, -1, 0, 1])
    ax_b.set_xticks(range(5))
    ax_b.set_xticklabels([c[1] for c in cohs], fontsize=6.2)
    style_axis(ax_b, zero_h=True, grid_y=True)
    leg_b = [
        Line2D([0], [0], marker=mk, ls="none", ms=4.0, mfc=col, mec="white", mew=0.4, label=mlbl)
        for _, mlbl, _, col, mk in methods
    ]
    ax_b.legend(handles=leg_b, loc="lower left", ncol=3, frameon=True,
                facecolor="white", edgecolor=PALETTE["card_edge"], framealpha=0.92,
                fontsize=5.6, borderpad=0.20, columnspacing=0.6)
    panel_title(ax_b, "b", "Mango chronological contrasts", x_letter=-0.14, y=1.07)

    # Panel c: Fixed rule vs each fixed action
    ax_c = fig.add_subplot(gs[0, 2])
    df_c = load_csv("Supplementary_Figure_4", "panel_c")
    for ci, (ck, cl) in enumerate(cohs):
        v_rep = df_c[df_c["label"] == f"{ck}_always_repeat"]["y"].values[0]
        v_sw  = df_c[df_c["label"] == f"{ck}_always_switch"]["y"].values[0]
        ax_c.vlines(ci - 0.12, 0, v_rep, color=PALETTE["teal"], lw=1.2, alpha=0.65, zorder=2)
        ax_c.vlines(ci + 0.12, 0, v_sw,  color=PALETTE["rose"], lw=1.2, alpha=0.65, zorder=2)
        ax_c.scatter([ci - 0.12], [v_rep], s=24, facecolor=PALETTE["teal"],
                     edgecolor="white", linewidth=0.45, zorder=3)
        ax_c.scatter([ci + 0.12], [v_sw],  s=24, facecolor=PALETTE["rose"],
                     edgecolor="white", linewidth=0.45, zorder=3)
    ax_c.set_xlim(-0.55, 4.55)
    ax_c.set_ylim(-1.65, 1.85)
    ax_c.set_yticks([-1, 0, 1])
    ax_c.set_xticks(range(5))
    ax_c.set_xticklabels([c[1] for c in cohs], fontsize=6.2)
    style_axis(ax_c, zero_h=True, grid_y=True)
    leg_c = [
        Line2D([0], [0], marker="o", ls="none", ms=4.0, mfc=PALETTE["teal"],
               mec="white", mew=0.4, label="vs. repeat"),
        Line2D([0], [0], marker="o", ls="none", ms=4.0, mfc=PALETTE["rose"],
               mec="white", mew=0.4, label="vs. 2nd cond."),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", ncol=2, frameon=True,
                facecolor="white", edgecolor=PALETTE["card_edge"], framealpha=0.92,
                fontsize=5.6, borderpad=0.20, columnspacing=0.6)
    panel_title(ax_c, "c", "Fixed rule versus static actions", x_letter=-0.14, y=1.07)

    save_figure(fig, "Supplementary_Figure_4")


# =============================================================================
# SUPPLEMENTARY FIGURE 5  (Compact 2x2 spectral gallery: 7.09 x 4.20 in!)
# =============================================================================
def draw_supp_5():
    apply_ncs_style()
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL, 4.20))
    fig.subplots_adjust(left=0.075, right=0.980, top=0.92, bottom=0.11,
                        hspace=0.44, wspace=0.24)

    specs = [
        (axes[0, 0], "panel_a", "a", "Raman spectra", r"Raman shift (cm$^{-1}$)",
         [("Anton532", "Anton532", PALETTE["teal"], 0.85, 0.12),
          ("Timegate", "Timegate", PALETTE["indigo"], 0.85, 0.10)],
         (-0.02, 1.06), [0.0, 0.5, 1.0], "upper right"),
        (axes[0, 1], "panel_b", "b", "LIBS spectra", "Wavelength (nm)",
         [("earth|3mj", "Earth 3 mJ", PALETTE["teal"], 0.72, 0.14),
          ("mars|9mj", "Mars 9 mJ", PALETTE["indigo"], 0.72, 0.10)],
         (-0.02, 1.06), [0.0, 0.5, 1.0], "upper right"),
        (axes[1, 0], "panel_c", "c", "Wheat NIR spectra", "Wavelength (nm)",
         [("A1", "A1", PALETTE["teal"], 1.35, 0.10),
          ("C1", "C1", PALETTE["indigo"], 1.35, 0.08)],
         (-1.08, 1.08), [-1.0, 0.0, 1.0], "lower right"),
        (axes[1, 1], "panel_d", "d", "Grapevine NIR spectra", "Wavelength (nm)",
         [("MicroNIR", "MicroNIR", PALETTE["teal"], 1.35, 0.10),
          ("NeoSpectra", "NeoSpectra", PALETTE["indigo"], 1.35, 0.08)],
         (-0.02, 1.06), [0.0, 0.5, 1.0], "lower right"),
    ]

    for ax, pfile, letter, title, xlabel, conds, ylim, yticks, leg_loc in specs:
        df = load_csv("Supplementary_Figure_5", pfile)
        for ck, clbl, col, lw, fa in conds:
            sub = df[df["condition"] == ck].sort_values("spectral_coordinate")
            ax.fill_between(sub["spectral_coordinate"], 0, sub["display_normalized_signal"],
                            color=col, alpha=fa, zorder=1)
            ax.plot(sub["spectral_coordinate"], sub["display_normalized_signal"],
                    color=col, lw=lw, label=clbl, zorder=2)
        ax.set_xlim(df["spectral_coordinate"].min(), df["spectral_coordinate"].max())
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Response / peak")
        style_axis(ax, zero_h=(ylim[0] < -0.5), grid_y=True)
        ax.legend(loc=leg_loc, ncol=2 if ylim[0] < -0.5 or "Grapevine" in title else 1,
                  frameon=True, facecolor="white", edgecolor=PALETTE["card_edge"],
                  framealpha=0.92, borderpad=0.22)
        panel_title(ax, letter, title, x_letter=-0.14, y=1.06)

    save_figure(fig, "Supplementary_Figure_5")


# =============================================================================
# SUPPLEMENTARY FIGURE 6  (Compact 3x2 grid: 7.09 x 6.35 in — down from 8.95!)
# =============================================================================
def draw_supp_6():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 6.15))
    fig.text(0.02, 0.980, "Computational choices propagate to accepted LIBS comparisons",
             fontsize=8.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="top")
    fig.text(0.02, 0.954, "150 materials  |  60 fit / 60 cal / 30 test per fold  |  3 targets  |  56 directions  |  32 scan plans",
             fontsize=6.2, color=PALETTE["slate"], ha="left", va="top")

    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        height_ratios=[1.05, 1.15, 1.15],
        hspace=0.52, wspace=0.28,
        left=0.085, right=0.975, top=0.900, bottom=0.068,
    )

    # --- Panel a: Acquisition preference ---
    ax_a = fig.add_subplot(gs[0, 0])
    df_a = load_csv("Supplementary_Figure_6", "panel_a")
    cols_a = [
        ("original", "fixed10", "Orig.\nfixed", PALETTE["coral"],   PALETTE["coral_dk"]),
        ("original", "CV6",     "Orig.\nCV",    PALETTE["indigo"],  PALETTE["indigo_dk"]),
        ("scaled",   "fixed10", "Scal.\nfixed", PALETTE["teal"],    PALETTE["teal_dk"]),
        ("scaled",   "CV6",     "Scal.\nCV",    PALETTE["emerald"], PALETTE["emerald_dk"]),
    ]
    for fold in sorted(df_a["fold"].unique()):
        ys = [df_a[(df_a["fold"] == fold) & (df_a["representation"] == rep) &
                   (df_a["budget"] == bud)]["advantage_pp"].values[0]
              for rep, bud, *_ in cols_a]
        ax_a.plot(range(4), ys, color=PALETTE["connector"], lw=0.75, zorder=1)

    for xi, (rep, bud, xlbl, col, col_dk) in enumerate(cols_a):
        vals = df_a[(df_a["representation"] == rep) & (df_a["budget"] == bud)]["advantage_pp"].values
        ax_a.scatter(np.full(len(vals), xi), vals, s=22, facecolor=col,
                     edgecolor="white", linewidth=0.5, zorder=3)
        m = np.mean(vals)
        ax_a.plot([xi - 0.20, xi + 0.20], [m, m], color=col_dk, lw=2.0,
                  solid_capstyle="round", zorder=4)
        y_txt, va = (vals.min() - 0.16, "top") if xi == 0 else (vals.max() + 0.16, "bottom")
        ax_a.text(xi, y_txt, f"{m:+.2f}".replace("-", "−"), ha="center", va=va,
                  fontsize=6.3, fontweight="bold", color=col_dk)

    ax_a.set_xlim(-0.48, 3.48)
    ax_a.set_ylim(-2.40, 1.18)
    ax_a.set_yticks([-2.0, -1.0, 0.0, 1.0])
    ax_a.set_xticks(range(4))
    ax_a.set_xticklabels([c[2] for c in cols_a], fontsize=6.2)
    ax_a.set_ylabel("Second − repeat (pp)")
    style_axis(ax_a, zero_h=True, grid_y=True)
    panel_title(ax_a, "a", "Acquisition preference across folds", x_letter=-0.18, y=1.08)

    # --- Panel b: 2x2 Action transition matrix ---
    ax_b = fig.add_subplot(gs[0, 1])
    df_b = load_csv("Supplementary_Figure_6", "panel_b")
    mat = np.array([
        [df_b.iloc[0]["new_repeat"], df_b.iloc[0]["new_switch"]],
        [df_b.iloc[1]["new_repeat"], df_b.iloc[1]["new_switch"]],
    ])
    total = mat.sum()
    cell_fills = [[PALETTE["coral_lt"], PALETTE["emerald_lt"]], [PALETTE["rose_lt"], PALETTE["teal_lt"]]]
    cell_edges = [[PALETTE["coral"], PALETTE["emerald"]], [PALETTE["rose"], PALETTE["teal"]]]
    cell_ink   = [[PALETTE["coral_dk"], PALETTE["emerald_dk"]], [PALETTE["rose_dk"], PALETTE["teal_dk"]]]
    ax_b.set_xlim(0, 2)
    ax_b.set_ylim(0, 2)
    for r in range(2):
        for c in range(2):
            y0 = 1 - r
            draw_rounded_card(ax_b, c + 0.04, y0 + 0.06, 0.92, 0.88,
                              fc=cell_fills[r][c], ec=cell_edges[r][c], lw=0.75, radius=0.06, zorder=2)
            cnt = int(mat[r, c])
            ax_b.text(c + 0.5, y0 + 0.58, f"{cnt}", ha="center", va="center",
                      fontsize=10.5, fontweight="bold", color=cell_ink[r][c], zorder=3)
            ax_b.text(c + 0.5, y0 + 0.28, f"({100.0 * cnt / total:.1f}%)", ha="center", va="center",
                      fontsize=6.1, color=PALETTE["slate"], zorder=3)
    ax_b.set_xticks([0.5, 1.5])
    ax_b.set_xticklabels(["Repeat", "Second cond."], fontsize=6.4)
    ax_b.set_yticks([0.5, 1.5])
    ax_b.set_yticklabels(["Second\ncond.", "Repeat"], fontsize=6.4)
    ax_b.set_xlabel("CV Ridge action")
    ax_b.set_ylabel("Fixed Ridge")
    for sp in ax_b.spines.values():
        sp.set_visible(False)
    ax_b.tick_params(length=0)
    panel_title(ax_b, "b", "Training action transitions (117/840 changed)", x_letter=-0.18, y=1.08)

    # --- Panels c & d: Accepted-set changes ---
    def plot_changes(ax, df, col_prefix, letter, title):
        cats = [
            ("added",                     "Added",        PALETTE["teal"],   PALETTE["teal_lt"],   PALETTE["teal_dk"]),
            ("removed",                   "Removed",      PALETTE["coral"],  PALETTE["coral_lt"],  PALETTE["coral_dk"]),
            ("accepted_orientation_flip", "Sign\nreversal", PALETTE["indigo"], PALETTE["indigo_lt"], PALETTE["indigo_dk"]),
        ]
        bar_w = 0.34
        for ci, (cname, clbl, col, col_lt, col_dk) in enumerate(cats):
            for bi, (contrast, dx, hatch, fc) in enumerate([
                ("primary_total",          -bar_w / 2 - 0.02, None,  col),
                ("primary_action_only_CV",  bar_w / 2 + 0.02, "///", col_lt),
            ]):
                sub = df[df["contrast"] == contrast]
                fold_vals = (sub[f"{col_prefix}_{cname}"] / sub["n_batches"]).values
                mean_v = np.mean(fold_vals)
                ax.bar(ci + dx, mean_v, width=bar_w, facecolor=fc,
                       edgecolor=col_dk if bi == 0 else col, linewidth=0.75,
                       alpha=0.85 if bi == 0 else 1.0, hatch=hatch, zorder=2)
                ax.scatter(np.full(len(fold_vals), ci + dx), fold_vals,
                           s=11, facecolor=col_dk, edgecolor="white", linewidth=0.35, zorder=4)
                fmt = f"{mean_v:.2f}" if mean_v < 5 else f"{mean_v:.1f}"
                ax.text(ci + dx, max(fold_vals.max(), mean_v) + 3.5, fmt,
                        ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col_dk)

        ax.set_xlim(-0.58, 2.58)
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 40, 80, 120])
        ax.set_xticks(range(3))
        ax.set_xticklabels([c[1] for c in cats], fontsize=6.2)
        ax.set_ylabel("Changed / 435 pairs")
        style_axis(ax, grid_y=True)
        leg_h = [
            Patch(facecolor=PALETTE["slate"], edgecolor="none", alpha=0.75, label="Solid: full pipeline"),
            Patch(facecolor="white", edgecolor=PALETTE["slate"], lw=0.7, hatch="///", label="Hatched: action only (CV fixed)"),
        ]
        ax.legend(handles=leg_h, loc="upper right", frameon=True, facecolor="white",
                  edgecolor=PALETTE["card_edge"], framealpha=0.92, fontsize=5.6, borderpad=0.22)
        panel_title(ax, letter, title, x_letter=-0.18, y=1.07)

    plot_changes(fig.add_subplot(gs[1, 0]), load_csv("Supplementary_Figure_6", "panel_c"),
                 "det", "c", "Accepted-set changes (consistent e-BH)")
    plot_changes(fig.add_subplot(gs[1, 1]), load_csv("Supplementary_Figure_6", "panel_d"),
                 "U_expected", "d", "Accepted-set changes (U-eBH)")

    # --- Panel e: Output and empirical FDP ---
    ax_e = fig.add_subplot(gs[2, 0])
    df_e = load_csv("Supplementary_Figure_6", "panel_e").set_index("contrast")
    pts_e = [
        ("1 Fixed / old",     df_e.loc["primary_total", "old_U_n"] / 435 * 100,
                              df_e.loc["primary_total", "old_U_FDP"] * 100,
                              "o", PALETTE["rose"], (5, 5)),
        ("2 CV / old",        df_e.loc["primary_direct_old_action", "new_U_n"] / 435 * 100,
                              df_e.loc["primary_direct_old_action", "new_U_FDP"] * 100,
                              "s", PALETTE["teal"], (7, -7)),
        ("3 CV / own",        df_e.loc["primary_total", "new_U_n"] / 435 * 100,
                              df_e.loc["primary_total", "new_U_FDP"] * 100,
                              "D", PALETTE["indigo"], (0, 8)),
        ("4 Scaled CV / own", df_e.loc["coordinate_total", "new_U_n"] / 435 * 100,
                              df_e.loc["coordinate_total", "new_U_FDP"] * 100,
                              "^", PALETTE["emerald"], (0, -10)),
    ]
    ax_e.axhline(10.0, color=PALETTE["muted"], linestyle=(0, (3.0, 2.2)), lw=0.80, zorder=1)
    ax_e.text(49.2, 10.2, "Nominal FDR 10%", ha="right", va="bottom",
              fontsize=6.0, color=PALETTE["slate"])

    for idx_num, (lbl, xv, yv, mk, col, (ox, oy)) in enumerate(pts_e, 1):
        ax_e.scatter([xv], [yv], s=40, marker=mk, facecolor=col,
                     edgecolor="white", linewidth=0.65, label=lbl, zorder=4)
        ax_e.annotate(str(idx_num), (xv, yv), xytext=(ox, oy),
                      textcoords="offset points", ha="center", va="center",
                      fontsize=6.2, fontweight="bold", color=PALETTE["ink"])

    ax_e.set_xlim(28, 50)
    ax_e.set_ylim(4.8, 12.2)
    ax_e.set_xticks([30, 35, 40, 45, 50])
    ax_e.set_yticks([5, 7.5, 10, 12])
    ax_e.set_xlabel("Expected U-eBH output (%)")
    ax_e.set_ylabel("Mean empirical FDP (%)")
    style_axis(ax_e, grid_y=True, grid_x=True)
    ax_e.legend(loc="upper left", ncol=2, frameon=True, facecolor="white",
                edgecolor=PALETTE["card_edge"], framealpha=0.92, fontsize=5.5,
                borderpad=0.22, columnspacing=0.6)
    panel_title(ax_e, "e", "Accepted yield and empirical FDP", x_letter=-0.18, y=1.08)

    # --- Panel f: Traceable material comparisons ---
    gs_f = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2, 1], hspace=0.58)
    df_f = load_csv("Supplementary_Figure_6", "panel_f")
    for r_idx in range(2):
        ax_fi = fig.add_subplot(gs_f[r_idx, 0])
        row = df_f.iloc[r_idx]
        ax_fi.axvline(0, color=PALETTE["muted"], linestyle=(0, (3, 2.2)), lw=0.72, zorder=1)
        items = [
            (2, row["reference_gap"],      PALETTE["teal"],   PALETTE["teal"]),
            (1, row["old_prediction_gap"], PALETTE["coral"],  PALETTE["coral"] if bool(row["old_accepted"]) else "white"),
            (0, row["new_prediction_gap"], PALETTE["indigo"], PALETTE["indigo"] if bool(row["new_accepted"]) else "white"),
        ]
        for yp, val, ec, fc in items:
            ax_fi.scatter([val], [yp], s=28, facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=4)
            ax_fi.text(val + 0.08, yp, f"{val:+.2f}".replace("-", "−"),
                       ha="left", va="center", fontsize=6.0, color=PALETTE["ink"])
        ax_fi.set_xlim(-1.45, 1.65)
        ax_fi.set_xticks([-1, 0, 1])
        ax_fi.set_ylim(-0.55, 2.55)
        ax_fi.set_yticks([2, 1, 0])
        ax_fi.set_yticklabels(["Reference", "Fixed / switch", "CV / repeat"], fontsize=6.0)
        ax_fi.spines["left"].set_visible(False)
        ax_fi.tick_params(axis="y", length=0)
        ax_fi.set_title(f"Na$_2$O: {row['material_i']} − {row['material_j']}",
                        fontsize=6.4, fontweight="medium", color=PALETTE["slate"], loc="left", pad=2.0)
        if r_idx == 0:
            panel_title(ax_fi, "f", "Illustrative material-pair comparisons", x_letter=-0.28, y=1.26)
        else:
            ax_fi.set_xlabel("Signed difference (oxide units)")

    save_figure(fig, "Supplementary_Figure_6")


# =============================================================================
# SUPPLEMENTARY FIGURE 7  (Compact 3x2 grid: 7.09 x 6.45 in — down from 8.95!)
# =============================================================================
def draw_supp_7():
    apply_ncs_style()
    fig = plt.figure(figsize=(DOUBLE_COL, 6.25))
    fig.text(0.02, 0.980, "Tree and kernel controls locate representation dependence",
             fontsize=8.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="top")
    fig.text(0.02, 0.954, "LIBS  |  120 fit / 30 test materials  |  5 fixed folds  |  3 targets  |  56 directions  |  32 scan plans",
             fontsize=6.2, color=PALETTE["slate"], ha="left", va="top")

    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        height_ratios=[1.10, 1.15, 0.98],
        hspace=0.52, wspace=0.28,
        left=0.085, right=0.975, top=0.900, bottom=0.072,
    )

    # --- Panel a: Acquisition preference by predictor ---
    ax_a = fig.add_subplot(gs[0, 0])
    df_a = load_csv("Supplementary_Figure_7", "panel_a")
    pred_groups = [
        ("Ridge_CV", 0, 1, PALETTE["coral"],  PALETTE["coral_dk"]),
        ("RF",       2, 3, PALETTE["teal"],   PALETTE["teal_dk"]),
        ("RBF_CV",   4, 5, PALETTE["indigo"], PALETTE["indigo_dk"]),
    ]
    for mname, x0, x1, col, col_dk in pred_groups:
        sub = df_a[df_a["model"] == mname]
        orig = sub[sub["representation"] == "original"].set_index("fold")["advantage_pp"]
        scal = sub[sub["representation"] == "scaled"].set_index("fold")["advantage_pp"]
        for f in orig.index:
            ax_a.plot([x0, x1], [orig.loc[f], scal.loc[f]],
                      color=PALETTE["connector"], lw=0.75, zorder=1)
        ax_a.scatter(np.full(len(orig), x0), orig.values, s=22, facecolor=col,
                     edgecolor="white", linewidth=0.5, zorder=3)
        ax_a.scatter(np.full(len(scal), x1), scal.values, s=22, facecolor="white",
                     edgecolor=col, linewidth=1.0, zorder=3)
        m0, m1 = orig.mean(), scal.mean()
        ax_a.plot([x0 - 0.24, x0 + 0.24], [m0, m0], color=col_dk, lw=2.0, solid_capstyle="round", zorder=4)
        ax_a.plot([x1 - 0.24, x1 + 0.24], [m1, m1], color=col_dk, lw=2.0, solid_capstyle="round", zorder=4)
        ax_a.text(x0, orig.max() + 0.14, f"{m0:+.2f}", ha="center", va="bottom",
                  fontsize=6.0, fontweight="bold", color=col_dk)
        ax_a.text(x1, scal.min() - 0.16, f"{m1:+.2f}".replace("-", "−"), ha="center", va="top",
                  fontsize=6.0, fontweight="bold", color=col_dk)

    ax_a.set_xlim(-0.6, 5.6)
    ax_a.set_ylim(-1.18, 1.98)
    ax_a.set_yticks([-1.0, 0.0, 1.0])
    ax_a.set_xticks(range(6))
    ax_a.set_xticklabels(["Ridge\nOrig", "Ridge\nScal", "RF\nOrig", "RF\nScal", "RBF\nOrig", "RBF\nScal"],
                         fontsize=5.9)
    ax_a.set_ylabel("Second − repeat (pp)")
    style_axis(ax_a, zero_h=True, grid_y=True)
    panel_title(ax_a, "a", "Acquisition preference by predictor", x_letter=-0.18, y=1.08)

    # --- Panel b: Scaling effects across targets ---
    ax_b = fig.add_subplot(gs[0, 1])
    df_b = load_csv("Supplementary_Figure_7", "panel_b")
    piv_b = df_b.pivot(index=["fold", "model", "target"], columns="representation", values="advantage_pp").reset_index()
    piv_b["effect"] = piv_b["scaled"] - piv_b["original"]

    targets_b = [("Na2O", r"Na$_2$O"), ("K2O", r"K$_2$O"), ("P2O5", r"P$_2$O$_5$")]
    models_b = [
        ("Ridge_CV", "Ridge CV",     -0.22, PALETTE["coral"],  PALETTE["coral_dk"]),
        ("RF",       "Random forest", 0.00, PALETTE["teal"],   PALETTE["teal_dk"]),
        ("RBF_CV",   "RBF kernel CV", 0.22, PALETTE["indigo"], PALETTE["indigo_dk"]),
    ]
    for ti, (tk, tl) in enumerate(targets_b):
        for mk, mlbl, dx, col, col_dk in models_b:
            vals = piv_b[(piv_b["target"] == tk) & (piv_b["model"] == mk)]["effect"].values
            offs = np.linspace(-0.045, 0.045, len(vals))
            ax_b.scatter(ti + dx + offs, vals, s=18, facecolor=col,
                         edgecolor="white", linewidth=0.45, zorder=3)
            m = np.mean(vals)
            ax_b.plot([ti + dx - 0.08, ti + dx + 0.08], [m, m], color=col_dk,
                      lw=1.9, solid_capstyle="round", zorder=4)
    ax_b.set_xlim(-0.55, 2.55)
    ax_b.set_ylim(-4.2, 0.85)
    ax_b.set_yticks([-4, -2, 0])
    ax_b.set_xticks(range(3))
    ax_b.set_xticklabels([t[1] for t in targets_b], fontsize=6.8)
    ax_b.set_ylabel("Scaling effect (pp)")
    style_axis(ax_b, zero_h=True, grid_y=True)
    leg_b = [
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc=col, mec="white", mew=0.45, label=mlbl)
        for _, mlbl, _, col, _ in models_b
    ]
    ax_b.legend(handles=leg_b, loc="lower left", frameon=True, facecolor="white",
                edgecolor=PALETTE["card_edge"], framealpha=0.92, fontsize=5.8, borderpad=0.22)
    panel_title(ax_b, "b", "Coordinate-scaling effects by oxide target", x_letter=-0.18, y=1.08)

    # --- Panel c: Tree scaling boundary scorecard ---
    ax_c = fig.add_subplot(gs[1, 0])
    df_c = load_csv("Supplementary_Figure_7", "panel_c").set_index("check")["value"]
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.axis("off")

    rows_c = [
        ("Compared forecasts",               f"{int(df_c['RF_prediction_instances_compared']):,}"),
        ("Changed forecasts (>1e−12)",       f"{int(df_c['RF_changed_prediction_instances'])}"),
        ("Matching tree structures",         f"{int(df_c['RF_matching_tree_structures']):,} / {int(df_c['RF_total_tree_structures']):,}"),
        ("Maximum forecast change",          f"{int(df_c['max_RF_prediction_change'])}"),
        ("Max context E2 contrast change",   "0 pp"),
    ]
    ax_c.plot([0.0, 1.0], [0.95, 0.95], color=PALETTE["ink"], lw=0.75)
    for ri, (lbl, val) in enumerate(rows_c):
        ry = 0.84 - ri * 0.185
        if ri % 2 == 1:
            draw_rounded_card(ax_c, 0.0, ry - 0.085, 1.0, 0.17,
                              fc=PALETTE["card_bg"], ec="none", lw=0, radius=0.015, zorder=0)
        ax_c.text(0.02, ry, lbl, ha="left", va="center", fontsize=6.4, color=PALETTE["slate"])
        ax_c.text(0.98, ry, val, ha="right", va="center", fontsize=6.8,
                  fontweight="bold", color=PALETTE["teal_dk"] if val.startswith("0") else PALETTE["ink"])
    ax_c.plot([0.0, 1.0], [0.01, 0.01], color=PALETTE["card_edge"], lw=0.65)
    panel_title(ax_c, "c", "Random-forest scaling invariance checks", x_letter=-0.18, y=1.06)

    # --- Panel d: RBF context preferences scatter ---
    ax_d = fig.add_subplot(gs[1, 1])
    df_d = load_csv("Supplementary_Figure_7", "panel_d")
    d_specs = [
        ("Na2O", r"Na$_2$O", "o", PALETTE["teal"]),
        ("K2O",  r"K$_2$O",  "^", PALETTE["indigo"]),
        ("P2O5", r"P$_2$O$_5$", "s", PALETTE["emerald"]),
    ]
    ax_d.plot([-12, 27], [-12, 27], color=PALETTE["muted"], lw=0.80, zorder=1)
    for tk, tl, mk, col in d_specs:
        sub = df_d[df_d["target"] == tk]
        ax_d.scatter(sub["original"], sub["scaled"], s=11, marker=mk,
                     facecolor=col, edgecolor="white", linewidth=0.3, alpha=0.75,
                     label=tl, zorder=3)
    n_sign = int(df_d["preference_sign_change"].sum())
    ax_d.text(0.96, 0.06, f"Sign changes: {n_sign}/{len(df_d)}",
              transform=ax_d.transAxes, ha="right", va="bottom", fontsize=6.0,
              fontweight="bold", color=PALETTE["ink"],
              bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["card_bg"],
                        edgecolor=PALETTE["card_edge"], lw=0.55))
    ax_d.set_xlim(-12, 27.5)
    ax_d.set_ylim(-12, 27.5)
    ax_d.set_xticks([-10, 0, 10, 20])
    ax_d.set_yticks([-10, 0, 10, 20])
    ax_d.set_xlabel("Original-PC contrast (pp)")
    ax_d.set_ylabel("Scaled-PC contrast (pp)")
    style_axis(ax_d, zero_h=True, zero_v=True)
    ax_d.legend(loc="upper left", frameon=True, facecolor="white",
                edgecolor=PALETTE["card_edge"], framealpha=0.92, fontsize=5.8, borderpad=0.22)
    panel_title(ax_d, "d", "RBF-kernel context preferences", x_letter=-0.18, y=1.06)

    # --- Panels e & f: RBF training selection heatmaps ---
    def plot_heatmap(ax, pfile, letter, title, base_hex):
        df = load_csv("Supplementary_Figure_7", pfile)
        gammas = [0.1, 1.0, 10.0]
        pens = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0]
        pen_labels = ["1e−6", "1e−5", "1e−4", "1e−3", "1e−2", "0.1", "1"]
        grid = np.zeros((len(gammas), len(pens)), dtype=int)
        for _, row in df.iterrows():
            gi = int(np.argmin(np.abs(np.array(gammas) - row["gamma_factor"])))
            pi = int(np.argmin(np.abs(np.array(pens) - row["normalized_penalty"])))
            grid[gi, pi] = int(row["count"])

        cmap = LinearSegmentedColormap.from_list("custom", ["#F8FAFC", base_hex])
        vmax = max(500, grid.max())
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")

        for x in np.arange(-0.5, len(pens), 1):
            ax.axvline(x, color="white", lw=1.1)
        for y in np.arange(-0.5, len(gammas), 1):
            ax.axhline(y, color="white", lw=1.1)

        for r in range(len(gammas)):
            for c in range(len(pens)):
                val = grid[r, c]
                txt_col = "white" if val > vmax * 0.48 else (
                    PALETTE["ink"] if val > 0 else PALETTE["muted"]
                )
                ax.text(c, r, str(val), ha="center", va="center",
                        fontsize=6.4, fontweight="bold" if val > 20 else "normal",
                        color=txt_col)

        ax.set_xticks(range(len(pens)))
        ax.set_xticklabels(pen_labels, rotation=32, ha="right", fontsize=6.0)
        ax.set_yticks(range(len(gammas)))
        ax.set_yticklabels(["0.1", "1", "10"], fontsize=6.2)
        ax.set_xlabel("Normalized penalty")
        ax.set_ylabel("Kernel gamma")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        panel_title(ax, letter, title, x_letter=-0.18, y=1.08)

    plot_heatmap(fig.add_subplot(gs[2, 0]), "panel_e", "e",
                 "RBF hyperparameter selections (original PCs)", PALETTE["indigo"])
    plot_heatmap(fig.add_subplot(gs[2, 1]), "panel_f", "f",
                 "RBF hyperparameter selections (scaled PCs)", PALETTE["teal"])

    save_figure(fig, "Supplementary_Figure_7")


if __name__ == "__main__":
    draw_supp_1()
    draw_supp_2()
    draw_supp_3()
    draw_supp_4()
    draw_supp_5()
    draw_supp_6()
    draw_supp_7()
    print("All 7 compact supplementary figures generated successfully.")
