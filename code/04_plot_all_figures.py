#!/usr/bin/env python3
"""
04_plot_all_figures.py
======================
Python (matplotlib) mirror of the publication R figure scripts in code/figures/
(fig2_plot.R, fig3_plot.R, fig4_plot.R, fig5_plot.R), plus Supplementary
Figures S1-S3 (both PDF and 300-DPI PNG).

Outputs written to results/figures/:
  - fig2_combined.[pdf|png]
  - fig3_reliability.[pdf|png]
  - fig4_model_comparison.[pdf|png]
  - fig5_behaviour.[pdf|png]
  - Fig_S1_layerwise_ModelB.[pdf|png]
  - Fig_S2_layerwise_ABC.[pdf|png]
  - Fig_S3_layerwise_efficiency.[pdf|png]

Usage (from repository root):
    python code/04_plot_all_figures.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PRED_DIR = Path("results/model_predictions")
SUM_DIR  = Path("results/summaries")
SUPP_DIR = Path("supp_data")
FIG_DIR  = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

NET_COLORS = {"MDN": "#2a78d6", "LN": "#eb6834", "DMN": "#1baf7a"}
NET_LABELS = {
    "MDN": "Multiple-demand network",
    "LN":  "Language network",
    "DMN": "Default mode network",
}
NET_MAP = {"MD_netw": "MDN", "Lang_netw": "LN", "DM_netw": "DMN"}
NETWORKS = ["MDN", "LN", "DMN"]

INK = "#2b2b2a"
INK2 = "#5f5e5a"
MUTED = "#8a8984"
GRID = "#e6e5e0"
BAND = "#e2e1db"
NULLFILL = "#d3d1c7"
SURFACE = "#ffffff"

LLM_FIG24 = [
    "FoxBrain-70B",
    "Llama-3.1-8B",
    "Llama-3.3-70B-Instruct",
    "Qwen2.5-VL-3B-Instruct",
    "Qwen3-32B",
]
LLM_FIG5_SI = [
    "FoxBrain-70B",
    "Llama-3.3-70B-Instruct",
    "Llama-3.1-8B",
    "Qwen2.5-VL-3B-Instruct",
    "Qwen3-32B",
]
LLM_SHAPES = ["o", "^", "s", "D", "v"]

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.7,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, stem: str, dpi: int = 300):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {FIG_DIR / stem}.[pdf|png]")


def ols_with_ci(x, y, n_grid=100):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), n_grid)
    ys = slope * xs + intercept
    resid = y - (slope * x + intercept)
    s_err = np.sqrt(np.sum(resid ** 2) / (n - 2))
    t_crit = stats.t.ppf(0.975, df=n - 2)
    se = s_err * np.sqrt(1.0 / n + (xs - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    return xs, ys, ys - t_crit * se, ys + t_crit * se


def by_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    c_m = np.sum(1.0 / np.arange(1, m + 1))
    order = np.argsort(p)
    ranked = p[order]
    adj = np.minimum.accumulate((ranked * m * c_m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def plot_fig2():
    """Mirrors code/figures/fig2_plot.R -> fig2_combined.[pdf|png]."""
    sumB = pd.read_csv(SUPP_DIR / "Supplementary_Data_1_ModelB_876layers.csv")
    peakB = pd.read_csv(SUM_DIR / "ModelB_peak_layers.csv")
    p_by = by_adjust(sumB["Overall_P"].values)
    thr = float(sumB.loc[p_by < 0.05, "Overall_R"].abs().min())

    peakB["net"] = peakB["Network"].map(NET_MAP)
    partial_r_map = {"MDN": 0.312, "LN": 0.239, "DMN": 0.088}
    refit_p_map = {"MDN": 0.036, "LN": 1.000, "DMN": 1.000}

    fox_preds = {}
    for net in NETWORKS:
        row = peakB[(peakB["Model"] == "FoxBrain-70B") & (peakB["net"] == net)].iloc[0]
        lyr = int(row["Peak_Layer"])
        fox_preds[net] = pd.read_csv(PRED_DIR / "ModelB_peaks" / f"result_FoxBrain-70B_Layer{lyr}_{net}.csv")

    fig = plt.figure(figsize=(10.5, 11.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1.0, 1.15], hspace=0.52, wspace=0.22)

    # ---- Row a: Peak r per LLM ----
    axes_a = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for idx, (ax, net) in enumerate(zip(axes_a, NETWORKS)):
        sub = peakB[peakB["net"] == net].set_index("Model").loc[LLM_FIG24]
        ax.axhline(0, color=GRID, lw=0.6, zorder=1)
        ax.axhline(thr, color=INK2, ls="--", lw=0.8, zorder=2)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for xi, (llm, shp) in enumerate(zip(LLM_FIG24, LLM_SHAPES)):
            r_val = float(sub.loc[llm, "Peak_R"])
            lyr = int(sub.loc[llm, "Peak_Layer"])
            fc = NET_COLORS[net] if r_val >= thr else SURFACE
            ax.scatter(xi, r_val, marker=shp, s=62, facecolor=fc, edgecolor=NET_COLORS[net], lw=1.0, zorder=4)
            below = (r_val < thr) and (r_val > thr - 0.09)
            dy = -0.045 if below else 0.035
            va = "top" if below else "bottom"
            ax.text(xi, r_val + dy, f"{r_val:.3f}\nL{lyr}", ha="center", va=va, fontsize=7.6, color=INK, linespacing=0.95)
        if idx == 2:
            ax.text(4.45, thr + 0.018, f"corrected threshold r = {thr:.3f}", ha="right", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(-0.20, 0.59)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(NET_LABELS[net], fontsize=9.5, fontweight="bold", pad=8)
        ax.plot([0, 1], [1.0, 1.0], transform=ax.transAxes, color=NET_COLORS[net], lw=2.2, clip_on=False)
        if idx > 0:
            ax.set_yticklabels([])
    axes_a[0].set_ylabel("Peak cross-validated r", fontsize=9.5)
    axes_a[0].text(-0.18, 1.18, "a", transform=axes_a[0].transAxes, fontsize=13, fontweight="bold", va="bottom")
    axes_a[0].text(0.0, 1.16, "Peak encoding performance (filled: above corrected threshold)", transform=axes_a[0].transAxes,
                   fontsize=10.5, fontweight="bold", va="bottom")

    handles_a = [
        Line2D([0], [0], marker=shp, color="none", markerfacecolor=INK2, markeredgecolor=INK2, markersize=6, label=llm)
        for llm, shp in zip(LLM_FIG24, LLM_SHAPES)
    ]
    axes_a[1].legend(handles=handles_a, loc="upper center", bbox_to_anchor=(0.5, -0.04),
                     ncol=5, frameon=False, fontsize=8.0, handletextpad=0.3, columnspacing=0.9)

    # ---- Row b: Observed vs predicted (FoxBrain-70B peak layer) ----
    axes_b = [fig.add_subplot(gs[1, i]) for i in range(3)]
    for idx, (ax, net) in enumerate(zip(axes_b, NETWORKS)):
        df = fox_preds[net]
        xs, ys, lo, hi = ols_with_ci(df["y_pred"], df["y_true"])
        ax.fill_between(xs, lo, hi, color=BAND, alpha=0.8, zorder=1)
        ax.plot(xs, ys, color=INK, lw=1.2, zorder=2)
        for cond, fc in [("AWP", NET_COLORS[net]), ("NWP", SURFACE)]:
            s = df[df["Condition"] == cond]
            ax.scatter(s["y_pred"], s["y_true"], s=20, facecolor=fc, edgecolor=NET_COLORS[net], lw=0.75, zorder=3)
        r_pool = stats.pearsonr(df["y_true"], df["y_pred"])[0]
        ax.text(0.04, 0.94, f"r = {r_pool:.3f}\npartial r = {partial_r_map[net]:.3f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.2, color=INK, linespacing=1.05)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(-3.1, 3.6)
        ax.set_title(NET_LABELS[net], fontsize=9.5, fontweight="bold", pad=8)
        ax.plot([0, 1], [1.0, 1.0], transform=ax.transAxes, color=NET_COLORS[net], lw=2.2, clip_on=False)
        if idx > 0:
            ax.set_yticklabels([])
    axes_b[0].set_ylabel("Observed response (z)", fontsize=9.5)
    axes_b[1].set_xlabel("Cross-validated predicted response (FoxBrain-70B, peak layer)", fontsize=9.5)
    axes_b[0].text(-0.18, 1.18, "b", transform=axes_b[0].transAxes, fontsize=13, fontweight="bold", va="bottom")
    axes_b[0].text(0.0, 1.16, "Observed and predicted item responses (filled: AWP, open: NWP)", transform=axes_b[0].transAxes,
                   fontsize=10.5, fontweight="bold", va="bottom")

    # ---- Row c: Predicted AWP vs NWP violin + jitter + boxplot ----
    axes_c = [fig.add_subplot(gs[2, i]) for i in range(3)]
    all_yp = np.concatenate([fox_preds[n]["y_pred"].values for n in NETWORKS])
    ymin_c, ymax_c = float(all_yp.min()), float(all_yp.max())
    span_c = ymax_c - ymin_c
    bracket_y = ymax_c + 0.12 * span_c
    tick_len = 0.04 * span_c
    rng_jit = np.random.default_rng(123)

    for idx, (ax, net) in enumerate(zip(axes_c, NETWORKS)):
        df = fox_preds[net]
        awp = df.loc[df["Condition"] == "AWP", "y_pred"].values
        nwp = df.loc[df["Condition"] == "NWP", "y_pred"].values
        col = NET_COLORS[net]

        vp = ax.violinplot([awp, nwp], positions=[1, 2], widths=0.68, showmeans=False, showmedians=False, showextrema=False)
        for body, alp in zip(vp["bodies"], [0.30, 0.12]):
            body.set_facecolor(col)
            body.set_edgecolor("none")
            body.set_alpha(alp)

        for pos, vals, fc in [(1, awp, col), (2, nwp, SURFACE)]:
            jit = rng_jit.uniform(-0.07, 0.07, size=len(vals))
            ax.scatter(pos + jit, vals, s=14, facecolor=fc, edgecolor=col, lw=0.6, zorder=3)

        bp = ax.boxplot([awp, nwp], positions=[1, 2], widths=0.14, showfliers=False, patch_artist=True,
                        boxprops=dict(color=INK, lw=0.8), whiskerprops=dict(color=INK, lw=0.8),
                        capprops=dict(color=INK, lw=0.8), medianprops=dict(color=INK, lw=1.1))
        for patch, fc in zip(bp["boxes"], [col, SURFACE]):
            patch.set_facecolor(fc)
            patch.set_alpha(0.75)

        delta = float(awp.mean() - nwp.mean())
        p_adj = refit_p_map[net]
        lbl = f"Δ = {delta:.2f}, refit adjusted P = {p_adj:.3f}" if p_adj < 0.05 else f"Δ = {delta:.2f}, n.s."
        ax.plot([1, 1, 2, 2], [bracket_y - tick_len, bracket_y, bracket_y, bracket_y - tick_len], color=INK, lw=0.85)
        ax.text(1.5, bracket_y + 0.03 * span_c, lbl, ha="center", va="bottom", fontsize=8.0, color=INK)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["AWP", "NWP"], fontsize=9)
        ax.set_xlim(0.45, 2.55)
        ax.set_ylim(ymin_c - 0.08 * span_c, bracket_y + 0.22 * span_c)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(NET_LABELS[net], fontsize=9.5, fontweight="bold", pad=8)
        ax.plot([0, 1], [1.0, 1.0], transform=ax.transAxes, color=col, lw=2.2, clip_on=False)
        if idx > 0:
            ax.set_yticklabels([])
    axes_c[0].set_ylabel("Cross-validated predicted response", fontsize=9.5)
    axes_c[1].set_xlabel("Condition", fontsize=9.5)
    axes_c[0].text(-0.18, 1.15, "c", transform=axes_c[0].transAxes, fontsize=13, fontweight="bold", va="bottom")
    axes_c[0].text(0.0, 1.13, "Predicted condition difference", transform=axes_c[0].transAxes,
                   fontsize=10.5, fontweight="bold", va="bottom")

    save_fig(fig, "fig2_combined", dpi=300)


def plot_fig3():
    """Mirrors code/figures/fig3_plot.R -> fig3_reliability.[pdf|png] (4-panel layout)."""
    import re as _re
    rel = pd.read_csv(SUM_DIR / "fig3_reliability.csv")
    if "median_sb_r" not in rel.columns:
        rel["median_sb_r"] = 2.0 * rel["median_raw_r"] / (1.0 + rel["median_raw_r"])

    net_order = ["MDN", "DMN", "LN"]
    net_cols = {"MDN": "#2a78d6", "DMN": "#1baf7a", "LN": "#eb6834"}

    def clean_roi(reg, meas):
        s = str(meas) if pd.isna(reg) or str(reg) == "" else str(reg)
        s = _re.sub(r"\.nii$", "", s)
        s = _re.sub(r"_-?\d+_-?\d+_-?\d+$", "", s)
        s = _re.sub(r"^(MD|DM|Lang)_", "", s)
        return s

    roi_counts = rel[rel["level"] == "ROI"].groupby("network").size().to_dict()
    net_df = rel[rel["level"] == "Network"].set_index("network").loc[net_order].reset_index()
    roi_df = rel[rel["level"] == "ROI"].copy()
    roi_df["roi_label"] = [clean_roi(r, m) for r, m in zip(roi_df["region"], roi_df["measure"])]

    fig = plt.figure(figsize=(13.2, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.95, 1.55], hspace=0.44, wspace=0.36)

    # --- Panel a: Whole-network BOLD composite reliability ---
    ax_a = fig.add_subplot(gs[0, :])
    y_idxs = [3.0, 2.0, 1.0]
    y_labs = [f"{n}\n({roi_counts[n]} ROIs)" for n in net_order]

    for y_sep in [1.5, 2.5]:
        ax_a.axhline(y_sep, color="#eeeeee", lw=0.9, zorder=1)
    ax_a.axvline(0.0, color="#a6a6a6", ls="--", lw=0.9, zorder=1)

    for yi, (_, row) in zip(y_idxs, net_df.iterrows()):
        net = row["network"]
        col = net_cols[net]
        y_raw = yi + 0.14
        y_sb = yi - 0.14
        ax_a.plot([row["raw_low"], row["raw_high"]], [y_raw, y_raw], color=col, lw=1.7, zorder=2)
        ax_a.scatter(row["median_raw_r"], y_raw, marker="D", s=64, facecolor=col, edgecolor=col, lw=1.1, zorder=4)
        ax_a.text(max(row["raw_high"], row["median_raw_r"]) + 0.012, y_raw,
                  f"raw r = {row['median_raw_r']:.3f}", va="center", ha="left",
                  fontsize=9.2, fontweight="bold", color=col)
        ax_a.scatter(row["median_sb_r"], y_sb, marker="D", s=64, facecolor=SURFACE, edgecolor=col, lw=1.2, zorder=4)
        ax_a.text(row["median_sb_r"] + 0.014, y_sb,
                  f"SB = {row['median_sb_r']:.3f}", va="center", ha="left",
                  fontsize=8.8, color=INK2)

    ax_a.set_yticks(y_idxs)
    ax_a.set_yticklabels(y_labs, fontsize=10.0, color="#222222")
    ax_a.set_ylim(0.52, 3.48)
    ax_a.set_xlim(-0.12, 0.43)
    ax_a.set_xticks(np.arange(-0.1, 0.41, 0.1))
    ax_a.set_xlabel("Centered split-half reliability (voxel-averaged whole-network BOLD signal)",
                    fontsize=10.0, color="#222222", labelpad=5)
    ax_a.set_title("Whole-network BOLD composite reliability", loc="left",
                   fontsize=11.5, fontweight="bold", color="#222222", pad=24)
    ax_a.text(-0.055, 1.15, "a", transform=ax_a.transAxes, fontsize=14.5, fontweight="bold", color="#222222")
    leg_a = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor=INK2, markeredgecolor=INK2,
               markersize=6.8, label="Raw split-half r (95% interval)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=SURFACE, markeredgecolor=INK2,
               markeredgewidth=1.2, markersize=6.8, label="Spearman\u2013Brown corrected ceiling"),
    ]
    ax_a.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.0, 1.00),
                ncol=2, frameon=False, fontsize=9.5, handletextpad=0.4, columnspacing=1.5)
    ax_a.tick_params(colors="#222222")
    ax_a.spines["bottom"].set_color("#222222")
    ax_a.spines["left"].set_color("#222222")

    # --- Panels b, c, d: Constituent ROIs ---
    for ci, (net, tag) in enumerate(zip(net_order, ["b", "c", "d"])):
        ax = fig.add_subplot(gs[1, ci])
        col = net_cols[net]
        net_r = float(net_df.loc[net_df["network"] == net, "median_raw_r"].iloc[0])
        sub = roi_df[roi_df["network"] == net].sort_values("median_raw_r", ascending=True).reset_index(drop=True)
        n_r = len(sub)
        ys = np.arange(1, n_r + 1)

        ax.axvline(0.0, color="#a6a6a6", ls="--", lw=0.9, zorder=1)
        ax.axvline(net_r, color=col, ls="-.", lw=1.25, zorder=2)
        ax.text(net_r + 0.015, n_r + 0.72, f"Composite r = {net_r:.3f}",
                ha="left", va="center", fontsize=8.8, fontweight="bold", color=col)

        for y_pos, (_, row) in zip(ys, sub.iterrows()):
            ax.plot([row["raw_low"], row["raw_high"]], [y_pos, y_pos], color=col, lw=1.4, zorder=2)
            ax.scatter(row["median_raw_r"], y_pos, marker="o", s=34, facecolor=col, edgecolor=col, lw=0.7, zorder=3)
            ax.text(row["raw_high"] + 0.018, y_pos, f"{row['median_raw_r']:.3f}",
                    ha="left", va="center", fontsize=8.4, color=INK2)

        ax.set_yticks(ys)
        ax.set_yticklabels(sub["roi_label"].tolist(), fontsize=9.2, color="#222222")
        ax.set_ylim(0.45, n_r + 1.15)
        ax.set_xlim(-0.26, 0.76)
        ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
        ax.set_xlabel("ROI split-half reliability (raw r)", fontsize=9.8, color="#222222", labelpad=4)
        ax.set_title(f"{net} constituent ROIs", loc="left", fontsize=11.0, fontweight="bold", color=col, pad=6)
        ax.text(-0.22, 1.04, tag, transform=ax.transAxes, fontsize=14.5, fontweight="bold", color=col)
        ax.tick_params(colors="#222222")
        ax.spines["bottom"].set_color("#222222")
        ax.spines["left"].set_color("#222222")

    save_fig(fig, "fig3_reliability", dpi=300)


def plot_fig4():
    """Mirrors code/figures/fig4_plot.R -> fig4_model_comparison.[pdf|png]."""
    peak = pd.read_csv(SUM_DIR / "ABC_peak_r.csv")
    peak["net"] = peak["Network"].map(NET_MAP)

    fig, axes = plt.subplots(1, 3, figsize=(9.5, 6.2), sharey=True)
    x = np.arange(len(LLM_FIG24))

    for ax, net in zip(axes, NETWORKS):
        col = NET_COLORS[net]
        sub = peak[peak["net"] == net].set_index("Model").loc[LLM_FIG24]
        rA = float(sub["r_A"].iloc[0])

        ax.axhline(rA, color=MUTED, ls="--", lw=1.1, zorder=1)
        ax.axhline(0.0, color="#999999", ls=":", lw=0.85, zorder=1)
        ax.scatter(x - 0.14, sub["r_B"], marker="o", s=58, facecolor=col, edgecolor=col, lw=0.9, zorder=4)
        ax.scatter(x + 0.14, sub["r_C"], marker="^", s=58, facecolor=INK2, edgecolor=col, lw=0.9, zorder=4)
        for xi, (_, row) in zip(x, sub.iterrows()):
            ax.text(xi - 0.14, row["r_B"] + 0.022, f"L{int(row['Peak_Layer_B'])}", ha="center", va="bottom", fontsize=8.5, color=INK2)
            ax.text(xi + 0.14, row["r_C"] + 0.022, f"L{int(row['Peak_Layer_C'])}", ha="center", va="bottom", fontsize=8.5, color=INK2)

        ax.set_xticks(x)
        ax.set_xticklabels(LLM_FIG24, rotation=45, ha="right", fontsize=9.5, color="black")
        ax.set_ylim(-0.22, 0.54)
        ax.set_title(net, fontsize=11, fontweight="bold", pad=6,
                     bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="black", lw=0.8))
        ax.tick_params(colors="black")

    axes[0].set_ylabel("Cross-validated Pearson r", fontsize=11.5, color="black")
    leg_handles = [
        Line2D([0], [0], color=MUTED, ls="--", lw=1.2, label="A: Sentence Feature"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#c9c8c2", markeredgecolor=INK2, markersize=6.5, label="B: LLM embeddings"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=INK2, markeredgecolor=INK2, markersize=6.5, label="C: Sentence Feature + LLM embeddings"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=3, frameon=False, fontsize=9.5, handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig4_model_comparison", dpi=300)


def plot_fig5():
    """Mirrors code/figures/fig5_plot.R -> fig5_behaviour.[pdf|png]."""
    f5a = pd.read_csv(SUM_DIR / "fig5a_observed_brain_behavior.csv")
    pk = pd.read_csv(SUM_DIR / "Efficiency_peak_layers.csv").set_index("Model").loc[LLM_FIG5_SI]
    null_df = pd.read_csv(PRED_DIR / "refit_null_MDN_FoxBrain_L25.csv", keep_default_na=False)
    obs = float(null_df.loc[null_df["type"] == "observed", "partial_r"].iloc[0])
    nul = null_df.loc[null_df["type"] != "observed", "partial_r"].astype(float).values

    obs_bb = pd.DataFrame({
        "network": NETWORKS,
        "partial_r": [-0.262, 0.171, 0.107],
        "boot_lo": [-0.429, 0.021, -0.073],
        "boot_hi": [-0.060, 0.294, 0.321],
        "p_adj": [0.017, 0.152, 0.427],
    })
    ceil = float(pk["noise_ceiling_SB"].iloc[0])
    thr_e = float(pk["r_threshold_BY"].iloc[0])

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6))
    plt.subplots_adjust(hspace=0.42, wspace=0.26)

    # Panel a: MDN response and efficiency
    ax = axes[0, 0]
    xs, ys, lo, hi = ols_with_ci(f5a["MD_netw_resid"], f5a["efficiency_resid"])
    ax.fill_between(xs, lo, hi, color=GRID, alpha=0.85, zorder=1)
    ax.plot(xs, ys, color=INK, lw=1.3, zorder=2)
    for cond, fc in [("AWP", NET_COLORS["MDN"]), ("NWP", SURFACE)]:
        s = f5a[f5a["Condition"] == cond]
        ax.scatter(s["MD_netw_resid"], s["efficiency_resid"], s=32, facecolor=fc, edgecolor=NET_COLORS["MDN"], lw=0.9, zorder=3)
    ax.text(0.03, 0.04, "partial r = -0.262 [-0.43, -0.06]\nadjusted p = 0.017",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=9.2, color=INK,
            bbox=dict(facecolor=SURFACE, alpha=0.85, edgecolor="none", pad=3))
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("MDN response (residual)", fontsize=10.5)
    ax.set_ylabel("Efficiency (residual)", fontsize=10.5)
    ax.set_title("MDN response and efficiency", loc="left", fontsize=11.5, fontweight="bold", pad=22)
    ax.text(0.0, 1.02, "residuals after condition and stimulus set\nfilled: AWP, open: NWP",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, color=INK2, linespacing=1.05)
    ax.text(-0.14, 1.14, "a", transform=ax.transAxes, fontsize=14, fontweight="bold")

    # Panel b: Network specificity
    ax = axes[0, 1]
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for xi, row in obs_bb.iterrows():
        col = NET_COLORS[row["network"]]
        ax.plot([xi, xi], [row["boot_lo"], row["boot_hi"]], color=col, lw=1.8, zorder=2)
        ax.scatter(xi, row["partial_r"], s=65, color=col, zorder=3)
        ax.text(xi, row["boot_hi"] + 0.025, f"adj. p = {row['p_adj']:.3f}", ha="center", va="bottom", fontsize=9.0, color=INK2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(NETWORKS, fontsize=10.5)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.48, 0.45)
    ax.set_ylabel("Partial r with efficiency (95% CI)", fontsize=10.5)
    ax.set_title("Network specificity", loc="left", fontsize=11.5, fontweight="bold", pad=22)
    ax.text(0.0, 1.02, "MDN - LN: -0.43, adj. p = 0.003\nMDN - DMN: -0.37, adj. p = 0.002",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, color=INK2, linespacing=1.05)
    ax.text(-0.14, 1.14, "b", transform=ax.transAxes, fontsize=14, fontweight="bold")

    # Panel c: Efficiency score prediction performance
    ax = axes[1, 0]
    ax.axhline(ceil, color=NULLFILL, lw=3.0, zorder=1)
    ax.text(-0.35, ceil + 0.022, f"noise ceiling {ceil:.3f}", ha="left", va="bottom", fontsize=8.8, color=INK2)
    ax.axhline(thr_e, color=INK2, ls="--", lw=0.9, zorder=1)
    ax.text(-0.35, thr_e + 0.022, f"corrected threshold r = {thr_e:.3f}", ha="left", va="bottom", fontsize=8.8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    xs_c = np.arange(len(LLM_FIG5_SI))
    for xi, (llm, row) in zip(xs_c, pk.iterrows()):
        r_v = float(row["Overall_R"])
        lyr = int(row["Layer"])
        ax.scatter(xi, r_v, s=62, color=INK, zorder=4)
        ax.text(xi, r_v + 0.035, f"{r_v:.3f}\nL{lyr}", ha="center", va="bottom", fontsize=9.0, color=INK, linespacing=0.95)
    ax.set_xticks(xs_c)
    ax.set_xticklabels(LLM_FIG5_SI, rotation=32, ha="right", fontsize=9.2)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Peak cross-validated r", fontsize=10.5)
    ax.set_title("Efficiency score prediction performance", loc="left", fontsize=11.5, fontweight="bold", pad=12)
    ax.text(-0.14, 1.07, "c", transform=ax.transAxes, fontsize=14, fontweight="bold")

    # Panel d: Predicted MDN vs refit null
    ax = axes[1, 1]
    ax.hist(nul, bins=40, color=NULLFILL, edgecolor=SURFACE, lw=0.5, zorder=2)
    ax.axvline(obs, color=NET_COLORS["MDN"], lw=1.9, zorder=3)
    ymax_d = ax.get_ylim()[1]
    ax.set_ylim(0, ymax_d * 1.32)
    ax.text(obs + 0.02, ax.get_ylim()[1] * 0.93, f"partial r = {obs:.3f}\nadjusted p = 0.163",
            ha="left", va="top", fontsize=9.2, color=INK, linespacing=1.1)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Partial r, predicted MDN x efficiency", fontsize=10.5)
    ax.set_ylabel("Shuffles", fontsize=10.5)
    ax.set_title("Predicted MDN vs refit null", loc="left", fontsize=11.5, fontweight="bold", pad=22)
    ax.text(0.0, 1.02, "MDN encoding refitted to responses shuffled\nwithin condition x set",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, color=INK2, linespacing=1.05)
    ax.text(-0.14, 1.14, "d", transform=ax.transAxes, fontsize=14, fontweight="bold")

    save_fig(fig, "fig5_behaviour", dpi=300)


def plot_supp_figs():
    """Supplementary Figures S1, S2, S3 (layer-wise profiles across all 292 layers)."""
    sd1 = pd.read_csv(SUPP_DIR / "Supplementary_Data_1_ModelB_876layers.csv")
    sd2 = pd.read_csv(SUPP_DIR / "Supplementary_Data_2_ModelC_876layers.csv")
    sd3 = pd.read_csv(SUPP_DIR / "Supplementary_Data_3_Efficiency_292layers.csv")
    ma = pd.read_csv(SUM_DIR / "ModelA_summary.csv").set_index("Network_Display")["Overall_R"].to_dict()

    # Fig S1
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6), sharey=True)
    for ax, m in zip(axes, LLM_FIG5_SI):
        for net in NETWORKS:
            sub = sd1[(sd1["Model"] == m) & (sd1["Network_Display"] == net)].sort_values("Layer")
            ax.plot(sub["Layer"], sub["Overall_R"], color=NET_COLORS[net], lw=1.6, label=net)
            pidx = sub["Overall_R"].idxmax()
            ax.scatter(sub.loc[pidx, "Layer"], sub.loc[pidx, "Overall_R"], color=NET_COLORS[net], s=36, zorder=4)
        ax.axhline(0.283312, color="#555555", ls="--", lw=0.9)
        ax.axhline(0.0, color="#dddddd", lw=0.8)
        ax.set_title(m, fontweight="bold", fontsize=9.5)
        ax.set_xlabel("Layer")
        ax.set_ylim(-0.68, 0.52)
    axes[0].set_ylabel("Cross-validated r (Model B)")
    axes[-1].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Supplementary Fig. 1 | Layer-wise neural encoding profiles (BY threshold r = 0.283)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "Fig_S1_layerwise_ModelB")

    # Fig S2
    fig, axes = plt.subplots(3, 5, figsize=(16.5, 8.2), sharey=True)
    for ri, net in enumerate(NETWORKS):
        for ci, m in enumerate(LLM_FIG5_SI):
            ax = axes[ri, ci]
            sb = sd1[(sd1["Model"] == m) & (sd1["Network_Display"] == net)].sort_values("Layer")
            sc = sd2[(sd2["Model"] == m) & (sd2["Network_Display"] == net)].sort_values("Layer")
            ax.axhline(ma[net], color="#888888", ls=":", lw=1.1, label="Model A (Surface)")
            ax.plot(sb["Layer"], sb["Overall_R"], color=NET_COLORS[net], lw=1.5, label="Model B (LLM)")
            ax.plot(sc["Layer"], sc["Overall_R"], color="#111111", ls="--", lw=1.1, label="Model C (Combined)")
            ax.axhline(0.0, color="#e0e0e0", lw=0.7)
            if ri == 0:
                ax.set_title(m, fontweight="bold", fontsize=9.5)
            if ci == 0:
                ax.set_ylabel(f"{net}\nCross-validated r")
            if ri == 2:
                ax.set_xlabel("Layer")
            ax.set_ylim(-0.68, 0.52)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Supplementary Fig. 2 | Layer-wise comparison of Models A, B, and C across networks and LLMs", fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "Fig_S2_layerwise_ABC")

    # Fig S3
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6), sharey=True)
    for ax, m in zip(axes, LLM_FIG5_SI):
        sub = sd3[sd3["Model"] == m].sort_values("Layer")
        ax.plot(sub["Layer"], sub["Overall_R"], color="#222222", lw=1.6)
        pidx = sub["Overall_R"].idxmax()
        pl, pr = int(sub.loc[pidx, "Layer"]), float(sub.loc[pidx, "Overall_R"])
        ax.scatter(pl, pr, color="#cc2929", s=42, zorder=4)
        ax.text(pl, pr + 0.05, f"L{pl}\n{pr:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.axhline(0.870624, color="#aba79d", lw=2.2, label="Ceiling (0.871)")
        ax.axhline(0.255698, color="#555555", ls="--", lw=0.9, label="BY thr (0.256)")
        ax.axhline(0.0, color="#dddddd", lw=0.8)
        ax.set_title(m, fontweight="bold", fontsize=9.5)
        ax.set_xlabel("Layer")
        ax.set_ylim(-0.20, 1.00)
    axes[0].set_ylabel("Cross-validated r (Efficiency)")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Supplementary Fig. 3 | Layer-wise behavioral efficiency prediction across 5 LLMs", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "Fig_S3_layerwise_efficiency")


def main():
    print("Generating Main Figures 2-5 (mirroring code/figures/*.R) and Supplementary Figures S1-S3...")
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_supp_figs()
    print("All figures successfully generated in results/figures/.")


if __name__ == "__main__":
    main()
