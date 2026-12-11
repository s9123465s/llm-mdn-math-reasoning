#!/usr/bin/env python3
"""
03_reproduce_all_results.py
===========================
Fast-mode (CPU only, ~15 s) end-to-end reproduction and verification of all
Main Results (R1-R6) and Supplementary Tables (S1, S4-S13b) directly from:
  - data/fmri_trial_level_deidentified.csv
  - data/behavior_outscan_deidentified.csv
  - data/stimuli_metadata_128items.csv
  - data/roi_definitions_neurosynth.csv
  - results/model_predictions/
  - supp_data/Supplementary_Data_1..3*.csv

Every reproduced statistic is cross-checked against the reference CSVs in
supp_data/tables/, and a verification summary is written to
results/summaries/reproduction_report.md.

Usage (from repository root):
    python code/03_reproduce_all_results.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path("data")
PRED_DIR = Path("results/model_predictions")
SUM_DIR = Path("results/summaries")
SUPP_DIR = Path("supp_data")
TBL_DIR = SUPP_DIR / "tables"

MODELS = [
    "FoxBrain-70B",
    "Llama-3.3-70B-Instruct",
    "Llama-3.1-8B",
    "Qwen2.5-VL-3B-Instruct",
    "Qwen3-32B",
]
NETWORKS = ["MDN", "LN", "DMN"]
NET_TO_COL = {"MDN": "MD_netw", "LN": "Lang_netw", "DMN": "DM_netw"}


def by_adjust(pvals):
    """Benjamini-Yekutieli (2001) FDR adjustment under arbitrary dependence."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    c_m = np.sum(1.0 / np.arange(1, m + 1))
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * m * c_m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out


def residualize(y, X):
    X_mat = np.column_stack([np.ones(len(y)), X])
    beta, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
    return y - X_mat @ beta


def partial_corr(x, y, covs):
    rx = residualize(np.asarray(x, dtype=float), np.asarray(covs, dtype=float))
    ry = residualize(np.asarray(y, dtype=float), np.asarray(covs, dtype=float))
    r = float(stats.pearsonr(rx, ry)[0])
    df = len(x) - np.asarray(covs).shape[1] - 2
    t_val = r * np.sqrt(df / max(1e-15, 1.0 - r ** 2))
    p = float(2.0 * stats.t.sf(abs(t_val), df))
    return r, p, df


def split_half_fmri(df_fmri, value_cols, n_splits=1000, seed=42, scopes=("Overall", "AWP", "NWP", "Centered")):
    """Stratified split-half reliability preserving exact participant order."""
    subj_A = df_fmri.loc[df_fmri["stimulus_set"] == "A", "participant_id"].unique()
    subj_B = df_fmri.loc[df_fmri["stimulus_set"] == "B", "participant_id"].unique()
    item_meta = (
        df_fmri[["item_id", "stimulus_set", "condition"]]
        .drop_duplicates()
        .set_index("item_id")
    )
    rows = []
    for col in value_cols:
        rng = np.random.default_rng(seed)
        mat = df_fmri.pivot(index="participant_id", columns="item_id", values=col)
        meta = item_meta.loc[mat.columns]
        awp_idx = (meta["condition"] == "AWP").values
        nwp_idx = (meta["condition"] == "NWP").values
        cell_keys = (meta["stimulus_set"] + "_" + meta["condition"]).values
        cell_masks = [cell_keys == k for k in np.unique(cell_keys)]

        res = {s: np.empty(n_splits) for s in scopes}
        for i in range(n_splits):
            pA = rng.permutation(subj_A)
            pB = rng.permutation(subj_B)
            h1_s = np.concatenate([pA[: len(pA) // 2], pB[: len(pB) // 2]])
            h2_s = np.concatenate([pA[len(pA) // 2 :], pB[len(pB) // 2 :]])
            h1 = mat.loc[h1_s].mean(axis=0).values
            h2 = mat.loc[h2_s].mean(axis=0).values

            if "Overall" in scopes:
                res["Overall"][i] = np.corrcoef(h1, h2)[0, 1]
            if "AWP" in scopes:
                res["AWP"][i] = np.corrcoef(h1[awp_idx], h2[awp_idx])[0, 1]
            if "NWP" in scopes:
                res["NWP"][i] = np.corrcoef(h1[nwp_idx], h2[nwp_idx])[0, 1]
            if "Centered" in scopes:
                h1c, h2c = h1.copy(), h2.copy()
                for m in cell_masks:
                    h1c[m] -= h1c[m].mean()
                    h2c[m] -= h2c[m].mean()
                res["Centered"][i] = np.corrcoef(h1c, h2c)[0, 1]

        for s in scopes:
            r = res[s]
            sb = 2.0 * r / (1.0 + r)
            rows.append({
                "Region": col,
                "Scope": s,
                "Median_r": float(np.median(r)),
                "r_p2.5": float(np.percentile(r, 2.5)),
                "r_p97.5": float(np.percentile(r, 97.5)),
                "Median_SB": float(np.median(sb)),
                "SB_p2.5": float(np.percentile(sb, 2.5)),
                "SB_p97.5": float(np.percentile(sb, 97.5)),
                "Pct_Positive": float(np.mean(r > 0) * 100.0),
            })
    return pd.DataFrame(rows)


def main():
    print("=" * 72)
    print("End-to-End Reproduction & Verification Report")
    print("=" * 72)

    df_fmri = pd.read_csv(DATA_DIR / "fmri_trial_level_deidentified.csv")
    df_beh = pd.read_csv(DATA_DIR / "behavior_outscan_deidentified.csv")
    df_stim = pd.read_csv(DATA_DIR / "stimuli_metadata_128items.csv").sort_values("item_id").reset_index(drop=True)
    df_rois = pd.read_csv(DATA_DIR / "roi_definitions_neurosynth.csv")

    sd1 = pd.read_csv(SUPP_DIR / "Supplementary_Data_1_ModelB_876layers.csv")
    sd2 = pd.read_csv(SUPP_DIR / "Supplementary_Data_2_ModelC_876layers.csv")
    sd3 = pd.read_csv(SUPP_DIR / "Supplementary_Data_3_Efficiency_292layers.csv")

    checks = []
    report_lines = ["# Automated Reproduction & Verification Report\n"]

    # 0. Descriptives
    out_subj = df_beh.groupby(["participant_id", "condition"]).agg(
        acc=("acc", "mean"), rt_s=("rt_ms", lambda x: x.mean() / 1000.0)
    ).reset_index()
    print("\n[Descriptives] Out-of-scanner participant-level means:")
    report_lines.append("## 0. Behavioral Descriptives\n")
    for cond in ["AWP", "NWP"]:
        sub = out_subj[out_subj["condition"] == cond]
        line = f"  Out-of-scanner {cond}: ACC = {sub['acc'].mean()*100:.1f}% (SD = {sub['acc'].std(ddof=1)*100:.1f}%), RT = {sub['rt_s'].mean():.2f} s (SD = {sub['rt_s'].std(ddof=1):.2f} s)"
        print(line)
        report_lines.append(f"- {line.strip()}")

    # 1. Table S1
    ref_s1 = pd.read_csv(TBL_DIR / "Table_S1_stimulus_matching.csv")
    t1_check = []
    for col, feat in [
        ("sentence_length_chars", "Sentence length (total characters)"),
        ("segmented_word_count", "Segmented word count"),
        ("mean_word_frequency_NAER2019", "Mean word frequency (NAER 2019)"),
        ("mean_stroke_count", "Mean stroke count per character"),
        ("chinese_char_count", "Chinese character count (excl. digits/punct.)"),
        ("total_stroke_count", "Total stroke count"),
    ]:
        a = df_stim.loc[df_stim["condition"] == "AWP", col]
        b = df_stim.loc[df_stim["condition"] == "NWP", col]
        t_val, _ = stats.ttest_ind(a, b, equal_var=True)
        ref_row = ref_s1[ref_s1["Feature"] == feat].iloc[0]
        t1_check.append(abs(t_val - ref_row["t_126"]))
    checks.append(("Table S1 (Stimulus matching, 6 features)", max(t1_check) < 1e-6, f"max |dt| = {max(t1_check):.2e}"))

    # 2. Main R1 & Table S4
    p_by_B = by_adjust(sd1["Overall_P"].values)
    sig_B = p_by_B < 0.05
    n_sig_pos = int(np.sum(sig_B & (sd1["Overall_R"] > 0)))
    n_sig_neg = int(np.sum(sig_B & (sd1["Overall_R"] < 0)))
    by_thr_B = float(sd1.loc[sig_B & (sd1["Overall_R"] > 0), "Overall_R"].min())
    ref_s4 = pd.read_csv(TBL_DIR / "Table_S4_peak_encoding_ModelB.csv")
    max_s4_diff = 0.0
    for _, rrow in ref_s4.iterrows():
        sub = sd1[(sd1["Model"] == rrow["Model"]) & (sd1["Network_Display"] == rrow["Network"])]
        peak_idx = sub["Overall_R"].idxmax()
        max_s4_diff = max(max_s4_diff, abs(sd1.loc[peak_idx, "Overall_R"] - rrow["Peak_r"]),
                          abs(p_by_B[peak_idx] - rrow["BY_Adj_P_876"]))
    checks.append(("Main R1 & Table S4 (Model B 876-layer BY & peaks)",
                   max_s4_diff < 1e-6 and n_sig_pos == 114 and n_sig_neg == 48,
                   f"sig={n_sig_pos}+/{n_sig_neg}-, thr={by_thr_B:.3f}, max_err={max_s4_diff:.2e}"))

    # 3. Main R2/R3 & Table S5
    ref_s5 = pd.read_csv(TBL_DIR / "Table_S5_condition_and_graded_encoding.csv")
    s5_errs = []
    cond_bin = (df_stim["condition"] == "AWP").astype(float).values
    set_bin = (df_stim["stimulus_set"] == "A").astype(float).values
    eff_vec = df_stim["efficiency"].values
    rt_corr_vec = df_stim["outscan_rt_correct_ms"].values
    for _, rrow in ref_s5.iterrows():
        m, net, L = rrow["Model"], rrow["Network"], int(rrow["Peak_Layer"])
        pred_df = pd.read_csv(PRED_DIR / "ModelB_peaks" / f"result_{m}_Layer{L}_{net}.csv")
        pred_df = df_stim[["item_id", "condition", "stimulus_set", "efficiency", "outscan_rt_correct_ms"]].merge(
            pred_df[["item_id", "y_true", "y_pred"]], on="item_id"
        )
        t_val, _ = stats.ttest_ind(
            pred_df.loc[pred_df["condition"] == "AWP", "y_pred"],
            pred_df.loc[pred_df["condition"] == "NWP", "y_pred"],
            equal_var=True,
        )
        pr_cs, _, _ = partial_corr(pred_df["y_true"], pred_df["y_pred"], np.column_stack([cond_bin, set_bin]))
        pr_eff, _, _ = partial_corr(pred_df["y_true"], pred_df["y_pred"], np.column_stack([cond_bin, set_bin, eff_vec]))
        pr_rt, _, _ = partial_corr(pred_df["y_true"], pred_df["y_pred"], np.column_stack([cond_bin, set_bin, rt_corr_vec]))
        s5_errs.append(max(
            abs(t_val - rrow["Pred_t_126"]),
            abs(pr_cs - rrow["Partial_r_CondSet"]),
            abs(pr_eff - rrow["Partial_r_ctrl_Eff"]),
            abs(pr_rt - rrow["Partial_r_ctrl_CorrRT"]),
        ))
    checks.append(("Main R2/R3 & Table S5 (Condition, graded, Time-on-Task)",
                   max(s5_errs) < 1e-6, f"max_err={max(s5_errs):.2e}"))

    # 4. Main R4, Table S6 & Table S7
    sh_net = split_half_fmri(df_fmri, ["MD_netw", "Lang_netw", "DM_netw"], n_splits=1000, seed=42)
    sh_net["Region"] = sh_net["Region"].map({"MD_netw": "MDN", "Lang_netw": "LN", "DM_netw": "DMN"})
    ref_s6 = pd.read_csv(TBL_DIR / "Table_S6_network_reliability.csv")
    m6 = sh_net.merge(ref_s6, on=["Region", "Scope"], suffixes=("_live", "_ref"))
    err_s6 = float(np.max(np.abs(m6["Median_r_live"] - m6["Median_r_ref"])))
    checks.append(("Main R4 & Table S6 (Network split-half reliability)", err_s6 < 1e-6, f"max_err={err_s6:.2e}"))

    roi_cols = df_rois["ROI_Column"].tolist()
    sh_roi = split_half_fmri(df_fmri, roi_cols, n_splits=1000, seed=42, scopes=("Overall", "Centered"))
    ref_s7 = pd.read_csv(TBL_DIR / "Table_S7_ROI_reliability.csv")
    m7 = sh_roi.merge(ref_s7, on=["Region", "Scope"], suffixes=("_live", "_ref"))
    err_s7 = float(np.max(np.abs(m7["Median_r_live"] - m7["Median_r_ref"])))
    checks.append(("Table S7 (26-ROI split-half reliability)", err_s7 < 1e-6, f"max_err={err_s7:.2e}"))
    fig3_csv = pd.read_csv(SUM_DIR / "fig3_reliability.csv")
    assert len(fig3_csv) == 29 and (fig3_csv["level"] == "Network").sum() == 3 and (fig3_csv["level"] == "ROI").sum() == 26

    # 5. Table S8
    ref_s8 = pd.read_csv(TBL_DIR / "Table_S8_item_variance.csv")
    s8_errs, bf_ps = [], []
    for net in NETWORKS:
        col = NET_TO_COL[net] + "_mean"
        a = df_stim.loc[df_stim["condition"] == "AWP", col].values
        b = df_stim.loc[df_stim["condition"] == "NWP", col].values
        F_val, p_val = stats.levene(a, b, center="median")
        bf_ps.append(p_val)
        lvr = float(np.log(np.var(a, ddof=1) / np.var(b, ddof=1)))
        rrow = ref_s8[ref_s8["Network"] == net].iloc[0]
        s8_errs.append(max(abs(lvr - rrow["Log_Var_Ratio"]), abs(F_val - rrow["BF_F_1_126"])))
    bf_by = by_adjust(bf_ps)
    err_s8_by = float(np.max(np.abs(bf_by - ref_s8["BY_Adj_P"].values)))
    checks.append(("Table S8 (Item-level variance & Brown-Forsythe)",
                   max(s8_errs) < 1e-6 and err_s8_by < 1e-6, f"max_err={max(max(s8_errs), err_s8_by):.2e}"))

    # 6. Main R5 & Table S9
    p_by_C = by_adjust(sd2["Overall_P"].values)
    by_thr_C = float(sd2.loc[(p_by_C < 0.05) & (sd2["Overall_R"] > 0), "Overall_R"].min())
    ref_s9 = pd.read_csv(TBL_DIR / "Table_S9_Model_ABC_paired_bootstrap.csv")
    s9_delta_err = 0.0
    for net in NETWORKS:
        dfA = df_stim[["item_id"]].merge(
            pd.read_csv(PRED_DIR / "ModelA" / f"result_ModelA_{net}.csv")[["item_id", "y_true", "y_pred"]],
            on="item_id",
        )
        for m in MODELS:
            sub = ref_s9[(ref_s9["Network"] == net) & (ref_s9["Model"] == m)]
            lb, lc = int(sub["Peak_Layer_B"].iloc[0]), int(sub["Peak_Layer_C"].iloc[0])
            dfB = df_stim[["item_id"]].merge(
                pd.read_csv(PRED_DIR / "ModelB_peaks" / f"result_{m}_Layer{lb}_{net}.csv")[["item_id", "y_pred"]],
                on="item_id",
            )
            dfC = df_stim[["item_id"]].merge(
                pd.read_csv(PRED_DIR / "ModelC_peaks" / f"result_{m}_Layer{lc}_{net}.csv")[["item_id", "y_pred"]],
                on="item_id",
            )
            rA = stats.pearsonr(dfA["y_true"], dfA["y_pred"])[0]
            rB = stats.pearsonr(dfA["y_true"], dfB["y_pred"])[0]
            rC = stats.pearsonr(dfA["y_true"], dfC["y_pred"])[0]
            for comp, val in [("B - A", rB - rA), ("C - A", rC - rA), ("C - B", rC - rB)]:
                s9_delta_err = max(s9_delta_err, abs(val - sub.loc[sub["Comparison"] == comp, "Delta_r"].iloc[0]))
    checks.append(("Main R5 & Table S9 (Model A/B/C peaks & 45 deltas)",
                   s9_delta_err < 1e-6 and abs(by_thr_C - 0.2929) < 0.001,
                   f"ModelC BY thr={by_thr_C:.3f}, max_delta_err={s9_delta_err:.2e}"))

    # 7a. Main R6a: Behavioral efficiency split-half & AWP vs NWP
    b_subj_A = df_beh.loc[df_beh["stimulus_set"] == "A", "participant_id"].unique()
    b_subj_B = df_beh.loc[df_beh["stimulus_set"] == "B", "participant_id"].unique()
    acc_mat = df_beh.pivot(index="participant_id", columns="item_id", values="acc")
    rt_mat = df_beh.pivot(index="participant_id", columns="item_id", values="rt_ms")
    b_meta = df_stim.set_index("item_id").loc[acc_mat.columns]
    rng_b = np.random.default_rng(42)
    b_rs = np.empty(1000)
    for i in range(1000):
        pA, pB = rng_b.permutation(b_subj_A), rng_b.permutation(b_subj_B)
        h1_s = np.concatenate([pA[: len(pA) // 2], pB[: len(pB) // 2]])
        h2_s = np.concatenate([pA[len(pA) // 2 :], pB[len(pB) // 2 :]])
        a1, r1 = acc_mat.loc[h1_s].mean(axis=0), rt_mat.loc[h1_s].mean(axis=0)
        a2, r2 = acc_mat.loc[h2_s].mean(axis=0), rt_mat.loc[h2_s].mean(axis=0)
        e1 = ((a1 - a1.mean()) / a1.std(ddof=1) - (r1 - r1.mean()) / r1.std(ddof=1)) / 2.0
        e2 = ((a2 - a2.mean()) / a2.std(ddof=1) - (r2 - r2.mean()) / r2.std(ddof=1)) / 2.0
        e1_c = e1.groupby([b_meta["stimulus_set"], b_meta["condition"]]).transform(lambda x: x - x.mean())
        e2_c = e2.groupby([b_meta["stimulus_set"], b_meta["condition"]]).transform(lambda x: x - x.mean())
        b_rs[i] = e1_c.corr(e2_c)
    beh_r = float(np.median(b_rs))
    beh_sb = 2.0 * beh_r / (1.0 + beh_r)
    beh_ceil = float(np.sqrt(beh_sb))
    t_eff, p_eff = stats.ttest_ind(
        df_stim.loc[df_stim["condition"] == "AWP", "efficiency"],
        df_stim.loc[df_stim["condition"] == "NWP", "efficiency"],
        equal_var=True,
    )
    checks.append(("Main R6a (Efficiency split-half & AWP vs NWP)",
                   abs(beh_ceil - 0.870624) < 1e-5 and abs(t_eff - (-0.471)) < 0.002,
                   f"r={beh_r:.3f}, SB={beh_sb:.3f}, ceil={beh_ceil:.3f}, t={t_eff:.3f}, p={p_eff:.3f}"))

    # 7b. Table S11 (LLM efficiency peaks)
    p_by_E = by_adjust(sd3["Overall_P"].values)
    n_sig_E = int(np.sum((p_by_E < 0.05) & (sd3["Overall_R"] > 0)))
    thr_E = float(sd3.loc[(p_by_E < 0.05) & (sd3["Overall_R"] > 0), "Overall_R"].min())
    ref_s11_eff = pd.read_csv(TBL_DIR / "Table_S11_LLM_efficiency_peaks.csv")
    err_s10 = 0.0
    for _, rrow in ref_s11_eff.iterrows():
        sub = sd3[sd3["Model"] == rrow["Model"]]
        pidx = sub["Overall_R"].idxmax()
        err_s10 = max(err_s10, abs(sd3.loc[pidx, "Overall_R"] - rrow["Overall_r"]),
                      abs(p_by_E[pidx] - rrow["BY_Adj_P_292"]))
    checks.append(("Table S11 (292-layer LLM efficiency prediction)",
                   err_s10 < 1e-6 and n_sig_E == 202,
                   f"sig={n_sig_E}/292, thr={thr_E:.3f}, max_err={err_s10:.2e}"))

    # 7c. Table S10 (Observed brain-behavior sensitivity)
    ref_s10_obs = pd.read_csv(TBL_DIR / "Table_S10_observed_brain_behavior_sensitivity.csv")
    cov_cs = np.column_stack([cond_bin, set_bin])
    pr_mdn, p_mdn, _ = partial_corr(df_stim["MD_netw_mean"], df_stim["efficiency"], cov_cs)
    pr_ln, p_ln, _ = partial_corr(df_stim["Lang_netw_mean"], df_stim["efficiency"], cov_cs)
    pr_dmn, p_dmn, _ = partial_corr(df_stim["DM_netw_mean"], df_stim["efficiency"], cov_cs)
    obs_by = by_adjust([p_mdn, p_ln, p_dmn])
    pr_rt_all, _, _ = partial_corr(df_stim["MD_netw_mean"], df_stim["outscan_rt_all_ms"], cov_cs)
    pr_rt_cor, _, _ = partial_corr(df_stim["MD_netw_mean"], df_stim["outscan_rt_correct_ms"], cov_cs)
    pr_acc, _, _ = partial_corr(df_stim["MD_netw_mean"], df_stim["outscan_acc_mean"], cov_cs)
    pr_len, _, _ = partial_corr(df_stim["MD_netw_mean"], df_stim["efficiency"],
                                np.column_stack([cond_bin, set_bin, df_stim["sentence_length_chars"]]))
    pr_rank, _, _ = partial_corr(stats.rankdata(df_stim["MD_netw_mean"]),
                                 stats.rankdata(df_stim["efficiency"]), cov_cs)
    loio_rs = [
        partial_corr(
            df_stim["MD_netw_mean"].values[np.arange(len(df_stim)) != i],
            df_stim["efficiency"].values[np.arange(len(df_stim)) != i],
            cov_cs[np.arange(len(df_stim)) != i],
        )[0]
        for i in range(len(df_stim))
    ]
    err_s11 = max(
        abs(pr_mdn - ref_s10_obs.loc[0, "r_or_partial_r"]),
        abs(pr_ln - ref_s10_obs.loc[1, "r_or_partial_r"]),
        abs(pr_dmn - ref_s10_obs.loc[2, "r_or_partial_r"]),
        abs(pr_rt_all - ref_s10_obs.loc[3, "r_or_partial_r"]),
        abs(pr_rt_cor - ref_s10_obs.loc[4, "r_or_partial_r"]),
        abs(pr_acc - ref_s10_obs.loc[5, "r_or_partial_r"]),
        abs(pr_len - ref_s10_obs.loc[6, "r_or_partial_r"]),
        abs(pr_rank - ref_s10_obs.loc[7, "r_or_partial_r"]),
        abs(min(loio_rs) - ref_s10_obs.loc[9, "r_or_partial_r"]),
    )
    checks.append(("Table S10 (Observed brain-behavior & sensitivity)",
                   err_s11 < 1e-6,
                   f"MDN={pr_mdn:.3f} (BY={obs_by[0]:.3f}), RT={pr_rt_all:.3f}, LOIO=[{min(loio_rs):.3f},{max(loio_rs):.3f}], max_err={err_s11:.2e}"))

    # 7d. Table S12 & Fig. 5d
    refit_df = pd.read_csv(PRED_DIR / "refit_null_MDN_FoxBrain_L25.csv")
    obs_refit = float(refit_df.loc[refit_df["type"] == "observed", "partial_r"].iloc[0])
    null_vals = refit_df.loc[refit_df["type"] != "observed", "partial_r"].values
    p_refit_mdn = float((np.sum(np.abs(null_vals) >= abs(obs_refit)) + 1) / (len(null_vals) + 1))
    fb_mdn = df_stim[["item_id"]].merge(
        pd.read_csv(PRED_DIR / "ModelB_peaks" / "result_FoxBrain-70B_Layer25_MDN.csv")[["item_id", "y_pred"]],
        on="item_id",
    )
    pr_pred_mdn, _, _ = partial_corr(fb_mdn["y_pred"], df_stim["efficiency"], cov_cs)
    checks.append(("Main R6d & Table S12 (Predicted MDN vs efficiency & refit null)",
                   abs(pr_pred_mdn - obs_refit) < 1e-6 and abs(p_refit_mdn - 0.036) < 0.001,
                   f"partial_r={pr_pred_mdn:.3f}, refit_p={p_refit_mdn:.4f} (n={len(null_vals)})"))

    # 8. Tables S13a & S13b
    md_sub = df_rois[(df_rois["Network"] == "MDN") & (~df_rois["ROI_Column"].str.contains("Precuneus"))]
    ln_sub = df_rois[(df_rois["Network"] == "LN") & (~df_rois["ROI_Column"].str.contains("Calcarine"))]
    w_md = md_sub["Voxel_Count"].values / md_sub["Voxel_Count"].sum()
    w_ln = ln_sub["Voxel_Count"].values / ln_sub["Voxel_Count"].sum()
    df_fmri["MDN_noPrecuneus"] = df_fmri[md_sub["ROI_Column"].tolist()].values @ w_md
    df_fmri["LN_noCalcarine"] = df_fmri[ln_sub["ROI_Column"].tolist()].values @ w_ln

    sh_s13 = split_half_fmri(df_fmri, ["MDN_noPrecuneus", "LN_noCalcarine"], n_splits=1000, seed=42, scopes=("Overall", "Centered"))
    ref_s13a = pd.read_csv(TBL_DIR / "Table_S13a_mask_sensitivity_reliability.csv")
    m13a = sh_s13.merge(ref_s13a, on=["Region", "Scope"], suffixes=("_live", "_ref"))
    err_s13a = float(np.max(np.abs(m13a["Median_r_live"] - m13a["Median_r_ref"])))

    item_s13 = df_fmri.groupby("item_id")[["MDN_noPrecuneus", "LN_noCalcarine"]].mean().reset_index()
    m13_df = df_stim.merge(item_s13, on="item_id")
    pr_md_noprec, _, _ = partial_corr(m13_df["MDN_noPrecuneus"], m13_df["efficiency"], cov_cs)
    pr_ln_nocalc, _, _ = partial_corr(m13_df["LN_noCalcarine"], m13_df["efficiency"], cov_cs)
    ref_s13b = pd.read_csv(TBL_DIR / "Table_S13b_mask_sensitivity_behavior.csv")
    err_s13b = max(
        abs(pr_md_noprec - ref_s13b.loc[ref_s13b["Mask"].str.contains("MDN_noPrecuneus"), "Obs_Eff_partial_r"].iloc[0]),
        abs(pr_ln_nocalc - ref_s13b.loc[ref_s13b["Mask"].str.contains("LN_noCalcarine"), "Obs_Eff_partial_r"].iloc[0]),
    )
    checks.append(("Tables S13a & S13b (Mask sensitivity: noPrecuneus & noCalcarine)",
                   err_s13a < 1e-6 and err_s13b < 1e-6,
                   f"err_rel={err_s13a:.2e}, err_beh={err_s13b:.2e}"))

    print("\n" + "=" * 72)
    print("VERIFICATION SUMMARY")
    print("=" * 72)
    report_lines.append("\n## Verification Checks\n")
    report_lines.append("| Check | Status | Details |")
    report_lines.append("|---|---|---|")
    all_pass = True
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        print(f"  [{status}] {name:62s} | {detail}")
        report_lines.append(f"| {name} | **{status}** | {detail} |")

    (SUM_DIR / "reproduction_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("=" * 72)
    print(f"ALL CHECKS PASSED: {all_pass}")
    print(f"Saved report to {SUM_DIR / 'reproduction_report.md'}")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
