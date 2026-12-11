#!/usr/bin/env python3
"""
02_run_nested_cv_encoding.py
============================
Full-reproducibility script implementing the nested cross-validated Ridge
regression encoding pipeline for:
  - Model A: Surface-feature baseline (chinese_char_count, mean_stroke_count,
             mean_word_frequency_NAER2019)
  - Model B: LLM embeddings only (PCA retaining 90% variance, raw scale)
  - Model C: Combined surface features + PCA-reduced LLM embeddings (shared alpha)
  - Behavioral efficiency prediction (item-level z-scored efficiency)
  - Strict 1,000-iteration refit permutation null (shuffling neural targets
    within condition x stimulus_set cells and refitting the full nested CV)

Cross-validation design:
  - Outer CV: 64-fold Leave-One-Pair-Out (each fold holds out 1 matched AWP-NWP pair)
  - Inner CV: 5-fold GroupKFold selecting alpha from 30 log-spaced values in
    [1e-3, 1e1] minimizing Mean Absolute Error (scoring = 'neg_mean_absolute_error')

Usage (from repository root):
    python code/02_run_nested_cv_encoding.py --mode modelA
    python code/02_run_nested_cv_encoding.py --mode full --emb-dir embeddings_cache --out-dir results/rerun
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler

ALPHA_GRID = np.logspace(-3, 1, 30)
SURFACE_COLS = ["chinese_char_count", "mean_stroke_count", "mean_word_frequency_NAER2019"]
NETWORK_COLS = {"MDN": "MD_netw_mean", "LN": "Lang_netw_mean", "DMN": "DM_netw_mean"}


def build_pair_groups(stim_df: pd.DataFrame) -> np.ndarray:
    """Assign each of the 128 items to one of 64 matched AWP-NWP pairs within set."""
    df = stim_df.copy().reset_index(drop=True)
    groups = np.zeros(len(df), dtype=int)
    pair_id = 0
    for s in ["A", "B"]:
        awp_idx = df.index[(df["stimulus_set"] == s) & (df["condition"] == "AWP")].tolist()
        nwp_idx = df.index[(df["stimulus_set"] == s) & (df["condition"] == "NWP")].tolist()
        assert len(awp_idx) == len(nwp_idx) == 32
        for a, n in zip(awp_idx, nwp_idx):
            groups[a] = pair_id
            groups[n] = pair_id
            pair_id += 1
    return groups


def run_nested_lopo_ridge(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                          scale_X_cols: list = None, inner_splits: int = 5):
    """64-fold Leave-One-Pair-Out Ridge with 5-fold GroupKFold inner MAE tuning."""
    y_z = (y - y.mean()) / y.std(ddof=0)
    y_pred = np.zeros_like(y_z, dtype=float)
    best_alphas = np.zeros(len(y_z), dtype=float)

    for g in np.unique(groups):
        test_mask = groups == g
        train_mask = ~test_mask
        X_tr, X_te = X[train_mask].copy(), X[test_mask].copy()
        y_tr, g_tr = y_z[train_mask], groups[train_mask]

        if scale_X_cols:
            sc = StandardScaler()
            X_tr[:, scale_X_cols] = sc.fit_transform(X_tr[:, scale_X_cols])
            X_te[:, scale_X_cols] = sc.transform(X_te[:, scale_X_cols])

        gs = GridSearchCV(
            Ridge(),
            param_grid={"alpha": ALPHA_GRID},
            scoring="neg_mean_absolute_error",
            cv=GroupKFold(n_splits=inner_splits),
            n_jobs=1,
        )
        gs.fit(X_tr, y_tr, groups=g_tr)
        y_pred[test_mask] = gs.best_estimator_.predict(X_te)
        best_alphas[test_mask] = gs.best_params_["alpha"]

    r_val, p_val = stats.pearsonr(y_z, y_pred)
    mae_val = float(np.mean(np.abs(y_z - y_pred)))
    return y_z, y_pred, best_alphas, float(r_val), float(p_val), mae_val


def run_refit_permutation_null(X_pca: np.ndarray, y_neural: np.ndarray, y_eff: np.ndarray,
                               stim_df: pd.DataFrame, groups: np.ndarray,
                               n_iter: int = 1000, seed: int = 42):
    """Strict refit permutation null: permute neural targets within condition x set."""
    rng = np.random.default_rng(seed)
    cond = (stim_df["condition"] == "AWP").astype(float).values
    sset = (stim_df["stimulus_set"] == "A").astype(float).values
    cov = np.column_stack([np.ones(len(stim_df)), cond, sset])

    def partial_r(a, b):
        ra = a - cov @ np.linalg.lstsq(cov, a, rcond=None)[0]
        rb = b - cov @ np.linalg.lstsq(cov, b, rcond=None)[0]
        return float(stats.pearsonr(ra, rb)[0])

    _, y_pred_obs, _, _, _, _ = run_nested_lopo_ridge(X_pca, y_neural, groups)
    obs_r = partial_r(y_pred_obs, y_eff)

    cell_indices = [
        stim_df.index[(stim_df["condition"] == c) & (stim_df["stimulus_set"] == s)].values
        for c in ["AWP", "NWP"] for s in ["A", "B"]
    ]
    null_rs = np.zeros(n_iter)
    for i in range(n_iter):
        y_perm = y_neural.copy()
        for idx in cell_indices:
            y_perm[idx] = rng.permutation(y_perm[idx])
        _, yp, _, _, _, _ = run_nested_lopo_ridge(X_pca, y_perm, groups)
        null_rs[i] = partial_r(yp, y_eff)

    p_refit = (np.sum(np.abs(null_rs) >= abs(obs_r)) + 1) / (n_iter + 1)
    return obs_r, null_rs, float(p_refit)


def main():
    parser = argparse.ArgumentParser(description="Run nested-CV Ridge encoding models.")
    parser.add_argument("--mode", choices=["modelA", "full"], default="modelA")
    parser.add_argument("--stimuli", type=Path, default=Path("data/stimuli_metadata_128items.csv"))
    parser.add_argument("--emb-dir", type=Path, default=Path("embeddings_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/rerun"))
    args = parser.parse_args()

    stim_df = pd.read_csv(args.stimuli).sort_values("item_id").reset_index(drop=True)
    groups = build_pair_groups(stim_df)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    X_surf = stim_df[SURFACE_COLS].values.astype(float)
    print("=== Running Model A (Surface-Feature Baseline) ===")
    for net_name, net_col in NETWORK_COLS.items():
        y = stim_df[net_col].values.astype(float)
        y_z, y_pred, alphas, r_val, p_val, mae = run_nested_lopo_ridge(
            X_surf, y, groups, scale_X_cols=[0, 1, 2]
        )
        print(f"  Model A | {net_name:3s} | r = {r_val:+.4f}, p = {p_val:.4f}, MAE = {mae:.4f}")
        out_df = stim_df[["item_id", "items", "condition", "stimulus_set"]].copy()
        out_df["y_true"] = y_z
        out_df["y_pred"] = y_pred
        out_df["best_alpha"] = alphas
        out_df.to_csv(args.out_dir / f"ModelA_{net_name}.csv", index=False, encoding="utf-8-sig")

    if args.mode == "full":
        if not args.emb_dir.exists():
            raise FileNotFoundError(
                f"Embeddings directory not found: {args.emb_dir}. "
                "Run code/01_extract_llm_embeddings.py first, or use code/03_reproduce_all_results.py."
            )
        rows_B, rows_C, rows_E = [], [], []
        for model_dir in sorted(p for p in args.emb_dir.iterdir() if p.is_dir()):
            model_name = model_dir.name
            for layer_file in sorted(model_dir.glob("layer_*.npz")):
                layer_num = int(layer_file.stem.split("_")[1])
                npz = np.load(layer_file, allow_pickle=True)
                emb_df = pd.DataFrame(npz["embeddings"])
                emb_df.insert(0, "item_id", npz["item_id"])
                merged = stim_df[["item_id"]].merge(emb_df, on="item_id", how="left")
                X_emb = merged.drop(columns=["item_id"]).values.astype(float)

                pca = PCA(n_components=0.90, svd_solver="full")
                X_pca = pca.fit_transform(X_emb)
                n_pcs = X_pca.shape[1]
                X_comb = np.hstack([X_pca, X_surf])
                surf_idx = list(range(n_pcs, n_pcs + X_surf.shape[1]))

                for net_name, net_col in NETWORK_COLS.items():
                    y = stim_df[net_col].values.astype(float)
                    _, _, _, rB, pB, maeB = run_nested_lopo_ridge(X_pca, y, groups)
                    _, _, _, rC, pC, maeC = run_nested_lopo_ridge(X_comb, y, groups, scale_X_cols=surf_idx)
                    rows_B.append({"Model": model_name, "Layer": layer_num, "Network": net_name,
                                   "n_PCs": n_pcs, "Overall_R": rB, "Overall_P": pB, "Overall_MAE": maeB})
                    rows_C.append({"Model": model_name, "Layer": layer_num, "Network": net_name,
                                   "n_PCs": n_pcs, "Overall_R": rC, "Overall_P": pC, "Overall_MAE": maeC})

                y_eff = stim_df["efficiency"].values.astype(float)
                _, _, _, rE, pE, maeE = run_nested_lopo_ridge(X_pca, y_eff, groups)
                rows_E.append({"Model": model_name, "Layer": layer_num, "n_PCs": n_pcs,
                               "Overall_R": rE, "Overall_P": pE, "Overall_MAE": maeE})

        pd.DataFrame(rows_B).to_csv(args.out_dir / "ModelB_all_layers.csv", index=False)
        pd.DataFrame(rows_C).to_csv(args.out_dir / "ModelC_all_layers.csv", index=False)
        pd.DataFrame(rows_E).to_csv(args.out_dir / "Efficiency_all_layers.csv", index=False)
        print(f"Saved full rerun summaries to {args.out_dir}")


if __name__ == "__main__":
    main()
