"""STEP 6b - Stability of the Random Forest top-N results over random seeds.

Same procedure as step 6 (the N top-ranked VIs, 5-fold shuffled grid search, LOOCV, bootstrap CI), repeated for
15 seeds (0-14). The seed sets the shuffled tuning folds and the forest's random_state. The VI subsets are those of
step 6 (ranking of step 5, seed 42) and are kept fixed.

Paper: Table 7 (mean over seeds) and Fig. 8.
Output: results/step06_top_n/Tops_comparison_RF_15seeds_long.csv   (one row per seed and N)
        results/step06_top_n/Tops_comparison_RF_15seeds.xlsx / .csv (mean, SD, min, max over seeds)

Run:  python scripts/step06b_rf_top_n_seed_stability.py [--ranking recomputed|original|PATH] [--jobs 2]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import common
import config

SEEDS = list(range(15))


def run_seed(args):
    seed, ranking, n_min, n_max = args
    target = config.FEATURE_TARGET
    df_numeric = common.read_feature_table(config.FEATURE_TABLES["BestIndex"])
    ranked = common.load_ranking(ranking)
    rows = []
    for top_n in range(n_min, n_max + 1):
        feats = [c for c in df_numeric.columns if c in ranked[:top_n]]
        data = df_numeric[feats + [target]].replace([np.inf, -np.inf], np.nan).dropna()
        X, y = data[feats], data[target]
        grid = common.tune_rf(X, y, seed=seed)
        res = common.loocv_evaluate(grid.best_estimator_, X, y)
        ci = common.bootstrap_ci(res["Observed"], res["Predicted"])
        rows.append({"Seed": seed, "Top_N": top_n, "VIs": ", ".join(feats),
                     "R2": res["R2"], "R2_CI_low": ci["R2_CI"][0], "R2_CI_high": ci["R2_CI"][1],
                     "RMSE": res["RMSE"], "RMSE_CI_low": ci["RMSE_CI"][0], "RMSE_CI_high": ci["RMSE_CI"][1],
                     "MAE": res["MAE"], "best_params": str(grid.best_params_)})
    print(f"seed {seed} done", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranking", default="recomputed")
    ap.add_argument("--n-min", type=int, default=2)
    ap.add_argument("--n-max", type=int, default=18)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    out = config.out_dir("step06_top_n")
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        parts = list(ex.map(run_seed, [(s, a.ranking, a.n_min, a.n_max) for s in SEEDS]))
    long = pd.DataFrame([r for p in parts for r in p])
    long.to_csv(out / "Tops_comparison_RF_15seeds_long.csv", index=False)
    g = long.groupby("Top_N")
    summ = pd.DataFrame({"VIs": g["VIs"].first(), "n_seeds": g.size()})
    for c in ("R2", "RMSE", "MAE"):
        summ[f"{c}_mean"] = g[c].mean(); summ[f"{c}_sd"] = g[c].std(ddof=1)
        summ[f"{c}_min"] = g[c].min(); summ[f"{c}_max"] = g[c].max()
    for c in ("R2_CI_low", "R2_CI_high", "RMSE_CI_low", "RMSE_CI_high"):
        summ[f"{c}_mean"] = g[c].mean()
    summ = summ.reset_index()
    summ.to_csv(out / "Tops_comparison_RF_15seeds.csv", index=False)
    summ.to_excel(out / "Tops_comparison_RF_15seeds.xlsx", index=False)
    print(summ[["Top_N", "R2_mean", "R2_sd", "RMSE_mean", "MAE_mean"]].round(4).to_string(index=False))
