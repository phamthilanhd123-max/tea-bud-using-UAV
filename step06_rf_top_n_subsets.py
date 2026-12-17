"""STEP 6 - Random Forest with the N most important VIs (N = 2 ... 18).

For every N the N top-ranked VIs are taken from the ranking, the Random Forest is tuned with a grid
search, evaluated with LOOCV and a bootstrap 95 % CI is attached.

Paper: Table 7 (metrics for each number of VIs); Fig. 8 is drawn from this table in step 9.
Input : data/processed/feature_table_BestIndex.xlsx
        data/processed/vi_importance_ranking_original.xlsx  (--ranking original) or the output of step 5 (default)
Output: results/step06_top_n/Tops_comparison_RF.csv / .xlsx
        results/step06_top_n/predictions_top<N>.csv

Run:  python scripts/step06_rf_top_n_subsets.py [--ranking recomputed|original|PATH]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import common
import config

parser = argparse.ArgumentParser()
parser.add_argument("--ranking", default="recomputed")
parser.add_argument("--n-min", type=int, default=2)
parser.add_argument("--n-max", type=int, default=18)
args = parser.parse_args()

target = config.FEATURE_TARGET
df_numeric = common.read_feature_table(config.FEATURE_TABLES["BestIndex"])
ranked = common.load_ranking(args.ranking)
out = config.out_dir("step06_top_n")

rows = []
for top_n in range(args.n_min, args.n_max + 1):
    top_features = ranked[:top_n]
    # Keep the column order of the feature table (as the original scripts did).
    aligned = [c for c in df_numeric.columns if c in top_features]
    data = df_numeric[aligned + [target]].replace([np.inf, -np.inf], np.nan).dropna()
    X, y = data[aligned], data[target]

    grid = common.tune_rf(X, y)
    model = grid.best_estimator_
    res = common.loocv_evaluate(model, X, y)
    ci = common.bootstrap_ci(res["Observed"], res["Predicted"])

    rows.append({
        "Top_N": top_n,
        "VIs": ", ".join(aligned),
        "R2": res["R2"], "R2_CI_low": ci["R2_CI"][0], "R2_CI_high": ci["R2_CI"][1],
        "RMSE": res["RMSE"], "RMSE_CI_low": ci["RMSE_CI"][0], "RMSE_CI_high": ci["RMSE_CI"][1],
        "MAE": res["MAE"],
        "best_params": str(grid.best_params_),
        "n_samples": len(data),
    })
    pd.DataFrame({"Observed": res["Observed"], "Predicted": res["Predicted"]}).to_csv(
        out / f"predictions_top{top_n}.csv", index=False)
    print(f"Top {top_n:2d}: R2={res['R2']:.4f}  RMSE={res['RMSE']:.4f}  MAE={res['MAE']:.4f}  {grid.best_params_}")

summary = pd.DataFrame(rows)
summary.to_csv(out / "Tops_comparison_RF.csv", index=False)
summary.to_excel(out / "Tops_comparison_RF.xlsx", index=False)
print(f"\nSaved {out / 'Tops_comparison_RF.csv'}")
