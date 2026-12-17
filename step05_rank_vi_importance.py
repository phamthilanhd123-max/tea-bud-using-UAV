"""STEP 5 - Rank the 18 VIs by Random Forest feature importance.

A tuned Random Forest (grid search, see common.RF_GRID) is fitted to all 18 Best-Index VIs
and its built-in `feature_importances_` (mean decrease in impurity, normalised) gives the ranking from which the
top-N subsets of step 6 are taken.

Paper: Fig. 7 (feature importance of the 18 VIs; VDVI, MTCI and EXG rank first).
Input : data/processed/feature_table_BestIndex.xlsx
Output: results/step05_vi_importance_ranking/vi_importance_ranking_recomputed.xlsx

Note: the ranking file used for the published top-N results is shipped as
data/processed/vi_importance_ranking_original.xlsx. Steps 6 and 7 read the output of this step by
default (--ranking recomputed); pass --ranking original to use the shipped file instead.
The importances depend slightly on library version and seed, so the order of the lower
ranks can differ between the two files.

TODO-AUTHOR: the script that produced vi_importance_ranking_original.xlsx was not among the
files found; this step is a re-implementation of what the top-N scripts expect from it. The original
file was computed on the first version of the table (see step 2), so the default is the new ranking.

Run:  python scripts/step05_rank_vi_importance.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import common
import config

df_numeric = common.read_feature_table(config.FEATURE_TABLES["BestIndex"])
features = [c for c in df_numeric.columns if c != config.FEATURE_TARGET]
data = df_numeric.replace([np.inf, -np.inf], np.nan).dropna()
X, y = data[features], data[config.FEATURE_TARGET]

grid = common.tune_rf(X, y)
print("Best hyper-parameters:", grid.best_params_)
model = grid.best_estimator_.fit(X, y)

ranking = pd.DataFrame({"Variable": features, "Importance": model.feature_importances_})
ranking = ranking.sort_values("Importance", ascending=False).reset_index(drop=True)

out = config.out_dir("step05_vi_importance_ranking")
ranking.to_excel(out / "vi_importance_ranking_recomputed.xlsx", index=False)
print(ranking.to_string())

# Fig. 7: importance of all 18 VIs
import matplotlib.pyplot as plt
common.set_publication_style()
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(ranking["Variable"], ranking["Importance"], color="#1f77b4")
ax.invert_yaxis()
ax.set_xlabel("Feature importance", fontsize=13)
ax.set_ylabel("Vegetation index", fontsize=13)
ax.set_title("Feature importance - Random Forest", fontsize=14)
plt.tight_layout()
plt.savefig(out / "Feature_Importance_18VIs.png", dpi=300)
plt.close()

original = pd.read_excel(config.RANKING_ORIGINAL).sort_values("Importance", ascending=False)
print("\nTop-5, this run     :", ranking["Variable"].head(5).tolist())
print("Top-5, original file:", original["Variable"].head(5).tolist())
