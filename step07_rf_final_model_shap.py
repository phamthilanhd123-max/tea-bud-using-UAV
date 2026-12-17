"""STEP 7 - Final Random Forest model on the top-3 VIs: LOOCV metrics, feature importance and SHAP.

Reproduces the headline result of the paper (Random Forest on the top-3 VIs), the feature
importance bar chart and the SHAP bar, beeswarm and dependence plots.

Paper: Fig. 9 (observed vs predicted), Fig. 10 (feature importance), Fig. 11-12 (SHAP).
Input : data/processed/feature_table_BestIndex.xlsx
        data/processed/vi_importance_ranking_original.xlsx  (--ranking original) or the output of step 5 (default)
Output: results/step07_top3_final_model/ (Result_Publication.xlsx, Importance_Pct.xlsx,
        Evaluation_Plots.png, Feature_Importance.png, SHAP_*.png, Metrics.txt)

Use --colored-dependence for the coloured SHAP dependence plots.

Run:  python scripts/step07_rf_final_model_shap.py [--top-n 3] [--ranking recomputed|original|PATH]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
import config

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("[warning] 'shap' is not installed: SHAP figures will be skipped.")

parser = argparse.ArgumentParser()
parser.add_argument("--top-n", type=int, default=3)
parser.add_argument("--ranking", default="recomputed")
parser.add_argument("--colored-dependence", action="store_true")
args = parser.parse_args()
top_n = args.top_n

target = config.FEATURE_TARGET
out = config.out_dir(f"step07_top{top_n}_final_model")
common.set_publication_style()

# ---- data: the N top-ranked VIs, in the column order of the feature table ---------------
df_numeric = common.read_feature_table(config.FEATURE_TABLES["BestIndex"])
top_features = common.load_ranking(args.ranking)[:top_n]
print(f"Top {top_n} VIs: {top_features}")
aligned_features = [c for c in df_numeric.columns if c in top_features]
data = df_numeric[aligned_features + [target]].replace([np.inf, -np.inf], np.nan).dropna()
X, y = data[aligned_features], data[target]
print(f"Samples: {len(data)}   Features: {len(aligned_features)}")

# ---- tuning, LOOCV, bootstrap CI --------------------------------------------------------
grid = common.tune_rf(X, y)
tuned_model = grid.best_estimator_
print("Best hyper-parameters:", grid.best_params_)

res = common.loocv_evaluate(tuned_model, X, y)
y_true_all, y_pred_all = res["Observed"], res["Predicted"]
r2, rmse, mae = res["R2"], res["RMSE"], res["MAE"]
ci = common.bootstrap_ci(y_true_all, y_pred_all)

summary = (
    f"Random Forest, top {top_n} VIs {aligned_features}\n"
    f"best params: {grid.best_params_}\n"
    f"R2   = {r2:.4f}  (95% CI: [{ci['R2_CI'][0]:.4f}, {ci['R2_CI'][1]:.4f}])\n"
    f"RMSE = {rmse:.4f}  (95% CI: [{ci['RMSE_CI'][0]:.4f}, {ci['RMSE_CI'][1]:.4f}])\n"
    f"MAE  = {mae:.4f}\n"
)
print("\n" + summary)
(out / "Metrics.txt").write_text(summary, encoding="utf-8")

result_df = pd.DataFrame({"Observed": y_true_all, "Predicted": y_pred_all})
result_df["Residual"] = result_df["Observed"] - result_df["Predicted"]
result_df.to_excel(out / f"RF_Top{top_n}_Result_Publication.xlsx", index=False)

# ---- observed vs predicted, residuals ---------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
ax1.scatter(y_true_all, y_pred_all, s=60, edgecolors="k", alpha=0.8)
lo, hi = min(y_true_all.min(), y_pred_all.min()), max(y_true_all.max(), y_pred_all.max())
ax1.plot([lo, hi], [lo, hi], "r--", linewidth=2)
ax1.set_xlabel("Observed SPAD / 100", fontsize=12)
ax1.set_ylabel("Predicted SPAD / 100", fontsize=12)
ax1.set_title(f"Observed vs predicted SPAD\nR2={r2:.3f}, RMSE={rmse:.3f}", fontsize=14)
ax2.scatter(y_pred_all, y_true_all - y_pred_all, s=60, edgecolors="k", alpha=0.8, color="orange")
ax2.axhline(y=0, color="r", linestyle="--", linewidth=2)
ax2.set_xlabel("Predicted SPAD / 100", fontsize=12)
ax2.set_ylabel("Residuals", fontsize=12)
ax2.set_title("Residual analysis", fontsize=14)
plt.tight_layout()
plt.savefig(out / f"RF_Top{top_n}_Evaluation_Plots.png", dpi=300)
plt.close()

# ---- feature importance (Random Forest built-in, % of total) ----------------------------------
tuned_model.fit(X, y)
raw_importance = tuned_model.feature_importances_
pct_importance = raw_importance / raw_importance.sum() * 100
importance_df = pd.DataFrame({"Variable": aligned_features, "RF_importance_pct": pct_importance})

# Importance shares: the built-in impurity-based `feature_importances_` and, next to it, the mean |SHAP| share,
# so that the figure legend can name the right quantity.
shap_values = None
if HAS_SHAP:
    shap_values = shap.Explainer(tuned_model)(X)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    importance_df["mean_abs_SHAP"] = mean_abs_shap
    importance_df["SHAP_pct"] = mean_abs_shap / mean_abs_shap.sum() * 100
importance_df = importance_df.sort_values("RF_importance_pct", ascending=False)
importance_df.to_excel(out / f"RF_Top{top_n}_Importance_Pct.xlsx", index=False)
print(importance_df.round(4).to_string(index=False))

plt.figure(figsize=(8, 4))
bars = plt.barh(importance_df["Variable"], importance_df["RF_importance_pct"],
                color="#0072B2", edgecolor="black", height=0.4)
ax = plt.gca()
ax.invert_yaxis()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for bar in bars:
    plt.text(bar.get_width() * 1.02, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.1f}%",
             ha="left", va="center", fontsize=12, fontweight="bold")
plt.xlim(0, importance_df["RF_importance_pct"].max() * 1.15)
plt.xlabel("Feature importance (%)", fontsize=12, fontweight="bold")
plt.ylabel("Vegetation indices", fontsize=12, fontweight="bold")
plt.title(f"Random Forest feature importance (top {top_n})", fontsize=14, fontweight="bold", pad=15)
plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(out / f"RF_Top{top_n}_Feature_Importance.png", dpi=300, bbox_inches="tight")
plt.close()

# ---- SHAP figures -----------------------------------------------------------------------
if HAS_SHAP:
    # SHAP importance as % of the summed mean |SHAP| (manuscript Fig. 10) and the raw SHAP values
    shap_pct = importance_df.sort_values("SHAP_pct", ascending=False)
    plt.figure(figsize=(8, 4))
    bars = plt.barh(shap_pct["Variable"], shap_pct["SHAP_pct"], color="#0072B2", edgecolor="black", height=0.5)
    plt.gca().invert_yaxis()
    for bar in bars:
        plt.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.1f}%",
                 ha="left", va="center", fontsize=12, fontweight="bold")
    plt.xlim(0, shap_pct["SHAP_pct"].max() * 1.2)
    plt.xlabel("Feature importance (%)", fontsize=12, fontweight="bold")
    plt.ylabel("Vegetation indices", fontsize=12, fontweight="bold")
    plt.title(f"SHAP feature importance (top {top_n})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / f"RF_Top{top_n}_SHAP_Percent.png", dpi=300, bbox_inches="tight")
    plt.close()
    shap_tab = pd.DataFrame(shap_values.values, columns=aligned_features)
    for c in aligned_features:
        shap_tab[f"{c}_value"] = X[c].values
    shap_tab.to_csv(out / f"RF_Top{top_n}_SHAP_values.csv", index=False)

    plt.figure(figsize=(8, 6))
    shap.plots.bar(shap_values, max_display=len(aligned_features), show=False)
    plt.title(f"SHAP feature importance (top {top_n})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / f"RF_Top{top_n}_SHAP_Bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(shap_values, max_display=len(aligned_features), show=False)
    plt.title(f"SHAP summary plot (top {top_n})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / f"RF_Top{top_n}_SHAP_Summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    for feature in importance_df["Variable"].head(3):
        plt.figure(figsize=(8, 6))
        if args.colored_dependence:
            shap.plots.scatter(shap_values[:, feature], color=shap_values[:, feature], show=False)
        else:
            shap.plots.scatter(shap_values[:, feature], show=False)
        plt.title(f"SHAP dependence plot ({feature})", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out / f"RF_Top{top_n}_SHAP_Dependence_{feature}.png", dpi=300, bbox_inches="tight")
        plt.close()

print(f"\nDone. Outputs in {out}")
