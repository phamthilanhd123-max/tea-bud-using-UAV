"""STEP 4 - Compare eight regression / machine-learning models with leave-one-out CV.

Pipeline (one feature set per run):
  1. Pearson correlation of every VI with SPAD.
  2. Variance-inflation-factor (VIF) filtering of the VIs for multiple linear regression (MLR).
  3. LOOCV of MLR (VIF-filtered VIs) and of Ridge, Lasso, ElasticNet, PLSR, SVR, Random Forest
     and XGBoost (all 18 VIs, default settings).
  4. Grid-search tuning of the best model, final LOOCV, bootstrap 95 % CI.
  5. Observed-vs-predicted plot, residual plot and SHAP summary of the tuned model.

Paper: Table 5 (VIF-retained VIs), Table 6 (model comparison), Fig. 6 (observed vs predicted
of the tuned best model).
Input : data/processed/feature_table_<feature-set>.xlsx
Output: results/step04_models_<feature-set>/ (Correlation_SPAD.xlsx, Final_VIF.xlsx,
        Model_Comparison_LOOCV.xlsx, <model>_Final_Predicted.xlsx, plots, SHAP figure)

Original files: Models_Modify {1,2,3}/Models_M{1,2,3}_2_them mo hinh.py (identical code except
the input file) and Models_Modify 3/TuongQuan_VIF_M3.py (the VIF part).

Run:  python scripts/step04_compare_models_loocv.py --feature-set BestIndex
      python scripts/step04_compare_models_loocv.py --feature-set BestIndex --mlr-predictors GMR,SR,SAVI
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.svm import SVR
from statsmodels.stats.outliers_influence import variance_inflation_factor
from xgboost import XGBRegressor

import common
import config

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("[warning] 'shap' is not installed: the SHAP figure will be skipped.")

parser = argparse.ArgumentParser()
parser.add_argument("--feature-set", choices=list(config.FEATURE_TABLES), default="BestIndex")
parser.add_argument("--feature-file", default=None, help="override the .xlsx feature table")
parser.add_argument("--vif-threshold", type=float, default=10.0)
parser.add_argument(
    "--mlr-predictors", default=None,
    help="comma-separated VIs for MLR; skips the VIF filter (e.g. GMR,SR,SAVI)",
)
parser.add_argument("--final-model", default=None,
                    help="model to tune and evaluate in the final step (default: the best model of the comparison)")
args = parser.parse_args()

target = config.FEATURE_TARGET
file_name = args.feature_file or config.FEATURE_TABLES[args.feature_set]
out = config.out_dir(f"step04_models_{args.feature_set}")
TOP_N_FOR_MLR = 18  # all 18 VIs enter the VIF filter

df_numeric = common.read_feature_table(file_name)

# ---- 1. Pearson correlation with SPAD ----------------------------------------------------
corr_spad = df_numeric.corr()[target].drop(target)
corr_result = pd.DataFrame({"Variable": corr_spad.index, "Pearson_r": corr_spad.values})
corr_result["Abs_r"] = corr_result["Pearson_r"].abs()
corr_result = corr_result.sort_values(by="Abs_r", ascending=False)
corr_result.to_excel(out / "Correlation_SPAD.xlsx", index=False)
print("\n===== CORRELATION WITH SPAD (top 5) =====")
print(corr_result.head())

# ---- 2. VIF filter for MLR ---------------------------------------------------------------
selected_vars = corr_result.head(TOP_N_FOR_MLR)["Variable"].tolist()

if args.mlr_predictors:
    mlr_features = [v.strip() for v in args.mlr_predictors.split(",")]
    X_vif = df_numeric[mlr_features].copy()
else:
    X_vif = df_numeric[selected_vars].copy()
    # TODO-AUTHOR: no constant is added before computing the VIF, and variables are removed one by
    # one while VIF > threshold (10). The retained set therefore comes from the data and may differ
    # from manuscript Table 5, which must be regenerated from the output of this step
    # (results/step04_models_<set>/Final_VIF.xlsx). Use --mlr-predictors to force a set.
    while True:
        vif_df = pd.DataFrame({
            "Variable": X_vif.columns,
            "VIF": [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])],
        })
        if vif_df["VIF"].max() <= args.vif_threshold:
            break
        remove_var = vif_df.loc[vif_df["VIF"].idxmax(), "Variable"]
        print(f"Removed by VIF: {remove_var}")
        X_vif = X_vif.drop(columns=[remove_var])

final_vif = pd.DataFrame({
    "Variable": X_vif.columns,
    "VIF": [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])],
})
final_vif["Tolerance"] = 1 / final_vif["VIF"]
final_vif.to_excel(out / "Final_VIF.xlsx", index=False)
print("\n===== VIs USED BY MLR =====")
print(final_vif)

# ---- data for the models -----------------------------------------------------------------
mlr_features = final_vif["Variable"].tolist()
all_features = [c for c in df_numeric.columns if c != target]
y_all = df_numeric[target].copy()

data_mlr = pd.concat([df_numeric[mlr_features], y_all], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
X_mlr, y_mlr = data_mlr[mlr_features], data_mlr[target]
data_ml = pd.concat([df_numeric[all_features], y_all], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
X_ml, y_ml = data_ml[all_features], data_ml[target]
print(f"\nSamples: {len(data_ml)}   VIs: {len(all_features)}")

# ---- 3. baseline models, LOOCV -----------------------------------------------------------
results = {"MLR": common.loocv_evaluate(LinearRegression(), X_mlr, y_mlr)}

# TODO-AUTHOR: with these settings Lasso (alpha=0.1), ElasticNet (alpha=0.1) and the linear SVR
# (C=1) shrink every coefficient to zero on 0-1 features and predict a constant (R2 < 0).
# They are kept as they were used for Table 6. Either tune them or state in the manuscript
# that the baseline models are intentionally left untuned.
models_dict = {
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1),
    "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5),
    "PLSR": PLSRegression(n_components=2),
    "SVR": SVR(kernel="linear", C=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_features="sqrt",
                                           random_state=config.SEED, n_jobs=1),
    "XGBoost": XGBRegressor(objective="reg:squarederror", n_estimators=100, max_depth=3,
                            learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                            random_state=config.SEED, n_jobs=1),
}
for name, model in models_dict.items():
    print(f"Training {name} ...")
    results[name] = common.loocv_evaluate(model, X_ml, y_ml)

comparison = pd.DataFrame({
    "Model": list(results),
    "R2": [results[m]["R2"] for m in results],
    "RMSE": [results[m]["RMSE"] for m in results],
    "MAE": [results[m]["MAE"] for m in results],
}).sort_values(by="R2", ascending=False)
print("\n===== MODEL COMPARISON (LOOCV) =====")
print(comparison.to_string(index=False))
comparison.to_excel(out / "Model_Comparison_LOOCV.xlsx", index=False)

# ---- 4. tune the best model, final LOOCV, bootstrap CI ------------------------------------
best_model_name = args.final_model or comparison.iloc[0]["Model"]
print(f"\n===== BEST MODEL: {best_model_name} =====")
X_best, y_best = (X_mlr, y_mlr) if best_model_name == "MLR" else (X_ml, y_ml)

param_grid, base_estimator = {}, None
if best_model_name == "XGBoost":
    base_estimator = XGBRegressor(objective="reg:squarederror", subsample=0.8, colsample_bytree=0.8,
                                  random_state=config.SEED, n_jobs=1)
    param_grid = common.XGB_GRID
elif best_model_name == "Random Forest":
    base_estimator = RandomForestRegressor(random_state=config.SEED, n_jobs=1)
    param_grid = common.RF_GRID
elif best_model_name == "Ridge":
    base_estimator, param_grid = Ridge(), {"alpha": [0.01, 0.1, 1.0, 10.0]}
elif best_model_name == "Lasso":
    base_estimator, param_grid = Lasso(), {"alpha": [0.001, 0.01, 0.1, 1.0]}
elif best_model_name == "ElasticNet":
    base_estimator = ElasticNet()
    param_grid = {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.2, 0.5, 0.8]}
elif best_model_name == "SVR":
    base_estimator, param_grid = SVR(), {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}
elif best_model_name == "PLSR":
    base_estimator, param_grid = PLSRegression(), {"n_components": [1, 2, 3, 4, 5]}
else:
    base_estimator = LinearRegression()  # MLR is not tuned

if param_grid:
    # TODO-AUTHOR: the grid search sees all samples and the LOOCV below re-uses the selected
    # settings on the same samples (not nested), so the tuned R2 is slightly optimistic.
    # Either use nested CV or mention it as a limitation.
    cv_tune = KFold(n_splits=5, shuffle=True, random_state=config.SEED)
    grid_search = GridSearchCV(base_estimator, param_grid, cv=cv_tune,
                               scoring="neg_mean_squared_error", n_jobs=1)
    grid_search.fit(X_best, y_best)
    tuned_model = grid_search.best_estimator_
    print("Best hyper-parameters:", grid_search.best_params_)
else:
    tuned_model = base_estimator
    print("No tuning for this model.")

final = common.loocv_evaluate(tuned_model, X_best, y_best)
y_true_final, y_pred_final = final["Observed"], final["Predicted"]
ci = common.bootstrap_ci(y_true_final, y_pred_final)
print(f"\n===== FINAL RESULT ({best_model_name}, tuned) =====")
print(f"R2   = {final['R2']:.4f} (95% CI: [{ci['R2_CI'][0]:.4f}, {ci['R2_CI'][1]:.4f}])")
print(f"RMSE = {final['RMSE']:.4f} (95% CI: [{ci['RMSE_CI'][0]:.4f}, {ci['RMSE_CI'][1]:.4f}])")
print(f"MAE  = {final['MAE']:.4f}")

pd.DataFrame({"Observed": y_true_final, "Predicted": y_pred_final}).to_excel(
    out / f"{best_model_name}_Final_Predicted.xlsx", index=False)

# ---- 5. plots ----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
ax1.scatter(y_true_final, y_pred_final, s=60, edgecolors="k", alpha=0.8)
lo = min(y_true_final.min(), y_pred_final.min())
hi = max(y_true_final.max(), y_pred_final.max())
ax1.plot([lo, hi], [lo, hi], "r--", linewidth=2)
ax1.set_xlabel("Observed SPAD / 100", fontsize=12)
ax1.set_ylabel("Predicted SPAD / 100", fontsize=12)
ax1.set_title(f"{best_model_name} (tuned)\nR2={final['R2']:.3f}, RMSE={final['RMSE']:.3f}", fontsize=14)
residuals = y_true_final - y_pred_final
ax2.scatter(y_pred_final, residuals, s=60, edgecolors="k", alpha=0.8, color="orange")
ax2.axhline(y=0, color="r", linestyle="--", linewidth=2)
ax2.set_xlabel("Predicted SPAD / 100", fontsize=12)
ax2.set_ylabel("Residuals", fontsize=12)
ax2.set_title("Residual analysis", fontsize=14)
plt.tight_layout()
plt.savefig(out / f"{best_model_name}_Evaluation_Plots.png", dpi=300)
plt.close()

if HAS_SHAP:
    tuned_model.fit(X_best, y_best)
    plt.figure(figsize=(10, 6))
    if best_model_name in ["XGBoost", "Random Forest"]:
        shap_values = shap.TreeExplainer(tuned_model).shap_values(X_best)
    elif best_model_name in ["MLR", "Ridge", "Lasso", "ElasticNet"]:
        shap_values = shap.LinearExplainer(tuned_model, X_best).shap_values(X_best)
    else:  # SVR, PLSR
        X_summary = shap.sample(X_best, min(len(X_best), 10))
        shap_values = shap.KernelExplainer(tuned_model.predict, X_summary).shap_values(X_best)
    shap.summary_plot(shap_values, X_best, show=False)
    plt.title(f"SHAP summary plot - {best_model_name}", fontsize=14)
    plt.tight_layout()
    plt.savefig(out / f"{best_model_name}_SHAP_Summary.png", dpi=300, bbox_inches="tight")
    plt.close()

print(f"\nDone. Outputs in {out}")
