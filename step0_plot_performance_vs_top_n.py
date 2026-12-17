"""STEP 9 - Performance of Random Forest as a function of the number of VIs (manuscript Fig. 8).

Input : results/step06_top_n/Tops_comparison_RF_15seeds.csv   (step 6b: mean over 15 seeds; default, as in the paper)
        results/step06_top_n/Tops_comparison_RF.csv           (step 6, seed 42 only; use --single-seed)
        or, with --legacy-table, the hand-assembled Excel table of the manuscript
        (columns 'Top of VIs', 'R2', 'RMSE', 'MAE' holding strings such as 'R2 = 0.6301 (95% CI ...)').
Output: results/step09_performance_plot/Performance_Comparison.png / .pdf

Original file: Tables and Figures/R2_RMSE_MAE.py

Run:  python scripts/step09_plot_performance_vs_top_n.py
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd

import common
import config

parser = argparse.ArgumentParser()
parser.add_argument("--single-seed", action="store_true", help="plot the seed-42 table of step 6 instead of the 15-seed mean of step 6b")
parser.add_argument("--legacy-table", default=None, help="path of Tops_comparison_RF_transposed.xlsx")
args = parser.parse_args()


def extract_value(text):
    """First number in a string such as 'R2 = 0.6301 (95% CI: [...])'."""
    if pd.isna(text):
        return None
    match = re.search(r"[-+]?\d*\.\d+|\d+", str(text).split("=")[-1] if "=" in str(text) else str(text))
    return float(match.group()) if match else None


if args.legacy_table:
    df = pd.read_excel(args.legacy_table)
    df.columns = df.columns.str.strip()
    for c in ["R2", "RMSE", "MAE"]:
        df[c] = df[c].apply(extract_value)
    df = df.rename(columns={"Top of VIs": "Top_N"})
elif args.single_seed:
    df = pd.read_csv(config.RESULTS / "step06_top_n" / "Tops_comparison_RF.csv")
else:
    df = pd.read_csv(config.RESULTS / "step06_top_n" / "Tops_comparison_RF_15seeds.csv")
    df = df.rename(columns={"R2_mean": "R2", "RMSE_mean": "RMSE", "MAE_mean": "MAE"})

out = config.out_dir("step09_performance_plot")
common.set_publication_style()
plt.rcParams["font.size"] = 12
COLOR_R2, COLOR_RMSE, COLOR_MAE = "#0072B2", "#D55E00", "#009E73"  # Okabe-Ito

has_sd = "R2_sd" in df.columns   # 15-seed table: show mean +/- SD over seeds
fig, (axa, axb) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.08})
if has_sd:
    axa.errorbar(df["Top_N"], df["R2"], yerr=df["R2_sd"], color=COLOR_R2, marker="o", markersize=6, linewidth=2,
                 capsize=3, elinewidth=1.2, label="mean R² ± SD (15 seeds)")
else:
    axa.plot(df["Top_N"], df["R2"], color=COLOR_R2, marker="o", markersize=6, linewidth=2, label="R²")
axa.set_ylabel("R²", fontsize=13, fontweight="bold")
axa.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)
ytop = (df["R2"] + (df["R2_sd"] if has_sd else 0)).max()
ybot = (df["R2"] - (df["R2_sd"] if has_sd else 0)).min()
axa.set_ylim(ybot - 0.045, ytop + 0.03)
for n in (2, 3, 18):                     # label the top-2, top-3 and all-18 points next to the marker
    if n in set(df["Top_N"]):
        row = df[df["Top_N"] == n].iloc[0]
        axa.annotate(f"{row['R2']:.3f}", (n, row["R2"]), textcoords="offset points", xytext={2: (0, -30), 3: (10, 8)}.get(n, (9, 4)),
                     ha=("center" if n == 2 else "left"), color=COLOR_R2, fontsize=10)
axa.legend(loc="upper right", frameon=False, fontsize=10)
axb.plot(df["Top_N"], df["RMSE"], color=COLOR_RMSE, marker="s", markersize=5, linewidth=2, label="RMSE")
axb.plot(df["Top_N"], df["MAE"], color=COLOR_MAE, marker="^", markersize=5, linewidth=2, label="MAE")
axb.set_ylabel("RMSE / MAE", fontsize=13, fontweight="bold")
axb.set_xlabel("Number of vegetation indices (top N)", fontsize=13, fontweight="bold")
axb.set_xticks(list(df["Top_N"]))
axb.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)
axb.legend(loc="upper left", frameon=False, fontsize=10, ncol=2)
lo, hi = min(df["MAE"].min(), df["RMSE"].min()), max(df["MAE"].max(), df["RMSE"].max())
axb.set_ylim(lo - 0.002, hi + 0.0035)
plt.savefig(out / "Performance_Comparison.png", dpi=600, bbox_inches="tight")
plt.savefig(out / "Performance_Comparison.pdf", bbox_inches="tight")
plt.close()
print(f"Figure written to {out}")
