"""STEP 3 - Pearson correlation of the 18 VIs with SPAD and correlation heat-maps.

Produces, for the three band-selection strategies (Modify 1, Modify 2, Best Index):
  * the correlation matrix heat-map of the 18 VIs and SPAD (lower triangle),
  * a table with the signed Pearson r of every VI with SPAD (manuscript Fig. 5 shows the three correlation matrices).

Input : data/processed/feature_table_{Modify1,Modify2,BestIndex}.xlsx
Output: results/step03_correlation/Correlation_Matrix_<set>.png
        results/step03_correlation/Correlation_VIs_SPAD.xlsx

Original files: Models_Modify 3/TuongQuan_M3.py, Regression/TuongQuan1.py and the heat-map
block of the Models_M*_2_them mo hinh.py scripts.

Run:  python scripts/step03_correlation_with_spad.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import common
import config

TITLES = {"Modify1": "Modify 1", "Modify2": "Modify 2", "BestIndex": "Best Index"}
out = config.out_dir("step03_correlation")
table = {}

for key, path in config.FEATURE_TABLES.items():
    df_numeric = common.read_feature_table(path)
    corr_matrix = df_numeric.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    plt.figure(figsize=(20, 16))
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, annot_kws={"size": 15}, cmap="coolwarm",
        fmt=".2f", linewidths=0.2, vmin=-1, vmax=1, center=0,
    )
    plt.title(f"Correlation Matrix of {TITLES[key]} VIs - SPAD", fontsize=20)
    plt.tick_params(axis="both", which="both", length=0)
    plt.xticks(fontsize=18, rotation=45, ha="right")
    plt.yticks(fontsize=18, rotation=0)
    plt.tight_layout()
    plt.savefig(out / f"Correlation_Matrix_{key}.png", dpi=300, bbox_inches="tight")
    plt.close()

    r = corr_matrix[config.FEATURE_TARGET].drop(config.FEATURE_TARGET)
    # Modify 1/2 columns are called n_NDVI1, n_NDVI2, ..., n_OSAVI -> strip prefix and suffix.
    r.index = [re.sub(r"^n_|[12]$", "", c) for c in r.index]
    table[TITLES[key]] = r

summary = pd.DataFrame(table)
summary = summary.loc[summary["Best Index"].abs().sort_values(ascending=False).index]
summary.index.name = "VIs"
summary.to_excel(out / "Correlation_VIs_SPAD.xlsx")
print("Signed Pearson r of each VI with SPAD value:")
print(summary.round(4).to_string())
