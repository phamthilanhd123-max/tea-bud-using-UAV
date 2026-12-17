"""STEP 1 - Exhaustive band search for each vegetation index ("Best Index" strategy).

For every index, all admissible band combinations (see the spectral regions below) are
evaluated and the combination with the largest absolute Pearson correlation with the
measured SPAD value is reported.

Paper: Section "Optimal band selection", Table 4 (Best Index columns).
Input : data/raw/hyperspectral_bands_SPAD.csv
Output: results/step01_band_search/best_bands_per_index.csv
        results/step01_band_search/all_candidate_combinations.csv.gz

Original file: Regression/BestIndex.py (search part).

Run:  python scripts/step01_select_optimal_bands.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config

df = pd.read_csv(config.RAW_DATA)
target = df[config.RAW_TARGET]

# Spectral regions as 1-based band numbers (wavelength = 400 + (n - 1) * 4.959 nm).
# Same limits as Figs. 3 and 4 (step08) and Table 3: blue 400-499.2, green 504.1-598.3, red 603.3-697.5,
# red edge 702.5-766.9, NIR 771.9-1000 nm.
blue_list = [f"Band{i}" for i in range(1, 22)]
green_list = [f"Band{i}" for i in range(22, 42)]
red_list = [f"Band{i}" for i in range(42, 62)]
re_list = [f"Band{i}" for i in range(62, 76)]
nir_list = [f"Band{i}" for i in range(76, 123)]

all_results = []


def add(vi, b1, b2, b3, b4, series):
    all_results.append({"Type": vi, "B1": b1, "B2": b2, "B3": b3, "B4": b4, "R": target.corr(series)})


# ---- two-band indices (NIR with Red / Red edge / Green) --------------------------------
for nir in nir_list:
    for red in red_list:
        add("NDVI", nir, red, None, None, (df[nir] - df[red]) / (df[nir] + df[red]))
        add("RVI", nir, red, None, None, df[red] / df[nir])
        add("SR", nir, red, None, None, df[nir] / df[red])
        add("OSAVI", nir, red, None, None, 1.16 * (df[nir] - df[red]) / (df[nir] + df[red] + 0.16))
        add("RDVI", nir, red, None, None,
            ((df[nir] - df[red]) / (df[nir] + df[red]) * (df[nir] - df[red])) ** 0.5)
        add("SAVI", nir, red, None, None, (df[nir] - df[red]) / (df[nir] + df[red] + 0.5))
    for re in re_list:
        add("NDRE", nir, re, None, None, (df[nir] - df[re]) / (df[nir] + df[re] + 1e-8))
        add("CIre", nir, re, None, None, (df[nir] / (df[re] + 1e-8)) - 1)
        add("DVI", nir, re, None, None, df[nir] - df[re])
    for green in green_list:
        add("GNDVI", nir, green, None, None, (df[nir] - df[green]) / (df[nir] + df[green] + 1e-8))
        add("CIg", nir, green, None, None, (df[nir] / (df[green] + 1e-8)) - 1)
        add("DVIGRED", nir, green, None, None, df[nir] - df[green])

# ---- visible-band indices (Green, Red, Blue) -------------------------------------------
for red in red_list:
    for green in green_list:
        add("GMR", green, red, None, None, df[green] - df[red])
        for blue in blue_list:
            add("EXG", green, red, blue, None, 2 * df[green] - df[red] - df[blue])
            add("VDVI", green, red, blue, None,
                (2 * df[green] - (df[red] + df[blue])) / (2 * df[green] + (df[red] + df[blue])))

# ---- three-band indices (NIR, Red edge, Red) -------------------------------------------
for nir in nir_list:
    for re in re_list:
        for red in red_list:
            add("Tea_SPAD", nir, re, red, None, (df[nir] - df[re]) / (df[re] + df[red] + 1e-8))
            add("MTCI", nir, re, red, None, (df[nir] - df[re]) / (df[re] - df[red] + 1e-8))

# ---- EVI (standard three-band form, reflectance 0-1; Huete et al. 2002) -----------------
# NIR x Red x Blue; the stored reflectance is 0-100, so it is divided by 100 first (as in vi_spec.py).
for nir in nir_list:
    for red in red_list:
        for blue in blue_list:
            n_, r_, b_ = df[nir] / 100.0, df[red] / 100.0, df[blue] / 100.0
            add("EVI", nir, red, blue, None, 2.5 * (n_ - r_) / (n_ + 6.0 * r_ - 7.5 * b_ + 1.0))

# ---- MCARI ------------------------------------------------------------------------------
for re in re_list:
    for red in red_list:
        for green in green_list:
            mcari = ((df[re] - df[red]) - 0.2 * (df[re] - df[green])) * (df[re] / df[red])
            add("MCARI", re, red, green, None, mcari)

# ---- best combination per index ---------------------------------------------------------
df_results = pd.DataFrame(all_results)
df_results["Abs_R"] = df_results["R"].abs()
best = df_results.sort_values("Abs_R", ascending=False).drop_duplicates("Type")

out = config.out_dir("step01_band_search")
best.to_csv(out / "best_bands_per_index.csv", index=False)
df_results.to_csv(out / "all_candidate_combinations.csv.gz", index=False)

print("--- BEST BAND COMBINATION PER INDEX (max |r| with SPAD) ---")
print(best[["Type", "B1", "B2", "B3", "B4", "R"]].to_string(index=False))
print(f"\nSaved to {out}")
