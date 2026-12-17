"""STEP 8 - Spectral profiles and correlation spectra per spectral region.

For each region (blue, green, red, red edge, NIR) draws
  (a) the mean (or median) spectrum of the 39 canopy samples  -> manuscript Fig. 3, and
  (b) the Pearson correlation between each band and SPAD       -> manuscript Fig. 4.

Input : data/raw/hyperspectral_bands_SPAD.csv
Output: results/step08_spectra/spectrum_<region>.png, correlation_spectrum_<region>.png,
        correlation_spectrum_all_bands.csv

Original files: Bieudo.py, Bieudo (1).py, Regression/Bieudo1.py (the same script edited by hand
for one region at a time; merged and parameterised here).

Run:  python scripts/step08_plot_spectra_and_correlation.py [--region all|blue|green|red|rededge|nir] [--stat mean|median]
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

# Index ranges as in the original plotting scripts: band number = index + 1.
# Same limits as step 1 and Table 3 (NIR = Band76-122, Blue = Band1-21).
REGIONS = {
    "blue": range(0, 21),
    "green": range(21, 41),
    "red": range(41, 61),
    "rededge": range(61, 75),
    "nir": range(75, 122),
}
LABELS = {"blue": "Blue", "green": "Green", "red": "Red", "rededge": "Red edge", "nir": "NIR"}

parser = argparse.ArgumentParser()
parser.add_argument("--region", default="all", choices=["all"] + list(REGIONS))
parser.add_argument("--stat", default="median", choices=["mean", "median"])
args = parser.parse_args()

df = pd.read_csv(config.RAW_DATA)
out = config.out_dir("step08_spectra")
common.set_publication_style()
all_wavelengths = np.linspace(config.WL_START, config.WL_END, config.N_BANDS)

# correlation of every band with SPAD (one table for all bands)
corr_all = pd.DataFrame({
    "band": [f"Band{i + 1}" for i in range(config.N_BANDS)],
    "wavelength_nm": all_wavelengths,
    "pearson_r_with_SPAD": [df[config.RAW_TARGET].corr(df[f"Band{i + 1}"]) for i in range(config.N_BANDS)],
})
corr_all.to_csv(out / "correlation_spectrum_all_bands.csv", index=False)

for region in (REGIONS if args.region == "all" else [args.region]):
    idx = list(REGIONS[region])
    bands = [f"Band{i + 1}" for i in idx]
    wl = all_wavelengths[idx]
    r = corr_all.loc[idx, "pearson_r_with_SPAD"].values
    spectrum = getattr(df[bands], args.stat)()

    size = (14, 5) if region == "nir" else (7, 5)   # NIR has 47 bands: wide panel as in Figs. 3 and 4
    fig, ax = plt.subplots(figsize=size)
    ax.plot(wl, r, color="#c0392b", lw=2.5)
    ax.set_title(f"Correlation spectrum: {LABELS[region]} - SPAD", fontweight="bold", fontsize=14)
    ax.set_xlabel("Wavelength (nm)", fontsize=14)
    ax.set_ylabel("Pearson correlation coefficient (r)", fontsize=14)
    ax.grid(True, ls=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out / f"correlation_spectrum_{region}.png", dpi=300)
    plt.close()

    # TODO-AUTHOR: the original scripts label this axis "Digital Number" in some files and
    # "Reflectance" in others; the stored values are between 2 and 99. State the unit.
    fig, ax = plt.subplots(figsize=size)
    ax.plot(wl, spectrum.values, marker="D", ms=5, color="#16a085")
    ax.set_title(f"{LABELS[region]}: {wl[0]:.1f}-{wl[-1]:.1f} nm", fontweight="bold", fontsize=14)
    ax.set_xlabel("Wavelength (nm)", fontsize=14)
    ax.set_ylabel(f"{args.stat.capitalize()} spectral value", fontsize=14)
    ax.grid(True, ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out / f"spectrum_{region}.png", dpi=300)
    plt.close()
    print(f"{LABELS[region]:9s} Band{idx[0] + 1}-Band{idx[-1] + 1}  max|r| = {np.abs(r).max():.3f}")

print(f"Figures written to {out}")
