"""STEP 2 - Build the three normalised feature tables (Modify 1, Modify 2, Best Index) from the raw bands.

Every vegetation index (18 VIs) is computed from the reflectance bands with the formulas
and wavelengths of manuscript Table 4 (single source of truth: ../vi_spec.py), then

  1. min-max scaled to 0-1 over the samples, and
  2. oriented so that it is POSITIVELY correlated with SPAD: an index whose Pearson r with SPAD is
     negative is stored as (1 - scaled value).  (This is the rule found in the authors' original tables;
     every set is oriented separately, using the SPAD vector that is used for modelling.)

Target column "SPAD value" = SPAD / 100 (same convention as before).

Input : data/raw/hyperspectral_bands_SPAD.csv
        data/raw/spad_target_used_in_paper.csv     (SPAD/100 exactly as stored in the original tables)
Output: data/processed/feature_table_{Modify1,Modify2,BestIndex}.xlsx   (overwritten)
        results/step02_feature_tables/vi_definitions_used.csv        (bands, wavelengths, orientation)
        results/step02_feature_tables/off_grid_wavelengths.csv

Run:  python scripts/step02_build_feature_tables.py [--target shipped|raw]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
import vi_spec

parser = argparse.ArgumentParser()
parser.add_argument("--target", choices=["shipped", "raw"], default="shipped",
                    help="shipped = SPAD/100 as in the original tables (default); raw = SPAD column of the raw csv / 100")
args = parser.parse_args()

raw = pd.read_csv(config.RAW_DATA)
if args.target == "shipped":
    tgt = pd.read_csv(config.ROOT / "data" / "raw" / "spad_target_used_in_paper.csv")
    assert (tgt["NAME"].values == raw["NAME"].values).all(), "row order of target and bands differs"
    y = tgt["SPAD_value"].values
else:
    y = raw[config.RAW_TARGET].values / 100.0

out = config.out_dir("step02_feature_tables")
proc = config.ROOT / "data" / "processed"
defs = []

for set_name in ["Modify1", "Modify2", "BestIndex"]:
    vis = vi_spec.compute_vis(raw, set_name)
    table = {"SPAD value": y}
    for vi in vi_spec.VI_ORDER:
        v = np.asarray(vis[vi], dtype=float)
        assert np.all(np.isfinite(v)), (set_name, vi)
        scaled = (v - v.min()) / (v.max() - v.min())
        r = np.corrcoef(v, y)[0, 1]
        inverted = bool(r < 0)
        table[vi] = 1 - scaled if inverted else scaled
        defs.append({
            "feature_set": set_name, "VI": vi,
            "wavelengths_nm_Table4": ", ".join(str(w) for w in vi_spec.BANDS[set_name][vi]),
            "bands_used": ", ".join(f"Band{n}" for n in vi_spec.used_bands(set_name)[vi]),
            "band_centres_nm": ", ".join(f"{vi_spec.band_wavelength(n):.1f}" for n in vi_spec.used_bands(set_name)[vi]),
            "r_raw_with_SPAD": round(r, 4), "stored_as_1_minus_scaled": inverted,
        })
    pd.DataFrame(table).to_excel(proc / f"feature_table_{set_name}.xlsx", index=False)
    print(f"{set_name}: written; inverted VIs = "
          f"{[d['VI'] for d in defs if d['feature_set'] == set_name and d['stored_as_1_minus_scaled']]}")

pd.DataFrame(defs).to_csv(out / "vi_definitions_used.csv", index=False)
pd.DataFrame(vi_spec.off_grid_report(), columns=["set", "VI", "printed_nm", "band", "band_nm", "error_nm"]).to_csv(
    out / "off_grid_wavelengths.csv", index=False)
print("Saved", out / "vi_definitions_used.csv")
