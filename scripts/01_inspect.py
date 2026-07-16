"""
Phase 1 — Dataset inspection.

Loads one sample CSV (2023 month 1) from each of the 6 variable folders
in data/raw/ and reports basic schema/shape/range info per the project spec.

Run: python scripts/01_inspect.py
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Folder name on disk -> canonical variable name (kept as a dict for symmetry
# with future scripts; folder name == variable name for all 6 variables).
VARIABLES = {
    "Rainf_tavg": "Rainf_tavg",
    "Wind_f_inst": "Wind_f_inst",
    "Psurf_f_inst": "Psurf_f_inst",
    "SWdown_f_tavg": "SWdown_f_tavg",
    "LWdown_f_tavg": "LWdown_f_tavg",
    "Wind_dir_p1000": "Wind_dir_p1000",
}

SAMPLE_YEAR = 2023
SAMPLE_MONTH = 1


def inspect_csv(folder_name: str, var_name: str) -> None:
    folder = RAW_DIR / folder_name
    fname = f"{var_name}_{SAMPLE_YEAR}_{SAMPLE_MONTH}.csv"
    fpath = folder / fname

    print("=" * 78)
    print(f"VARIABLE: {var_name}")
    print(f"  file:   {fpath.relative_to(PROJECT_ROOT)}")

    if not fpath.exists():
        print(f"  ERROR: file does not exist")
        return

    df = pd.read_csv(fpath)

    # Shape
    print(f"  shape:  {df.shape[0]:,} rows x {df.shape[1]} cols")

    # Columns and dtypes
    print("  columns / dtypes:")
    for col, dtype in df.dtypes.items():
        print(f"    {col:<18} {dtype}")

    # Nulls
    nulls = df.isna().sum()
    total_cells = len(df) * len(df.columns)
    total_nulls = int(nulls.sum())
    pct = 100.0 * total_nulls / total_cells if total_cells else 0.0
    print(f"  nulls (total): {total_nulls:,} / {total_cells:,} cells ({pct:.2f}%)")
    nonzero_nulls = nulls[nulls > 0]
    if len(nonzero_nulls) == 0:
        print("    (no columns with nulls)")
    else:
        for col, n in nonzero_nulls.items():
            col_pct = 100.0 * n / len(df)
            print(f"    {col:<18} {n:,} ({col_pct:.2f}%)")

    # Hour columns: min/max/mean
    hour_cols = [c for c in df.columns if c.startswith("data_hour_")]
    print(f"  data_hour_* stats (min / mean / max):")
    for c in hour_cols:
        s = df[c]
        print(f"    {c:<14} {s.min():>14.6g}  {s.mean():>14.6g}  {s.max():>14.6g}")

    # Latitude
    lats = df["latitude"].unique()
    lats_sorted = sorted(lats)
    print(f"  latitude:  {len(lats)} unique, range [{lats_sorted[0]}, {lats_sorted[-1]}]")

    # Longitude
    lons = df["longitude"].unique()
    lons_sorted = sorted(lons)
    print(f"  longitude: {len(lons)} unique, range [{lons_sorted[0]}, {lons_sorted[-1]}]")

    # Days covered
    days = sorted(df["day"].unique().tolist())
    months = sorted(df["month"].unique().tolist())
    years = sorted(df["year"].unique().tolist())
    print(f"  years in file:  {years}")
    print(f"  months in file: {months}")
    print(f"  days covered:   {len(days)} unique, [{days[0]} .. {days[-1]}]")

    print()


def main() -> None:
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Raw data dir: {RAW_DIR}")
    print(f"Sampling: year={SAMPLE_YEAR}, month={SAMPLE_MONTH}")
    print()

    for folder_name, var_name in VARIABLES.items():
        inspect_csv(folder_name, var_name)

    print("=" * 78)
    print("Phase 1 inspection complete.")


if __name__ == "__main__":
    main()
