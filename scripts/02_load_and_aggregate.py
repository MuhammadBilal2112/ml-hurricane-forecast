"""
Phase 2 — Load all 192 raw CSVs, aggregate to daily values, inner-join the
six variables on (latitude, longitude, date), drop NaN rows, and write a
single clean parquet at data/processed/daily.parquet.

Memory strategy: process one variable at a time, write a per-variable
intermediate parquet under data/processed/_intermediate/, free memory, then
re-read the six intermediates and progressively inner-join. Robust on a
16GB machine.

Wind direction handling:
  - Each 3-hour reading is in degrees (range [-180, 180]).
  - Convert to radians, take sin and cos.
  - Daily mean = nanmean of sin and nanmean of cos across the 8 readings.
  - Two output columns: wind_dir_sin_mean, wind_dir_cos_mean.
  - Rows where all 8 hours are NaN -> NaN means -> dropped after the join.

Run: python scripts/02_load_and_aggregate.py
"""

from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERMEDIATE_DIR = PROCESSED_DIR / "_intermediate"

WIND_DIR_FOLDER = "Wind_dir_p1000"

# Order matters only for merge-progression logging; the result is identical.
# Each entry: (folder name, output mean column(s))
VARIABLES: list[tuple[str, tuple[str, ...]]] = [
    ("Rainf_tavg",      ("rain_mean",)),
    ("Wind_f_inst",     ("wind_speed_mean",)),
    ("Psurf_f_inst",    ("pressure_mean",)),
    ("SWdown_f_tavg",   ("swdown_mean",)),
    ("LWdown_f_tavg",   ("lwdown_mean",)),
    ("Wind_dir_p1000",  ("wind_dir_sin_mean", "wind_dir_cos_mean")),
]
SCALAR_OUT_COL = {
    "Rainf_tavg":    "rain_mean",
    "Wind_f_inst":   "wind_speed_mean",
    "Psurf_f_inst":  "pressure_mean",
    "SWdown_f_tavg": "swdown_mean",
    "LWdown_f_tavg": "lwdown_mean",
}

YEARS = [2023, 2024, 2025]
MONTHS = list(range(1, 13))
HOUR_COLS = [f"data_hour_{h}" for h in (0, 3, 6, 9, 12, 15, 18, 21)]

READ_DTYPE: dict[str, str] = {c: "float32" for c in HOUR_COLS}
READ_DTYPE.update({
    "latitude": "float32",
    "longitude": "float32",
    "year": "int16",
    "month": "int8",
    "day": "int8",
})


def aggregate_monthly_csv(fpath: Path, folder: str) -> pd.DataFrame:
    """Read one monthly CSV and return [latitude, longitude, date, mean_col(s)]."""
    df = pd.read_csv(fpath, dtype=READ_DTYPE)

    date_col = pd.to_datetime(
        {
            "year":  df["year"].astype("int32"),
            "month": df["month"].astype("int32"),
            "day":   df["day"].astype("int32"),
        }
    )

    hour_block = df[HOUR_COLS].to_numpy()  # (N, 8) float32

    with warnings.catch_warnings():
        # nanmean of an all-NaN row emits a "Mean of empty slice" RuntimeWarning.
        warnings.filterwarnings("ignore", r"Mean of empty slice")

        if folder == WIND_DIR_FOLDER:
            rad = np.deg2rad(hour_block)
            sin_mean = np.nanmean(np.sin(rad), axis=1).astype("float32")
            cos_mean = np.nanmean(np.cos(rad), axis=1).astype("float32")
            out = pd.DataFrame({
                "latitude":  df["latitude"].to_numpy(),
                "longitude": df["longitude"].to_numpy(),
                "date":      date_col.to_numpy(),
                "wind_dir_sin_mean": sin_mean,
                "wind_dir_cos_mean": cos_mean,
            })
        else:
            mean = np.nanmean(hour_block, axis=1).astype("float32")
            out = pd.DataFrame({
                "latitude":  df["latitude"].to_numpy(),
                "longitude": df["longitude"].to_numpy(),
                "date":      date_col.to_numpy(),
                SCALAR_OUT_COL[folder]: mean,
            })

    del df, hour_block
    return out


def aggregate_one_variable(folder: str) -> pd.DataFrame:
    """Concatenate every monthly CSV for one variable into a single dataframe."""
    folder_path = RAW_DIR / folder
    files = [
        folder_path / f"{folder}_{y}_{m}.csv"
        for y in YEARS for m in MONTHS
        if (folder_path / f"{folder}_{y}_{m}.csv").exists()
    ]
    monthly = [
        aggregate_monthly_csv(fp, folder)
        for fp in tqdm(files, desc=f"  {folder:<15}", unit="file")
    ]
    df = pd.concat(monthly, ignore_index=True, copy=False)
    del monthly
    gc.collect()
    return df


def main() -> None:
    print(f"Project root: {PROJECT_ROOT}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

    # --- Phase 2a: per-variable aggregation -> intermediate parquets ---
    print("\n[1/3] Per-variable daily aggregation:")
    intermediate_paths: dict[str, Path] = {}
    for folder, mean_cols in VARIABLES:
        df_var = aggregate_one_variable(folder)
        cols = ["latitude", "longitude", "date", *mean_cols]
        df_var = df_var[cols]
        out_path = INTERMEDIATE_DIR / f"{folder}_daily.parquet"
        df_var.to_parquet(out_path, index=False, compression="snappy")
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"    {folder:<14} -> {out_path.name:<30}  rows={len(df_var):,}  ({size_mb:.1f} MB)")
        intermediate_paths[folder] = out_path
        del df_var
        gc.collect()

    # --- Phase 2b: progressive inner join ---
    print("\n[2/3] Inner-joining all 6 variables on (latitude, longitude, date):")
    join_keys = ["latitude", "longitude", "date"]

    df_join: pd.DataFrame | None = None
    for folder, _ in VARIABLES:
        df_v = pd.read_parquet(intermediate_paths[folder])
        if df_join is None:
            df_join = df_v
            print(f"    base   {folder:<14} rows={len(df_join):,}")
        else:
            before = len(df_join)
            df_join = df_join.merge(df_v, on=join_keys, how="inner", copy=False)
            print(f"    inner  {folder:<14} rows={len(df_join):,}  (was {before:,})")
        del df_v
        gc.collect()

    assert df_join is not None
    n_after_join = len(df_join)

    # Drop rows with any NaN (mostly from wind direction rows that were all-NaN).
    nan_mask = df_join.isna().any(axis=1)
    n_dropped = int(nan_mask.sum())
    df_clean = df_join.loc[~nan_mask].reset_index(drop=True)
    del df_join
    gc.collect()
    n_after_dropna = len(df_clean)

    pct_dropped = 100.0 * n_dropped / n_after_join if n_after_join else 0.0
    print(f"\n    Dropped {n_dropped:,} rows with any NaN  "
          f"({pct_dropped:.2f}% of joined rows)")

    # Sort for deterministic output ordering.
    df_clean = df_clean.sort_values(
        ["date", "latitude", "longitude"]
    ).reset_index(drop=True)

    # --- Phase 2c: write final parquet ---
    out_path = PROCESSED_DIR / "daily.parquet"
    df_clean.to_parquet(out_path, index=False, compression="snappy")
    file_size_mb = out_path.stat().st_size / (1024 * 1024)

    # --- Summary ---
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"Final parquet:        {out_path.relative_to(PROJECT_ROOT)}  ({file_size_mb:.1f} MB)")
    print(f"Total rows:           {n_after_dropna:,}")
    print(f"Date range:           {df_clean['date'].min().date()}  ->  {df_clean['date'].max().date()}")
    print(f"Unique dates:         {df_clean['date'].nunique():,}")
    n_cells = df_clean.groupby(['latitude', 'longitude'], sort=False).ngroups
    print(f"Unique (lat, lon):    {n_cells:,}")
    print(f"Latitude  range:      [{df_clean['latitude'].min():.1f}, {df_clean['latitude'].max():.1f}]  "
          f"({df_clean['latitude'].nunique()} unique)")
    print(f"Longitude range:      [{df_clean['longitude'].min():.1f}, {df_clean['longitude'].max():.1f}]  "
          f"({df_clean['longitude'].nunique()} unique)")
    print(f"Rows after join:      {n_after_join:,}")
    print(f"Rows dropped (NaN):   {n_dropped:,}  ({pct_dropped:.2f}% of joined)")
    print(f"\nPer-column stats (min / mean / max):")
    for col in df_clean.columns:
        if col in ("latitude", "longitude", "date"):
            continue
        s = df_clean[col]
        print(f"  {col:<22} {s.min():>14.6g}  {s.mean():>14.6g}  {s.max():>14.6g}")

    print("\nPhase 2 complete.")


if __name__ == "__main__":
    main()
