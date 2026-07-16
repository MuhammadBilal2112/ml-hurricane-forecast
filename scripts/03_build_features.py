"""
Phase 3 — Build feature matrix X and label matrix y from daily.parquet.

Each sample = (lat, lon, target_date) where the centre cell has rows on:
  target_date           (label source)
  target_date - 7       (anchor,     lag features)
  target_date - 8       (anchor - 1, lag features)
  target_date - 10      (anchor - 3, lag features)
  target_date - 14      (anchor - 7, lag features)

Implementation: for each lag offset L, create a date-shifted copy of
daily.parquet whose `date` is shifted forward by L days. A left-merge on
(lat, lon, date) pulls each lag's variable values onto the target row.
After 4 lag merges, drop any row with NaN in the lag columns to keep only
fully-valid samples.

Output: data/processed/features.npz with arrays:
  X             : (N, 36) float32
  y             : (N,  5) float32
  meta          : structured (latitude, longitude, target_date)
  feature_names : (36,) <U
  label_names   : ( 5,) <U

Run: python scripts/03_build_features.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DAILY = PROJECT_ROOT / "data" / "processed" / "daily.parquet"
OUT   = PROJECT_ROOT / "data" / "processed" / "features.npz"

LAGS = [7, 8, 10, 14]
ANCHOR_LAG = 7

# (parquet column name -> short prefix used in feature names)
BASE_VARS: list[tuple[str, str]] = [
    ("rain_mean",          "rain"),
    ("wind_speed_mean",    "wspd"),
    ("pressure_mean",      "pres"),
    ("swdown_mean",        "swd"),
    ("lwdown_mean",        "lwd"),
    ("wind_dir_sin_mean",  "wdsin"),
    ("wind_dir_cos_mean",  "wdcos"),
]
PARQUET_VAR_COLS = [c for c, _ in BASE_VARS]
SHORT_PREFIXES   = [s for _, s in BASE_VARS]

LABEL_COLS = [
    "rain_mean",
    "wind_speed_mean",
    "pressure_mean",
    "wind_dir_sin_mean",
    "wind_dir_cos_mean",
]


def main() -> None:
    t0 = time.time()
    print(f"Loading {DAILY.relative_to(PROJECT_ROOT)} ...")
    df = pd.read_parquet(DAILY)
    print(f"  {len(df):,} rows, columns={list(df.columns)}")

    # Sanity: keys must be unique.
    assert df.duplicated(subset=["latitude", "longitude", "date"]).sum() == 0, \
        "daily.parquet has duplicate (lat, lon, date) — aggregation bug"

    # df_target: every row is a candidate target_date.
    merged = df.copy()

    # Per-lag date-shifted left merges.
    print("Merging lag rows ...")
    for L in LAGS:
        rename_map = {col: f"{prefix}_lag{L}" for col, prefix in BASE_VARS}
        df_lag = df[["latitude", "longitude", "date", *PARQUET_VAR_COLS]].copy()
        df_lag["date"] = df_lag["date"] + pd.Timedelta(days=L)
        df_lag = df_lag.rename(columns=rename_map)
        merged = merged.merge(df_lag, on=["latitude", "longitude", "date"], how="left")
        n_complete = merged[list(rename_map.values())].notna().all(axis=1).sum()
        print(f"  lag-{L:>2}: merged cols added=7, "
              f"rows now have full lag-{L}: {n_complete:,}/{len(merged):,}")
        del df_lag

    # Drop incomplete samples.
    lag_cols = [f"{p}_lag{L}" for L in LAGS for p in SHORT_PREFIXES]
    n_before = len(merged)
    merged = merged.dropna(subset=lag_cols).reset_index(drop=True)
    n_after = len(merged)
    print(f"\nDropped {n_before - n_after:,} incomplete samples; kept {n_after:,}")

    # ---- Build X (36 features) ----
    print("Building X (N, 36) ...")
    target_dates = pd.to_datetime(merged["date"])
    anchor_dates = target_dates - pd.Timedelta(days=ANCHOR_LAG)

    lat_rad = np.deg2rad(merged["latitude"].to_numpy(dtype=np.float64))
    lon_rad = np.deg2rad(merged["longitude"].to_numpy(dtype=np.float64))
    loc_sin_lat = np.sin(lat_rad)
    loc_cos_lat = np.cos(lat_rad)
    loc_sin_lon = np.sin(lon_rad)
    loc_cos_lon = np.cos(lon_rad)

    doy   = anchor_dates.dt.dayofyear.to_numpy(dtype=np.float64)
    month = anchor_dates.dt.month.to_numpy(dtype=np.float64)
    time_sin_doy   = np.sin(2 * np.pi * doy / 365.25)
    time_cos_doy   = np.cos(2 * np.pi * doy / 365.25)
    time_sin_month = np.sin(2 * np.pi * month / 12.0)
    time_cos_month = np.cos(2 * np.pi * month / 12.0)

    feature_arrays: list[np.ndarray] = [
        loc_sin_lat, loc_cos_lat, loc_sin_lon, loc_cos_lon,
        time_sin_doy, time_cos_doy, time_sin_month, time_cos_month,
    ]
    feature_names: list[str] = [
        "loc_sin_lat", "loc_cos_lat", "loc_sin_lon", "loc_cos_lon",
        "time_sin_doy", "time_cos_doy", "time_sin_month", "time_cos_month",
    ]
    for L in LAGS:
        for prefix in SHORT_PREFIXES:
            col = f"{prefix}_lag{L}"
            feature_arrays.append(merged[col].to_numpy())
            feature_names.append(col)

    X = np.stack(feature_arrays, axis=1).astype(np.float32, copy=False)
    assert X.shape == (n_after, 36), f"unexpected X shape {X.shape}"
    assert len(feature_names) == 36

    # ---- Build y (5 labels) ----
    y = merged[LABEL_COLS].to_numpy(dtype=np.float32)
    assert y.shape == (n_after, 5), f"unexpected y shape {y.shape}"

    # ---- Build meta ----
    meta = np.empty(n_after, dtype=[
        ("latitude",    "float32"),
        ("longitude",   "float32"),
        ("target_date", "datetime64[D]"),
    ])
    meta["latitude"]    = merged["latitude"].to_numpy(dtype=np.float32)
    meta["longitude"]   = merged["longitude"].to_numpy(dtype=np.float32)
    meta["target_date"] = merged["date"].to_numpy().astype("datetime64[D]")

    # NaN/inf checks
    n_nan_X = int((~np.isfinite(X)).sum())
    n_nan_y = int((~np.isfinite(y)).sum())
    assert n_nan_X == 0, f"X has {n_nan_X} non-finite values"
    assert n_nan_y == 0, f"y has {n_nan_y} non-finite values"

    # ---- Save ----
    print(f"Saving -> {OUT.relative_to(PROJECT_ROOT)}")
    np.savez(
        OUT,
        X=X,
        y=y,
        meta=meta,
        feature_names=np.array(feature_names),
        label_names=np.array(LABEL_COLS),
    )
    file_size_mb = OUT.stat().st_size / (1024 * 1024)
    elapsed = time.time() - t0

    # ---- Summary ----
    print("\n" + "=" * 78)
    print("PHASE 3 SUMMARY")
    print("=" * 78)
    print(f"Final N:           {n_after:,}")
    print(f"X shape, dtype:    {X.shape}, {X.dtype}")
    print(f"y shape, dtype:    {y.shape}, {y.dtype}")
    print(f"meta shape, dtype: {meta.shape}, {meta.dtype}")
    print(f"NaN/inf in X:      {n_nan_X}")
    print(f"NaN/inf in y:      {n_nan_y}")
    print(f"File size:         {file_size_mb:.1f} MB")
    print(f"Wall-clock time:   {elapsed:.1f} s")

    print("\nPer-feature stats (min / mean / max):")
    for j, name in enumerate(feature_names):
        col = X[:, j]
        print(f"  {j+1:2d}. {name:<16} {col.min():>14.6g}  {col.mean():>14.6g}  {col.max():>14.6g}")

    print("\nPer-label stats (min / mean / max):")
    for j, name in enumerate(LABEL_COLS):
        col = y[:, j]
        print(f"  {j+1}. {name:<22} {col.min():>14.6g}  {col.mean():>14.6g}  {col.max():>14.6g}")

    # ---- First 3 samples (compact, grouped) ----
    print("\nFirst 3 samples (for spot-checking feature order):")
    for i in range(min(3, n_after)):
        lat = float(meta["latitude"][i])
        lon = float(meta["longitude"][i])
        td  = str(meta["target_date"][i])
        ad  = str((meta["target_date"][i] - np.timedelta64(7, "D")))
        print(f"\n  Sample #{i}: lat={lat}, lon={lon}, target_date={td}, anchor={ad}")
        # Slice X[i] into named groups using the column ranges we built.
        loc = X[i, 0:4]
        tim = X[i, 4:8]
        lag_blocks = {
            7:  X[i, 8:15],
            8:  X[i, 15:22],
            10: X[i, 22:29],
            14: X[i, 29:36],
        }
        print(f"    loc:   sin_lat={loc[0]:.6g}  cos_lat={loc[1]:.6g}  "
              f"sin_lon={loc[2]:.6g}  cos_lon={loc[3]:.6g}")
        print(f"    time:  sin_doy={tim[0]:.6g}  cos_doy={tim[1]:.6g}  "
              f"sin_month={tim[2]:.6g}  cos_month={tim[3]:.6g}")
        for L, block in lag_blocks.items():
            parts = "  ".join(f"{p}={v:.6g}" for p, v in zip(SHORT_PREFIXES, block))
            print(f"    lag{L:<2}: {parts}")
        ylabels = "  ".join(
            f"{n.replace('_mean','')}={y[i, k]:.6g}"
            for k, n in enumerate(LABEL_COLS)
        )
        print(f"    y:     {ylabels}")

    print("\nPhase 3 complete.")


if __name__ == "__main__":
    main()
