"""Generate the two report figures from outputs/predictions.csv:

  outputs/figures/scatter_plots.png   (4-panel pred-vs-true scatter)
  outputs/figures/timeseries_plot.png (4-panel time series at one cell)

Run: python scripts/generate_plots.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDS_CSV    = PROJECT_ROOT / "outputs" / "predictions.csv"
SPLITS_NPZ   = PROJECT_ROOT / "data" / "processed" / "splits.npz"
FIG_DIR      = PROJECT_ROOT / "outputs" / "figures"
SCATTER_OUT  = FIG_DIR / "scatter_plots.png"
TS_OUT       = FIG_DIR / "timeseries_plot.png"

# Hard-coded R² values from the final evaluation (4-panel reporting).
R2_RAIN     = 0.183
R2_WSPD     = 0.281
R2_PRES     = 0.888
R2_WDIR     = 0.295   # circular R²

SCATTER_SEED = 42
SCATTER_N    = 10_000


def plot_scatter(df: pd.DataFrame) -> None:
    rng = np.random.default_rng(SCATTER_SEED)
    idx = rng.choice(len(df), size=min(SCATTER_N, len(df)), replace=False)
    sub = df.iloc[idx]

    panels = [
        ("Rain (kg/m²/s)",       "rain_true",       "rain_pred",       R2_RAIN),
        ("Wind speed (m/s)",     "wind_speed_true", "wind_speed_pred", R2_WSPD),
        ("Pressure (Pa)",        "pressure_true",   "pressure_pred",   R2_PRES),
        ("Wind direction (deg)", "wind_dir_true",   "wind_dir_pred",   R2_WDIR),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (title, tcol, pcol, r2) in zip(axes.flat, panels):
        x = sub[tcol].to_numpy()
        y = sub[pcol].to_numpy()
        ax.scatter(x, y, s=3, alpha=0.3, color="steelblue", linewidths=0)
        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], color="red", linestyle="--",
                linewidth=1.2, label="y = x")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("True"); ax.set_ylabel("Predicted")
        ax.set_title(f"{title} (R² = {r2:.3f})")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)

    fig.suptitle(f"Predicted vs True — Test Set (N = {len(df):,})",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(SCATTER_OUT, dpi=140)
    plt.close(fig)


def pick_best_cell(meta: np.ndarray, min_dates: int = 30) -> tuple[float, float, np.ndarray]:
    """Return (lat0, lon0, mask) for the cell with the most unique target_dates,
    with at least `min_dates`. Falls back to the cell with the most rows if
    no cell meets the minimum (shouldn't happen in our test set)."""
    df = pd.DataFrame({
        "lat":  meta["latitude"],
        "lon":  meta["longitude"],
        "date": meta["target_date"],
    })
    by_cell = (
        df.groupby(["lat", "lon"])["date"]
          .nunique()
          .reset_index(name="n_dates")
          .sort_values("n_dates", ascending=False)
    )
    qualified = by_cell[by_cell["n_dates"] >= min_dates]
    if len(qualified) == 0:
        chosen = by_cell.iloc[0]
        print(f"  WARNING: no cell has >= {min_dates} dates, falling back to "
              f"max ({chosen['n_dates']}).")
    else:
        chosen = qualified.iloc[0]
    lat0, lon0 = float(chosen["lat"]), float(chosen["lon"])
    mask = (meta["latitude"] == np.float32(lat0)) & (meta["longitude"] == np.float32(lon0))
    return lat0, lon0, mask


def plot_timeseries(df: pd.DataFrame) -> tuple[float, float, int]:
    splits = np.load(SPLITS_NPZ, allow_pickle=False)
    meta_test = splits["meta_test"]
    assert len(meta_test) == len(df), \
        f"meta_test ({len(meta_test)}) vs predictions ({len(df)}) length mismatch"

    lat0, lon0, mask = pick_best_cell(meta_test, min_dates=30)
    sub_meta = meta_test[mask]
    sub_pred = df.iloc[np.where(mask)[0]].copy()
    sub_pred["date"] = pd.to_datetime(sub_meta["target_date"].astype("datetime64[D]"))
    sub_pred = sub_pred.sort_values("date").reset_index(drop=True)
    n_dates = int(sub_pred["date"].nunique())

    panels = [
        ("Rain (kg/m²/s)",       "rain_true",       "rain_pred"),
        ("Wind speed (m/s)",     "wind_speed_true", "wind_speed_pred"),
        ("Pressure (Pa)",        "pressure_true",   "pressure_pred"),
        ("Wind direction (deg)", "wind_dir_true",   "wind_dir_pred"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (label, tcol, pcol) in zip(axes.flat, panels):
        ax.plot(sub_pred["date"], sub_pred[tcol],
                color="tab:blue", linewidth=1.2, label="True")
        ax.plot(sub_pred["date"], sub_pred[pcol],
                color="tab:orange", linestyle="--", linewidth=1.2,
                label="Predicted 7-day forecast")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=9)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        for tk in ax.get_xticklabels():
            tk.set_rotation(0); tk.set_ha("center")

    fig.suptitle(
        f"7-day Forecast vs Truth — lat={lat0:.1f}°, lon={lon0:.1f}° "
        f"(N = {n_dates} test dates)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(TS_OUT, dpi=140)
    plt.close(fig)
    return lat0, lon0, n_dates


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PREDS_CSV)
    print(f"Loaded {PREDS_CSV.relative_to(PROJECT_ROOT)}: "
          f"{len(df):,} rows, cols={list(df.columns)}")

    print("\nGenerating scatter plot ...")
    plot_scatter(df)
    sc_kb = SCATTER_OUT.stat().st_size / 1024
    print(f"  saved → {SCATTER_OUT.relative_to(PROJECT_ROOT)}  ({sc_kb:.1f} KB)")

    print("\nGenerating time-series plot ...")
    lat0, lon0, n_dates = plot_timeseries(df)
    ts_kb = TS_OUT.stat().st_size / 1024
    print(f"  chosen cell:  lat={lat0:.2f}°, lon={lon0:.2f}°")
    print(f"  test dates:   {n_dates}")
    print(f"  saved → {TS_OUT.relative_to(PROJECT_ROOT)}  ({ts_kb:.1f} KB)")


if __name__ == "__main__":
    main()
