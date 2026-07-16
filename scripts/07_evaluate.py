"""Phase 7 — Final evaluation on the locked v1 model.

Produces:
  outputs/predictions.csv     — submission file (8 columns, original units)
  outputs/final_metrics.json  — comprehensive val + test metrics

The submission CSV per the coursework brief: 4 labels × 2 columns each =
  rain_true, rain_pred,
  wind_speed_true, wind_speed_pred,
  pressure_true, pressure_pred,
  wind_dir_true, wind_dir_pred         (degrees in [0, 360))

Run: python scripts/07_evaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.model import HurricaneMLP  # noqa: E402

PROCESSED       = PROJECT_ROOT / "data" / "processed"
OUTPUTS         = PROJECT_ROOT / "outputs"
SPLITS          = PROCESSED / "splits.npz"
FEATURES        = PROCESSED / "features.npz"
Y_SCALER_PATH   = PROCESSED / "y_scaler.pkl"
MODEL_PATH      = OUTPUTS / "model_best.pt"
HISTORY_PATH    = OUTPUTS / "training_history.json"
PREDICTIONS_CSV = OUTPUTS / "predictions.csv"
METRICS_JSON    = OUTPUTS / "final_metrics.json"

SPLIT_DATES = {
    "train": (np.datetime64("2023-01-12"), np.datetime64("2024-06-30")),
    "val":   (np.datetime64("2024-07-01"), np.datetime64("2024-12-31")),
    "test":  (np.datetime64("2025-01-01"), np.datetime64("2025-08-30")),
}
LABEL_NAMES = [
    "rain_mean", "wind_speed_mean", "pressure_mean",
    "wind_dir_sin_mean", "wind_dir_cos_mean",
]
PERSISTENCE_IDX = [8, 9, 10, 13, 14]
V1_HIDDEN  = (128, 64, 32)
V1_DROPOUT = 0.2

CSV_COLUMNS = [
    "rain_true", "rain_pred",
    "wind_speed_true", "wind_speed_pred",
    "pressure_true", "pressure_pred",
    "wind_dir_true", "wind_dir_pred",
]


def per_label_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    out = []
    for j in range(y_true.shape[1]):
        yt = y_true[:, j].astype(np.float64)
        yp = y_pred[:, j].astype(np.float64)
        err = yp - yt
        mse  = float((err ** 2).mean())
        rmse = float(np.sqrt(mse))
        mae  = float(np.abs(err).mean())
        out.append({"mse": mse, "rmse": rmse, "mae": mae})
    return out


def angular_error_degrees(sin_t, cos_t, sin_p, cos_p) -> dict:
    a_t = np.degrees(np.arctan2(sin_t, cos_t))
    a_p = np.degrees(np.arctan2(sin_p, cos_p))
    diff = np.abs((a_p - a_t + 180.0) % 360.0 - 180.0)
    return {
        "mae_deg":    float(diff.mean()),
        "rmse_deg":   float(np.sqrt((diff ** 2).mean())),
        "median_deg": float(np.median(diff)),
    }


def angle_in_0_360(sin_arr: np.ndarray, cos_arr: np.ndarray) -> np.ndarray:
    deg = np.degrees(np.arctan2(sin_arr, cos_arr))
    return (deg + 360.0) % 360.0


def predict_chunked(model, X_scaled: np.ndarray, device, chunk: int = 4096) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        t = torch.from_numpy(X_scaled.astype(np.float32, copy=False)).to(device)
        for i in range(0, t.size(0), chunk):
            chunks.append(model(t[i:i + chunk]).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Load splits ----
    print(f"\nLoading {SPLITS.relative_to(PROJECT_ROOT)} ...")
    splits = np.load(SPLITS, allow_pickle=False)
    X_val_s   = splits["X_val"]
    X_test_s  = splits["X_test"]
    meta_test = splits["meta_test"]
    print(f"  X_val_s ={X_val_s.shape}")
    print(f"  X_test_s={X_test_s.shape}")
    print(f"  test target_date: "
          f"{meta_test['target_date'].min()} -> {meta_test['target_date'].max()}")

    # ---- Load features for raw labels & persistence ----
    print(f"Loading {FEATURES.relative_to(PROJECT_ROOT)} ...")
    feat = np.load(FEATURES, allow_pickle=False)
    X_feat = feat["X"]
    y_feat = feat["y"]
    target_dates = feat["meta"]["target_date"]
    masks = {n: (target_dates >= lo) & (target_dates <= hi)
             for n, (lo, hi) in SPLIT_DATES.items()}

    assert int(masks["val"].sum())  == X_val_s.shape[0]
    assert int(masks["test"].sum()) == X_test_s.shape[0]

    # ---- Load model ----
    print(f"\nLoading model from {MODEL_PATH.relative_to(PROJECT_ROOT)} ...")
    model = HurricaneMLP(
        input_dim=36, output_dim=5,
        hidden_dims=V1_HIDDEN, dropout=V1_DROPOUT,
    ).to(device)
    state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  v1 architecture: input_dim=36, hidden_dims={V1_HIDDEN}, "
          f"dropout={V1_DROPOUT}, params={n_params:,}")

    # ---- Inference: val + test ----
    y_scaler = joblib.load(Y_SCALER_PATH)
    results: dict = {}
    test_preds_orig = None
    test_y_true = None
    for split, X_s in (("val", X_val_s), ("test", X_test_s)):
        m = masks[split]
        y_true = y_feat[m].astype(np.float64)
        y_persist = X_feat[m][:, PERSISTENCE_IDX].astype(np.float64)
        preds_scaled = predict_chunked(model, X_s, device)
        preds_orig   = y_scaler.inverse_transform(preds_scaled).astype(np.float64)

        results[split] = {
            "n": int(m.sum()),
            "mlp":         dict(zip(LABEL_NAMES, per_label_metrics(y_true, preds_orig))),
            "persistence": dict(zip(LABEL_NAMES, per_label_metrics(y_true, y_persist))),
            "angular_mlp": angular_error_degrees(
                y_true[:, 3], y_true[:, 4], preds_orig[:, 3], preds_orig[:, 4]),
            "angular_persistence": angular_error_degrees(
                y_true[:, 3], y_true[:, 4], y_persist[:, 3], y_persist[:, 4]),
        }
        if split == "test":
            test_preds_orig = preds_orig
            test_y_true = y_true

    # ---- Build submission CSV (test only, 8 columns) ----
    print("\nBuilding submission CSV ...")
    rain_true = test_y_true[:, 0]
    rain_pred = test_preds_orig[:, 0]
    wspd_true = test_y_true[:, 1]
    wspd_pred = test_preds_orig[:, 1]
    pres_true = test_y_true[:, 2]
    pres_pred = test_preds_orig[:, 2]
    wdir_true = angle_in_0_360(test_y_true[:, 3],     test_y_true[:, 4])
    wdir_pred = angle_in_0_360(test_preds_orig[:, 3], test_preds_orig[:, 4])

    df = pd.DataFrame({
        "rain_true":       rain_true,
        "rain_pred":       rain_pred,
        "wind_speed_true": wspd_true,
        "wind_speed_pred": wspd_pred,
        "pressure_true":   pres_true,
        "pressure_pred":   pres_pred,
        "wind_dir_true":   wdir_true,
        "wind_dir_pred":   wdir_pred,
    })

    # ---- Sanity checks ----
    assert len(df) == X_test_s.shape[0], f"row count mismatch ({len(df)})"
    assert list(df.columns) == CSV_COLUMNS, f"column order wrong: {list(df.columns)}"
    assert df.notna().all().all(),                       "NaN in CSV"
    assert np.isfinite(df.to_numpy()).all(),             "inf in CSV"
    assert (df["wind_dir_true"] >= 0).all() and (df["wind_dir_true"] < 360).all()
    assert (df["wind_dir_pred"] >= 0).all() and (df["wind_dir_pred"] < 360).all()

    df.to_csv(PREDICTIONS_CSV, index=False)
    csv_size = PREDICTIONS_CSV.stat().st_size
    print(f"  saved -> {PREDICTIONS_CSV.relative_to(PROJECT_ROOT)}  "
          f"({len(df):,} rows, {len(df.columns)} cols, {csv_size:,} bytes)")

    # ---- Metrics print ----
    test_r = results["test"]
    print("\n===== TEST METRICS (original units) =====")
    print(f"{'Label':<22} {'RMSE':>16} {'MAE':>16} {'Persist RMSE':>16}  {'Improvement':>12}")
    for name in LABEL_NAMES:
        m = test_r["mlp"][name]
        p = test_r["persistence"][name]
        improv_pct = (1 - m["rmse"] / p["rmse"]) * 100
        print(f"  {name:<20} {m['rmse']:>16.6g} {m['mae']:>16.6g} "
              f"{p['rmse']:>16.6g}  {improv_pct:>11.2f}%")

    am = test_r["angular_mlp"]
    ap = test_r["angular_persistence"]
    angular_improv = (1 - am["mae_deg"] / ap["mae_deg"]) * 100
    print("\nWind direction angular error (degrees):")
    print(f"  MLP        : MAE={am['mae_deg']:.3f}°  RMSE={am['rmse_deg']:.3f}°  median={am['median_deg']:.3f}°")
    print(f"  Persistence: MAE={ap['mae_deg']:.3f}°  RMSE={ap['rmse_deg']:.3f}°  median={ap['median_deg']:.3f}°")
    print(f"  Improvement vs persistence (MAE): {angular_improv:.2f}%")

    # Spot-check: first 3 rows.
    print("\nFirst 3 rows of predictions.csv:")
    print(df.head(3).to_string(index=False))
    # Range sanity (printed for human spot-check).
    print(f"\nRange sanity (test set predictions):")
    print(f"  rain_pred       min={df['rain_pred'].min():.3e}  max={df['rain_pred'].max():.3e}")
    print(f"  wind_speed_pred min={df['wind_speed_pred'].min():.3f}  max={df['wind_speed_pred'].max():.3f}")
    print(f"  pressure_pred   min={df['pressure_pred'].min():.1f}  max={df['pressure_pred'].max():.1f}")
    print(f"  wind_dir_pred   min={df['wind_dir_pred'].min():.2f}  max={df['wind_dir_pred'].max():.2f}")

    # ---- Build final_metrics.json ----
    history = json.loads(HISTORY_PATH.read_text())
    best_entry = min(history, key=lambda h: h["val_loss"])

    improvements_per_split = {
        split: {
            n: (1 - results[split]["mlp"][n]["rmse"] / results[split]["persistence"][n]["rmse"]) * 100
            for n in LABEL_NAMES
        }
        for split in ("val", "test")
    }
    test_mean_improv = float(np.mean(list(improvements_per_split["test"].values())))

    final = {
        "model": {
            "input_dim":    36,
            "output_dim":   5,
            "hidden_dims":  list(V1_HIDDEN),
            "dropout":      V1_DROPOUT,
            "total_params": int(n_params),
        },
        "training": {
            "best_epoch":           int(best_entry["epoch"]),
            "best_val_loss_scaled": float(best_entry["val_loss"]),
            "epochs_run":           len(history),
        },
        "splits": {
            "train_n": int(masks["train"].sum()),
            "val_n":   int(masks["val"].sum()),
            "test_n":  int(masks["test"].sum()),
        },
        "val":  results["val"],
        "test": results["test"],
        "improvement_over_persistence_pct": improvements_per_split,
        "test_mean_rmse_improvement_pct":   test_mean_improv,
    }
    METRICS_JSON.write_text(json.dumps(final, indent=2))
    print(f"\nSaved metrics -> {METRICS_JSON.relative_to(PROJECT_ROOT)}")

    # ---- Headline ----
    print("\n" + "=" * 78)
    print("===== SUBMISSION READY =====")
    print(f"predictions.csv: {len(df):,} rows, {csv_size:,} bytes  ✓")
    print("\nFinal test metrics (original units):")
    for name in LABEL_NAMES:
        m = test_r["mlp"][name]
        improv = (1 - m["rmse"] / test_r["persistence"][name]["rmse"]) * 100
        print(f"  {name:<22} RMSE={m['rmse']:>14.6g}  ({improv:+.1f}% vs persistence)")
    print(f"  wind_dir angular        MAE ={am['mae_deg']:.2f}°  ({angular_improv:+.1f}% vs persistence)")
    print(f"\nMean RMSE improvement over persistence: {test_mean_improv:.2f}%")


if __name__ == "__main__":
    main()
