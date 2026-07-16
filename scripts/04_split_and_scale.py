"""
Phase 4 — Chronological train/val/test split + StandardScaler on TRAIN only.

Loads data/processed/features.npz, splits by meta["target_date"]:

  Train: 2023-01-12 -> 2024-06-30
  Val:   2024-07-01 -> 2024-12-31
  Test:  2025-01-01 -> 2025-08-30

Fits separate StandardScalers for features (X) and labels (y) on the TRAIN
slice only, applies them to val/test. Saves scaled splits to splits.npz
and the scalers to X_scaler.pkl / y_scaler.pkl.

Note on label scaling: the original spec said "do not scale labels at first".
We scale them upfront because the 4 raw labels span ~10 orders of magnitude
(rain ~1e-5 vs pressure ~1e5); without scaling, MSE would be dominated by
pressure. We will inverse-transform predictions back to original units for
evaluation and the predictions.csv file.

Run: python scripts/04_split_and_scale.py
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FEATURES = PROCESSED / "features.npz"
SPLITS   = PROCESSED / "splits.npz"
X_SCALER = PROCESSED / "X_scaler.pkl"
Y_SCALER = PROCESSED / "y_scaler.pkl"

SPLIT_DATES = {
    "train": (np.datetime64("2023-01-12"), np.datetime64("2024-06-30")),
    "val":   (np.datetime64("2024-07-01"), np.datetime64("2024-12-31")),
    "test":  (np.datetime64("2025-01-01"), np.datetime64("2025-08-30")),
}


def f64_mean_std(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean/std with float64 accumulation (precise on float32 inputs)."""
    return (
        a.mean(axis=0, dtype=np.float64),
        a.std(axis=0, dtype=np.float64),
    )


def main() -> None:
    t0 = time.time()
    print(f"Loading {FEATURES.relative_to(PROJECT_ROOT)} ...")
    npz = np.load(FEATURES, allow_pickle=False)
    X = npz["X"]
    y = npz["y"]
    meta = npz["meta"]
    feature_names = npz["feature_names"]
    label_names   = npz["label_names"]
    print(f"  X={X.shape} {X.dtype}, y={y.shape} {y.dtype}, meta N={meta.shape[0]:,}")

    target_dates = meta["target_date"]
    print(f"  overall target_date: {target_dates.min()} -> {target_dates.max()}")

    # ---- Step 1: chronological masks ----
    masks: dict[str, np.ndarray] = {
        name: (target_dates >= lo) & (target_dates <= hi)
        for name, (lo, hi) in SPLIT_DATES.items()
    }
    leftover = ~(masks["train"] | masks["val"] | masks["test"])
    print("\nSamples per split:")
    for k in ("train", "val", "test"):
        print(f"  {k:<5}: {int(masks[k].sum()):>9,}")
    print(f"  out-of-split (gap days): {int(leftover.sum())}")

    X_train = X[masks["train"]];  y_train = y[masks["train"]];  meta_train = meta[masks["train"]]
    X_val   = X[masks["val"]];    y_val   = y[masks["val"]];    meta_val   = meta[masks["val"]]
    X_test  = X[masks["test"]];   y_test  = y[masks["test"]];   meta_test  = meta[masks["test"]]

    # ---- Date-leakage check ----
    train_max = meta_train["target_date"].max()
    val_min   = meta_val["target_date"].min()
    val_max   = meta_val["target_date"].max()
    test_min  = meta_test["target_date"].min()
    print("\nDate-leakage check:")
    print(f"  max(train) = {train_max}")
    print(f"  min(val)   = {val_min}")
    print(f"  max(val)   = {val_max}")
    print(f"  min(test)  = {test_min}")
    assert train_max < val_min, "leakage: train overlaps val"
    assert val_max  < test_min, "leakage: val overlaps test"
    print("  OK: train < val < test, no overlap.")

    # ---- Step 2: feature scaler ----
    print("\nFitting feature StandardScaler on TRAIN only ...")
    X_scaler = StandardScaler()
    X_train_s = X_scaler.fit_transform(X_train).astype(np.float32, copy=False)
    X_val_s   = X_scaler.transform(X_val).astype(np.float32, copy=False)
    X_test_s  = X_scaler.transform(X_test).astype(np.float32, copy=False)

    # ---- Step 3: label scaler ----
    print("Fitting label StandardScaler on TRAIN only ...")
    y_scaler = StandardScaler()
    y_train_s = y_scaler.fit_transform(y_train).astype(np.float32, copy=False)
    y_val_s   = y_scaler.transform(y_val).astype(np.float32, copy=False)
    y_test_s  = y_scaler.transform(y_test).astype(np.float32, copy=False)

    # ---- Step 4: save ----
    print(f"\nSaving -> {SPLITS.relative_to(PROJECT_ROOT)}")
    np.savez(
        SPLITS,
        X_train=X_train_s, X_val=X_val_s, X_test=X_test_s,
        y_train=y_train_s, y_val=y_val_s, y_test=y_test_s,
        meta_train=meta_train, meta_val=meta_val, meta_test=meta_test,
        feature_names=feature_names, label_names=label_names,
    )
    joblib.dump(X_scaler, X_SCALER)
    joblib.dump(y_scaler, Y_SCALER)
    splits_size_mb = SPLITS.stat().st_size / (1024 * 1024)
    print(f"  splits.npz size: {splits_size_mb:.1f} MB")
    print(f"  scalers saved -> {X_SCALER.name}, {Y_SCALER.name}")

    # ---- Step 5: sanity checks ----
    print("\n" + "=" * 78)
    print("SANITY CHECKS")
    print("=" * 78)

    # NaN/inf in every saved array.
    print("\n[1] NaN/inf check on saved arrays:")
    for name, arr in [
        ("X_train", X_train_s), ("X_val", X_val_s), ("X_test", X_test_s),
        ("y_train", y_train_s), ("y_val", y_val_s), ("y_test", y_test_s),
    ]:
        n_bad = int((~np.isfinite(arr)).sum())
        print(f"  {name:<8} {arr.shape}  non-finite={n_bad}")
        assert n_bad == 0

    # First 5 X columns: mean/std across all 3 splits.
    print("\n[2] Scaled X feature columns 1..5 (mean / std), float64 accumulation:")
    print(f"  {'feature':<18}  {'TRAIN (target~0/1)':<22}  {'VAL':<22}  {'TEST':<22}")
    m_tr, s_tr = f64_mean_std(X_train_s)
    m_va, s_va = f64_mean_std(X_val_s)
    m_te, s_te = f64_mean_std(X_test_s)
    for j in range(5):
        nm = str(feature_names[j])
        print(f"  {nm:<18}  "
              f"{m_tr[j]:>+9.2e}/{s_tr[j]:>7.4f}   "
              f"{m_va[j]:>+9.2e}/{s_va[j]:>7.4f}   "
              f"{m_te[j]:>+9.2e}/{s_te[j]:>7.4f}")
    train_max_abs_mean = float(np.abs(m_tr).max())
    train_max_abs_std_dev = float(np.abs(s_tr - 1.0).max())
    print(f"\n  X_train across all 36 features:")
    print(f"    max |column mean|    = {train_max_abs_mean:.2e}  (expect ~0)")
    print(f"    max |column std - 1| = {train_max_abs_std_dev:.2e}  (expect ~0)")
    assert train_max_abs_mean    < 1e-3
    assert train_max_abs_std_dev < 1e-3

    val_max_abs_mean   = float(np.abs(m_va).max())
    test_max_abs_mean  = float(np.abs(m_te).max())
    print(f"  X_val   max |column mean|: {val_max_abs_mean:.4f}  (expect non-zero)")
    print(f"  X_test  max |column mean|: {test_max_abs_mean:.4f}  (expect non-zero)")

    # y_train mean/std per label
    print("\n[3] Scaled y_train per-label mean / std:")
    my_tr, sy_tr = f64_mean_std(y_train_s)
    for j, nm in enumerate(label_names):
        print(f"  {str(nm):<22}  mean={my_tr[j]:>+9.2e}  std={sy_tr[j]:>7.4f}")
    assert float(np.abs(my_tr).max())      < 1e-3
    assert float(np.abs(sy_tr - 1.0).max()) < 1e-3

    # Round-trip y inverse-transform on test[0]
    print("\n[4] Round-trip y inverse_transform on test[0]:")
    y0_scaled = y_test_s[:1]              # (1, 5) scaled
    y0_inv    = y_scaler.inverse_transform(y0_scaled)  # (1, 5) recovered
    y0_raw    = y_test[:1]                # (1, 5) raw before scaling
    print(f"  meta_test[0]: lat={meta_test['latitude'][0]}, "
          f"lon={meta_test['longitude'][0]}, "
          f"target_date={meta_test['target_date'][0]}")
    for j, nm in enumerate(label_names):
        print(f"  {str(nm):<22}  raw={y0_raw[0,j]:>14.6g}  "
              f"scaled={y0_scaled[0,j]:>+9.4f}  "
              f"inv={y0_inv[0,j]:>14.6g}")
    diff = float(np.abs(y0_inv - y0_raw).max())
    rel  = float(np.abs(y0_inv - y0_raw).max() /
                 (np.abs(y0_raw).max() + 1e-12))
    print(f"  max |inv - raw| absolute = {diff:.2e}")
    print(f"  max relative error       = {rel:.2e}")
    assert rel < 1e-4, f"inverse-transform mismatch (rel err {rel:.4e})"
    print("  OK: inverse_transform recovers raw labels.")

    # ---- Step 6: summary table ----
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    splits_data = [
        ("train", X_train_s, y_train_s, meta_train),
        ("val",   X_val_s,   y_val_s,   meta_val),
        ("test",  X_test_s,  y_test_s,  meta_test),
    ]
    for name, Xs, ys, ms in splits_data:
        m_x, s_x = f64_mean_std(Xs)
        m_y, s_y = f64_mean_std(ys)
        print(f"\n[{name}]  N = {len(Xs):,}")
        print(f"  target_date range:  {ms['target_date'].min()}  ->  {ms['target_date'].max()}")
        print(f"  X scaled  : mean(|col mean|)={np.abs(m_x).mean():.2e}, "
              f"mean(|col std-1|)={np.abs(s_x-1).mean():.2e}")
        print(f"  y scaled  : mean(|col mean|)={np.abs(m_y).mean():.2e}, "
              f"mean(|col std-1|)={np.abs(s_y-1).mean():.2e}")

    print(f"\nTotal samples (train+val+test): "
          f"{len(X_train_s) + len(X_val_s) + len(X_test_s):,}")
    print(f"Wall-clock time: {time.time() - t0:.1f} s")
    print("Phase 4 complete.")


if __name__ == "__main__":
    main()
