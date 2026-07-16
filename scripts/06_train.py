"""Phase 5/6 — Train HurricaneMLP v2 with cosine LR + circle penalty,
then automatically compare against v1 + persistence and promote if v2 wins.

Outputs land at v2-tagged paths so v1 artifacts are preserved.

Run: python scripts/06_train.py
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.model import HurricaneMLP  # noqa: E402

PROCESSED       = PROJECT_ROOT / "data" / "processed"
OUTPUTS         = PROJECT_ROOT / "outputs"
FIG_DIR         = OUTPUTS / "figures"
SPLITS          = PROCESSED / "splits.npz"
FEATURES        = PROCESSED / "features.npz"
Y_SCALER_PATH   = PROCESSED / "y_scaler.pkl"

RUN_TAG         = "_v2"
MODEL_PATH      = OUTPUTS / f"model_best{RUN_TAG}.pt"
HISTORY_PATH    = OUTPUTS / f"training_history{RUN_TAG}.json"
CURVES_PATH     = FIG_DIR / f"training_curves{RUN_TAG}.png"
COMPARISON_JSON = OUTPUTS / f"baseline_comparison{RUN_TAG}.json"
V1_MODEL_PATH   = OUTPUTS / "model_v1_baseline.pt"
PROMOTED_PATH   = OUTPUTS / "model_best.pt"

SEED                = 42
BATCH_TRAIN         = 1024
BATCH_VAL           = 4096
LR                  = 5e-4
WEIGHT_DECAY        = 5e-4
MAX_EPOCHS          = 60
EARLY_STOP_PATIENCE = 15
T_MAX               = 50
ETA_MIN             = 1e-6
LAM_CIRCLE          = 0.05

SPLIT_DATES = {
    "train": (np.datetime64("2023-01-12"), np.datetime64("2024-06-30")),
    "val":   (np.datetime64("2024-07-01"), np.datetime64("2024-12-31")),
    "test":  (np.datetime64("2025-01-01"), np.datetime64("2025-08-30")),
}
LABEL_NAMES = [
    "rain_mean", "wind_speed_mean", "pressure_mean",
    "wind_dir_sin_mean", "wind_dir_cos_mean",
]
PERSISTENCE_IDX = [8, 9, 10, 13, 14]   # rain_lag7, wspd_lag7, pres_lag7, wdsin_lag7, wdcos_lag7
V1_HIDDEN = (128, 64, 32)
V1_DROPOUT = 0.2


# ---------------- helpers ----------------
def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_hybrid_loss(y_mean_sincos: torch.Tensor, y_std_sincos: torch.Tensor, lam: float):
    """Return loss(pred, true) -> (total, mse_part, circle_part).

    Circle penalty applied in ORIGINAL units (after inverse-scaling sin/cos).
    """
    def loss_fn(pred: torch.Tensor, true: torch.Tensor):
        mse = ((pred - true) ** 2).mean()
        sincos_orig = pred[:, 3:5] * y_std_sincos + y_mean_sincos
        norm_sq = (sincos_orig ** 2).sum(dim=1)
        circle_pen = ((norm_sq - 1.0) ** 2).mean()
        total = mse + lam * circle_pen
        return total, mse.detach(), circle_pen.detach()
    return loss_fn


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
    angle_t = np.degrees(np.arctan2(sin_t, cos_t))
    angle_p = np.degrees(np.arctan2(sin_p, cos_p))
    diff = np.abs((angle_p - angle_t + 180.0) % 360.0 - 180.0)
    return {
        "mae_deg":    float(diff.mean()),
        "rmse_deg":   float(np.sqrt((diff ** 2).mean())),
        "median_deg": float(np.median(diff)),
    }


def predict_orig_units(model: nn.Module, X_scaled: np.ndarray, y_scaler, device) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        t = torch.from_numpy(X_scaled).to(torch.float32).to(device)
        for i in range(0, t.size(0), 4096):
            chunks.append(model(t[i:i + 4096]).cpu().numpy())
    preds_scaled = np.concatenate(chunks, axis=0)
    return y_scaler.inverse_transform(preds_scaled).astype(np.float64)


def scaled_val_rmse(model: nn.Module, X_val_s: np.ndarray, y_val_s: np.ndarray, device) -> tuple[np.ndarray, float]:
    model.eval()
    chunks = []
    with torch.no_grad():
        t = torch.from_numpy(X_val_s).to(torch.float32).to(device)
        for i in range(0, t.size(0), 4096):
            chunks.append(model(t[i:i + 4096]).cpu().numpy())
    preds = np.concatenate(chunks, axis=0)
    rmse_per = np.sqrt(((preds - y_val_s) ** 2).mean(axis=0))
    return rmse_per, float(rmse_per.mean())


# ---------------- main ----------------
def main() -> None:
    set_seeds(SEED)
    device = pick_device()
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading {SPLITS.relative_to(PROJECT_ROOT)} ...")
    npz = np.load(SPLITS, allow_pickle=False)
    X_train = torch.from_numpy(npz["X_train"]).to(torch.float32)
    y_train = torch.from_numpy(npz["y_train"]).to(torch.float32)
    X_val   = torch.from_numpy(npz["X_val"]).to(torch.float32)
    y_val   = torch.from_numpy(npz["y_val"]).to(torch.float32)
    X_val_np  = npz["X_val"]
    X_test_np = npz["X_test"]
    y_val_np  = npz["y_val"]
    label_names = [str(n) for n in npz["label_names"]]
    print(f"  X_train={tuple(X_train.shape)}  y_train={tuple(y_train.shape)}")
    print(f"  X_val=  {tuple(X_val.shape)}    y_val=  {tuple(y_val.shape)}")

    # y scaler for circle penalty + inverse-transform later.
    y_scaler = joblib.load(Y_SCALER_PATH)
    y_mean_sincos = torch.tensor(
        y_scaler.mean_[3:5], device=device, dtype=torch.float32
    )
    y_std_sincos = torch.tensor(
        y_scaler.scale_[3:5], device=device, dtype=torch.float32
    )
    print(f"  y_scaler sin/cos means: {y_scaler.mean_[3:5]}  scales: {y_scaler.scale_[3:5]}")

    g = torch.Generator(); g.manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_TRAIN, shuffle=True, generator=g, num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=BATCH_VAL, shuffle=False, num_workers=0,
    )

    # ---------- v2 model ----------
    model = HurricaneMLP(input_dim=36, output_dim=5).to(device)
    print("\n" + repr(model))

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=T_MAX, eta_min=ETA_MIN)
    loss_fn = make_hybrid_loss(y_mean_sincos, y_std_sincos, LAM_CIRCLE)

    print(f"\nTraining v2: max_epochs={MAX_EPOCHS}, early_stop_patience={EARLY_STOP_PATIENCE}, "
          f"weight_decay={WEIGHT_DECAY}, cosine T_max={T_MAX} eta_min={ETA_MIN}, "
          f"lam_circle={LAM_CIRCLE}")
    print("-" * 78)

    best_val_total = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history: list[dict] = []
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        # ---- train ----
        model.train()
        sums = {"total": 0.0, "mse": 0.0, "circle": 0.0, "n": 0}
        for xb, yb in tqdm(train_loader, desc=f"E{epoch:>2} train", leave=False, mininterval=1.0):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            total, mse_part, circle_part = loss_fn(pred, yb)
            total.backward()
            optimizer.step()
            bs = xb.size(0)
            sums["total"]  += float(total.detach()) * bs
            sums["mse"]    += float(mse_part)       * bs
            sums["circle"] += float(circle_part)    * bs
            sums["n"]      += bs
        train_total  = sums["total"]  / sums["n"]
        train_mse    = sums["mse"]    / sums["n"]
        train_circle = sums["circle"] / sums["n"]

        # ---- val ----
        model.eval()
        vsum = {"total": 0.0, "mse": 0.0, "circle": 0.0, "n": 0}
        sse_per_out = torch.zeros(5, device=device)
        with torch.no_grad():
            for xb, yb in tqdm(val_loader, desc=f"E{epoch:>2} val  ", leave=False, mininterval=1.0):
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                pred = model(xb)
                total, mse_part, circle_part = loss_fn(pred, yb)
                bs = xb.size(0)
                vsum["total"]  += float(total)      * bs
                vsum["mse"]    += float(mse_part)   * bs
                vsum["circle"] += float(circle_part) * bs
                vsum["n"]      += bs
                sse_per_out    += ((pred - yb) ** 2).sum(dim=0)
        val_total  = vsum["total"]  / vsum["n"]
        val_mse    = vsum["mse"]    / vsum["n"]
        val_circle = vsum["circle"] / vsum["n"]
        per_out_mse = (sse_per_out / vsum["n"]).cpu().tolist()

        scheduler.step()
        cur_lr = optimizer.param_groups[0]["lr"]

        improved = val_total < best_val_total - 1e-7
        if improved:
            best_val_total = val_total
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            bad_epochs += 1

        history.append({
            "epoch":        epoch,
            "train_total":  train_total,
            "train_mse":    train_mse,
            "train_circle": train_circle,
            "val_total":    val_total,
            "val_mse":      val_mse,
            "val_circle":   val_circle,
            "per_out_mse":  per_out_mse,
            "lr":           cur_lr,
            "improved":     bool(improved),
        })

        per_out_str = ", ".join(f"{m:.4f}" for m in per_out_mse)
        marker = "  best*" if improved else ""
        print(
            f"E{epoch:>2} | "
            f"train mse={train_mse:.5f} circ={train_circle:.5f} tot={train_total:.5f} | "
            f"val   mse={val_mse:.5f} circ={val_circle:.5f} tot={val_total:.5f} | "
            f"per_out_mse=[{per_out_str}] | lr={cur_lr:.2e}{marker}"
        )

        if bad_epochs >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stop @ epoch {epoch} (no val improvement for {EARLY_STOP_PATIENCE}).")
            break

    elapsed = time.time() - t0

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)

    # ---- plot ----
    fig, (ax_loss, ax_per) = plt.subplots(1, 2, figsize=(12, 5))
    ex = [h["epoch"] for h in history]
    ax_loss.plot(ex, [h["train_total"] for h in history], label="train total", lw=1.5)
    ax_loss.plot(ex, [h["val_total"]   for h in history], label="val total",   lw=1.5)
    ax_loss.plot(ex, [h["train_mse"]   for h in history], label="train mse", linestyle="--", alpha=0.7)
    ax_loss.plot(ex, [h["val_mse"]     for h in history], label="val mse",   linestyle="--", alpha=0.7)
    ax_loss.plot(ex, [h["val_circle"]  for h in history], label="val circle", linestyle=":", alpha=0.7)
    ax_loss.axvline(best_epoch, color="grey", linestyle="--", alpha=0.5, label=f"best (ep {best_epoch})")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (scaled units)")
    ax_loss.set_title("Train / Val loss (v2)")
    ax_loss.legend(fontsize=8)
    ax_loss.grid(True, alpha=0.3)

    per_out_arr  = np.array([h["per_out_mse"] for h in history])
    per_out_rmse = np.sqrt(per_out_arr)
    for j, name in enumerate(label_names):
        ax_per.plot(ex, per_out_rmse[:, j], label=name, lw=1.3)
    ax_per.set_xlabel("Epoch")
    ax_per.set_ylabel("RMSE (scaled)")
    ax_per.set_title("Per-output Val RMSE (v2)")
    ax_per.legend(fontsize=8)
    ax_per.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(CURVES_PATH, dpi=140)
    plt.close(fig)

    print("\n" + "=" * 78)
    print("V2 TRAINING SUMMARY")
    print("=" * 78)
    print(f"Total epochs run: {len(history)}")
    print(f"Best epoch:       {best_epoch}")
    print(f"Best val total:   {best_val_total:.6f}  (mse + {LAM_CIRCLE}*circle, scaled)")
    bp = history[best_epoch - 1]
    print(f"  at best: train_mse={bp['train_mse']:.5f}  val_mse={bp['val_mse']:.5f}  "
          f"val_circle={bp['val_circle']:.5f}")
    for j, name in enumerate(label_names):
        print(f"  {name:<22} mse={bp['per_out_mse'][j]:.5f}  "
              f"rmse={bp['per_out_mse'][j]**0.5:.4f}  (scaled)")
    print(f"Wall-clock: {elapsed:.1f} s ({elapsed/60:.2f} min)")
    print(f"Saved: {MODEL_PATH.relative_to(PROJECT_ROOT)}")
    print(f"       {HISTORY_PATH.relative_to(PROJECT_ROOT)}")
    print(f"       {CURVES_PATH.relative_to(PROJECT_ROOT)}")

    # ============================================================
    # POST-TRAINING EVALUATION: 3-way persistence vs v1 vs v2
    # ============================================================
    print("\n" + "=" * 78)
    print("POST-TRAINING EVALUATION  —  Persistence vs v1 vs v2")
    print("=" * 78)

    # Load v1 with original architecture
    print(f"\nLoading v1 model from {V1_MODEL_PATH.relative_to(PROJECT_ROOT)} ...")
    v1_model = HurricaneMLP(
        input_dim=36, output_dim=5, hidden_dims=V1_HIDDEN, dropout=V1_DROPOUT,
    ).to(device)
    v1_state = torch.load(V1_MODEL_PATH, map_location=device, weights_only=True)
    v1_model.load_state_dict(v1_state)
    v1_params = sum(p.numel() for p in v1_model.parameters())

    # Load v2 from the just-saved best checkpoint
    print(f"Loading v2 model from {MODEL_PATH.relative_to(PROJECT_ROOT)} ...")
    v2_model = HurricaneMLP(input_dim=36, output_dim=5).to(device)
    v2_state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    v2_model.load_state_dict(v2_state)
    v2_params = sum(p.numel() for p in v2_model.parameters())

    print(f"  v1 params: {v1_params:,}   v2 params: {v2_params:,}")

    # Load features.npz for raw labels and persistence values
    feat = np.load(FEATURES, allow_pickle=False)
    X_feat = feat["X"]
    y_feat = feat["y"]
    meta   = feat["meta"]
    target_dates = meta["target_date"]
    masks = {
        n: (target_dates >= lo) & (target_dates <= hi)
        for n, (lo, hi) in SPLIT_DATES.items()
    }

    results: dict = {}
    for split in ("val", "test"):
        m = masks[split]
        y_true   = y_feat[m].astype(np.float64)
        y_persist = X_feat[m][:, PERSISTENCE_IDX].astype(np.float64)
        X_split_s = X_val_np if split == "val" else X_test_np

        y_v1 = predict_orig_units(v1_model, X_split_s, y_scaler, device)
        y_v2 = predict_orig_units(v2_model, X_split_s, y_scaler, device)

        results[split] = {
            "n": int(m.sum()),
            "persistence": dict(zip(LABEL_NAMES, per_label_metrics(y_true, y_persist))),
            "mlp_v1":      dict(zip(LABEL_NAMES, per_label_metrics(y_true, y_v1))),
            "mlp_v2":      dict(zip(LABEL_NAMES, per_label_metrics(y_true, y_v2))),
            "angular_persistence": angular_error_degrees(
                y_true[:, 3], y_true[:, 4], y_persist[:, 3], y_persist[:, 4]),
            "angular_mlp_v1":      angular_error_degrees(
                y_true[:, 3], y_true[:, 4], y_v1[:, 3], y_v1[:, 4]),
            "angular_mlp_v2":      angular_error_degrees(
                y_true[:, 3], y_true[:, 4], y_v2[:, 3], y_v2[:, 4]),
        }

    for split in ("val", "test"):
        r = results[split]
        print("\n" + "=" * 100)
        print(f"3-WAY COMPARISON — {split.upper()} (N = {r['n']:,})  [original units, lower better]")
        print("=" * 100)
        print(f"{'label':<22} {'Persist RMSE':>15} {'v1 RMSE':>15} {'v2 RMSE':>15}   "
              f"{'v2/v1':>8}  {'v2/persist':>12}")
        for name in LABEL_NAMES:
            pr  = r["persistence"][name]["rmse"]
            v1r = r["mlp_v1"][name]["rmse"]
            v2r = r["mlp_v2"][name]["rmse"]
            print(f"  {name:<20} {pr:>15.6g} {v1r:>15.6g} {v2r:>15.6g}   "
                  f"{v2r/v1r:>8.4f}  {v2r/pr:>12.4f}")
        ap, av1, av2 = r["angular_persistence"], r["angular_mlp_v1"], r["angular_mlp_v2"]
        print(f"\n  wind-direction angular MAE (degrees):")
        print(f"    persistence: {ap['mae_deg']:.3f}°   v1: {av1['mae_deg']:.3f}°   "
              f"v2: {av2['mae_deg']:.3f}°   "
              f"(v2/v1={av2['mae_deg']/av1['mae_deg']:.4f}, "
              f"v2/persist={av2['mae_deg']/ap['mae_deg']:.4f})")

    # ---- Decision: scaled-unit val RMSE comparison ----
    v1_rmse_per, v1_mean = scaled_val_rmse(v1_model, X_val_np, y_val_np, device)
    v2_rmse_per, v2_mean = scaled_val_rmse(v2_model, X_val_np, y_val_np, device)
    print("\n" + "-" * 78)
    print("Decision criterion: mean per-output VAL RMSE in scaled units")
    print("  (each output has unit train-variance, so mean is well-defined.)")
    print(f"  v1 per-output: {[f'{x:.4f}' for x in v1_rmse_per.tolist()]}  mean={v1_mean:.6f}")
    print(f"  v2 per-output: {[f'{x:.4f}' for x in v2_rmse_per.tolist()]}  mean={v2_mean:.6f}")

    promoted = v2_mean < v1_mean
    decision = {
        "v1_scaled_val_rmse_per_output": v1_rmse_per.tolist(),
        "v1_scaled_val_rmse_mean": v1_mean,
        "v2_scaled_val_rmse_per_output": v2_rmse_per.tolist(),
        "v2_scaled_val_rmse_mean": v2_mean,
        "v2_wins": bool(promoted),
    }
    results["decision"] = decision

    if promoted:
        shutil.copy(MODEL_PATH, PROMOTED_PATH)
        print(f"\nv2 wins on val ({v2_mean:.6f} < {v1_mean:.6f}).")
        print(f"PROMOTED: copied {MODEL_PATH.name} -> {PROMOTED_PATH.name}")
    else:
        print(f"\nv2 worse on val ({v2_mean:.6f} >= {v1_mean:.6f}).")
        print(f"ROLLED BACK: {PROMOTED_PATH.name} still points to v1.")

    with open(COMPARISON_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved comparison -> {COMPARISON_JSON.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
