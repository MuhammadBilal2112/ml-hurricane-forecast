"""Train HurricaneMLP v1 architecture with cosine LR schedule.

Differences vs 06_train.py:
  - Initial LR: 5e-4    (was 1e-3)
  - Scheduler:  CosineAnnealingLR(T_max=50, eta_min=1e-6)
  - Max epochs: 60       (was 50)
  - Early-stop patience: 15  (was 10/12)
  - Plain MSELoss (no circle penalty)

Model + data + seed identical to v1:
  HurricaneMLP(input_dim=36, hidden_dims=(128, 64, 32), dropout=0.2)
  data/processed/splits.npz, seed=42

Outputs:
  outputs/model_best_improved.pt
  outputs/training_history_improved.json
  outputs/figures/training_curves_improved.png
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.model import HurricaneMLP  # noqa: E402

SPLITS_IN     = PROJECT_ROOT / "data" / "processed" / "splits.npz"
MODEL_OUT     = PROJECT_ROOT / "outputs" / "model_best_improved.pt"
HISTORY_OUT   = PROJECT_ROOT / "outputs" / "training_history_improved.json"
FIGURE_OUT    = PROJECT_ROOT / "outputs" / "figures" / "training_curves_improved.png"

SEED          = 42
BATCH_TRAIN   = 1024
BATCH_VAL     = 4096
LR            = 5e-4
WEIGHT_DECAY  = 1e-4
T_MAX         = 50
ETA_MIN       = 1e-6
MAX_EPOCHS    = 60
EARLY_STOP_PATIENCE = 15
HIDDEN_DIMS   = (128, 64, 32)
DROPOUT       = 0.2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             n_outputs: int) -> tuple[float, np.ndarray]:
    model.eval()
    sq_sum = torch.zeros(n_outputs, dtype=torch.float64, device=device)
    n_total = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        pred = model(xb)
        sq_sum += ((pred - yb) ** 2).sum(dim=0).double()
        n_total += yb.shape[0]
    per_out_mse = (sq_sum / n_total).cpu().numpy()
    return float(per_out_mse.mean()), per_out_mse


def main() -> None:
    t0 = time.time()
    set_seed(SEED)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_OUT.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[improved] Device: {device}")

    print(f"\nLoading {SPLITS_IN.relative_to(PROJECT_ROOT)} ...")
    npz = np.load(SPLITS_IN, allow_pickle=False)
    X_train = torch.from_numpy(npz["X_train"]).float()
    y_train = torch.from_numpy(npz["y_train"]).float()
    X_val   = torch.from_numpy(npz["X_val"  ]).float()
    y_val   = torch.from_numpy(npz["y_val"  ]).float()
    label_names = [str(s) for s in npz["label_names"]]
    print(f"  X_train {tuple(X_train.shape)}  y_train {tuple(y_train.shape)}")
    print(f"  X_val   {tuple(X_val.shape)}    y_val   {tuple(y_val.shape)}")
    print(f"  labels: {label_names}")

    n_inputs = X_train.shape[1]
    n_outputs = y_train.shape[1]

    g = torch.Generator(); g.manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(X_train, y_train),
                              batch_size=BATCH_TRAIN, shuffle=True,
                              generator=g, num_workers=0)
    val_loader   = DataLoader(TensorDataset(X_val, y_val),
                              batch_size=BATCH_VAL,   shuffle=False,
                              num_workers=0)
    print(f"  train batches: {len(train_loader):,}  (batch={BATCH_TRAIN})")
    print(f"  val   batches: {len(val_loader):,}    (batch={BATCH_VAL})")

    print("\nBuilding model ...")
    model = HurricaneMLP(input_dim=n_inputs, output_dim=n_outputs,
                         hidden_dims=HIDDEN_DIMS, dropout=DROPOUT).to(device)
    print(model)

    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=T_MAX, eta_min=ETA_MIN)
    print(f"\nOptim: Adam(lr={LR}, wd={WEIGHT_DECAY})")
    print(f"Sched: CosineAnnealingLR(T_max={T_MAX}, eta_min={ETA_MIN})")
    print(f"Max epochs={MAX_EPOCHS}, early-stop patience={EARLY_STOP_PATIENCE}")

    history: dict = {
        "epoch": [], "train_loss": [], "val_loss": [],
        "per_output_val_mse": [], "lr": [],
        "label_names": label_names,
    }
    best_val_loss = float("inf")
    best_epoch = -1
    best_per_out: np.ndarray | None = None
    epochs_since_improve = 0

    print("\nTraining ...")
    for epoch in range(1, MAX_EPOCHS + 1):
        t_ep = time.time()
        model.train()
        running_loss = 0.0
        running_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * yb.shape[0]
            running_n    += yb.shape[0]
        train_loss = running_loss / running_n

        val_loss, per_out_mse = evaluate(model, val_loader, device, n_outputs)
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["per_output_val_mse"].append(per_out_mse.tolist())
        history["lr"].append(cur_lr)

        improved = val_loss < best_val_loss - 1e-6
        flag = " *" if improved else ""
        per_out_str = "[" + ", ".join(f"{v:.4f}" for v in per_out_mse) + "]"
        ep_time = time.time() - t_ep
        print(f"  E{epoch:>2} | train={train_loss:.5f} | val={val_loss:.5f} | "
              f"per_out={per_out_str} | lr={cur_lr:.2e} | {ep_time:>5.1f}s{flag}")

        if improved:
            best_val_loss = val_loss
            best_epoch    = epoch
            best_per_out  = per_out_mse.copy()
            epochs_since_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch":           epoch,
                "val_loss":        val_loss,
                "per_output_mse":  per_out_mse.tolist(),
                "label_names":     label_names,
                "input_dim":       n_inputs,
                "output_dim":      n_outputs,
                "hidden_dims":     list(HIDDEN_DIMS),
                "dropout":         DROPOUT,
            }, MODEL_OUT)
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping at epoch {epoch} "
                      f"(no improvement for {EARLY_STOP_PATIENCE} epochs)")
                break

    # ---- save history + figure ----
    with open(HISTORY_OUT, "w") as f:
        json.dump(history, f, indent=2)

    epochs_arr     = np.array(history["epoch"])
    train_loss_arr = np.array(history["train_loss"])
    val_loss_arr   = np.array(history["val_loss"])
    per_out_arr    = np.array(history["per_output_val_mse"])
    per_out_rmse   = np.sqrt(per_out_arr)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.plot(epochs_arr, train_loss_arr, label="train", lw=1.8)
    ax.plot(epochs_arr, val_loss_arr,   label="val",   lw=1.8)
    ax.axvline(best_epoch, color="grey", ls="--", lw=0.8, label=f"best E{best_epoch}")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (scaled)")
    ax.set_title("Train vs Val loss (improved)"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    for j, name in enumerate(label_names):
        ax.plot(epochs_arr, per_out_rmse[:, j], label=name, lw=1.5)
    ax.set_xlabel("epoch"); ax.set_ylabel("RMSE (scaled)")
    ax.set_title("Per-output validation RMSE"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle("HurricaneMLP improved — cosine LR, lr=5e-4", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURE_OUT, dpi=130)
    plt.close(fig)

    elapsed = time.time() - t0

    print("\n" + "=" * 70)
    print("=== TRAINING COMPLETE (improved) ===")
    print("=" * 70)
    print(f"Best epoch:       {best_epoch}")
    print(f"Best val loss:    {best_val_loss:.6f} (MSE, scaled)")
    print(f"Total epochs run: {len(epochs_arr)}  (max {MAX_EPOCHS}, patience {EARLY_STOP_PATIENCE})")
    print(f"Total time:       {elapsed/60:.2f} min\n")

    print("Per-output validation MSE / RMSE at best epoch (scaled space):")
    if best_per_out is not None:
        for name, mse in zip(label_names, best_per_out):
            print(f"  {name:<22}  MSE={mse:.5f}   RMSE={np.sqrt(mse):.5f}")
    print(f"\nArtifacts:")
    print(f"  {MODEL_OUT.relative_to(PROJECT_ROOT)}")
    print(f"  {HISTORY_OUT.relative_to(PROJECT_ROOT)}")
    print(f"  {FIGURE_OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
