# PROJECT_SPEC.md — Hurricane Forecasting MLP

**Module:** Machine Learning 934G5 (2025/26) — Coursework A2
**Goal:** Build a single PyTorch multilayer perceptron (MLP) that forecasts four hurricane-relevant measures (rain precipitation rate, wind speed, wind direction, surface air pressure) **7 days into the future** for any given (latitude, longitude, date).

This document is the **single source of truth** for the project. Follow it strictly. If anything is ambiguous, stop and ask the user — do not invent decisions.

---

## 1. Coursework Constraints (Non-Negotiable)

- The MLP **must** be implemented using PyTorch only. Other libraries (pandas, numpy, sklearn) are allowed for preprocessing and evaluation, but the model itself is PyTorch.
- Final report: **PDF, max 10 pages, exactly 4 sections, max 3 tables, max 3 figures.**
- Final code: **single runnable `.ipynb` notebook** containing only code that matches the report (no exploratory junk).
- Final predictions: **single CSV** with header row and 2 columns per label type (1 true + 1 predicted) = 8 columns total for 4 labels.
- Submitted as 3 separate files (NOT zipped).
- Marking deducts 2 marks for incorrectly listing overfitting strategies that don't actually prevent overfitting — be careful and honest in the report.

---

## 2. Project Folder Structure

```
ml-hurricane-forecast/
├── data/
│   ├── raw/                      # 6 NASA dataset folders (read-only, never modify)
│   │   ├── Rainf_tavg/
│   │   ├── Wind_f_inst/
│   │   ├── Psurf_f_inst/
│   │   ├── SWdown_f_tavg/
│   │   ├── LWdown_f_tavg/
│   │   └── Wind_dir_p1000/
│   └── processed/                # generated artifacts (parquet, npz, scalers)
├── scripts/                      # all .py development scripts
│   ├── 01_inspect.py
│   ├── 02_load_and_aggregate.py
│   ├── 03_build_features.py
│   ├── 04_split_and_scale.py
│   ├── 05_model.py
│   ├── 06_train.py
│   └── 07_evaluate.py
├── notebooks/
│   └── final.ipynb               # consolidated submission notebook
├── outputs/
│   ├── model_best.pt
│   ├── predictions.csv           # SUBMISSION FILE
│   └── figures/
├── report/
│   └── report.pdf                # SUBMISSION FILE
└── PROJECT_SPEC.md               # this file
```

---

## 3. Dataset Specification (Confirmed by inspection)

### File naming
`<VARIABLE>_<YYYY>_<M>.csv` — month is **NOT zero-padded** (e.g. `Rainf_tavg_2023_1.csv`, `_12.csv`).

### Columns (all 6 variables identical schema)
`longitude, latitude, year, month, day, data_hour_0, data_hour_3, data_hour_6, data_hour_9, data_hour_12, data_hour_15, data_hour_18, data_hour_21`

Each row = one (lat, lon, date) with 8 three-hourly readings.

### Coverage
- Years: 2023, 2024, partial 2025. **192 CSV files actually present** (32 months × 6 variables); Sep–Dec 2025 are missing for every variable. Verified in Phase 1b.
- Calendar coverage of present files: 2023-01-01 through 2025-08-30 inclusive (last day of August 2025 is missing across all 6 variables).
- 5 variables (GLDAS source): lat ∈ [-54.5, 83.5] (139 values, 1° step), lon ∈ [-179.5, 179.5] (356 values)
- `Wind_dir_p1000` (MERRA-2 source): lat ∈ [-59.5, 89.5] (150 values, 1° step), lon ∈ [-179.5, 179.5] (360 values)
- **Spatial mismatch:** when joining, take the **inner intersection** on (lat, lon).
- **Day-1 anomaly:** Wind_f_inst, Psurf_f_inst, SWdown_f_tavg, and LWdown_f_tavg are missing **2023-01-01** (their files start at day 2). Rainf_tavg and Wind_dir_p1000 include day 1. After inner-joining all six variables on (lat, lon, date), the earliest joinable date is **2023-01-02**. This is the only month with a missing first day.

### Units (for reference; we won't convert, just normalise)
- `Rainf_tavg`: kg/m²/s (rain rate)
- `Wind_f_inst`: m/s (wind speed)
- `Psurf_f_inst`: Pa (surface pressure)
- `SWdown_f_tavg`: W/m² (shortwave radiation)
- `LWdown_f_tavg`: W/m² (longwave radiation)
- `Wind_dir_p1000`: degrees (wind direction; **circular**, may include negatives)

### Missing data
- 5 variables: no missing values
- `Wind_dir_p1000`: substantial missing values (~10–60% in sampled inspection). **Drop rows where wind direction is missing AFTER joining**, then compute % data retention and report it.

---

## 4. Modelling Decisions (Locked)

### Targets (labels) — daily means, 7 days ahead
For prediction at `(lat, lon, target_date)`, the targets are the **daily means** at `target_date` of:
1. `rain_mean` — daily mean of `Rainf_tavg`
2. `wind_speed_mean` — daily mean of `Wind_f_inst`
3. `pressure_mean` — daily mean of `Psurf_f_inst`
4. **Wind direction as TWO outputs:** `wind_dir_sin` and `wind_dir_cos`
   - Compute per-3hr: `sin(θ_rad)`, `cos(θ_rad)` where `θ_rad = deg2rad(wind_dir)`
   - Daily mean of sin and daily mean of cos (the correct way to average a circular variable)
   - Recover predicted angle as `atan2(pred_sin, pred_cos)` — only used for evaluation/reporting, not training

**Output dimension: 5 (4 measures, with direction split into sin/cos).**

### Features (input) — built from data 7+ days BEFORE target
For target at `(lat₀, lon₀, target_date)`, "anchor day" = `target_date - 7 days`.

1. **Location encoding (4 features):**
   - `sin(lat * π/180)`, `cos(lat * π/180)`, `sin(lon * π/180)`, `cos(lon * π/180)`
2. **Temporal encoding of anchor day (4 features):**
   - `sin(2π * day_of_year / 365.25)`, `cos(2π * day_of_year / 365.25)`
   - `sin(2π * month / 12)`, `cos(2π * month / 12)`
3. **Lagged measurements at the centre cell (4 time points × 7 vars = 28 features):**
   For target_date `t`, use measurements at `(lat₀, lon₀)` on:
   - **anchor day** itself — `t − 7`
   - **anchor − 1** day — `t − 8`
   - **anchor − 3** days — `t − 10`
   - **anchor − 7** days — `t − 14`

   Per day: 7 features = `rain_mean`, `wind_speed_mean`, `pressure_mean`, `swdown_mean`, `lwdown_mean`, `wind_dir_sin_mean`, `wind_dir_cos_mean`.
   Total: **4 days × 7 = 28 features.**

   **Rationale for non-uniform lag spacing:** captures weather persistence at multiple timescales — short-term momentum (t−7, t−8), meso-scale persistence (t−10), and longer-term seasonal drift (t−14). Cleaner and more physically motivated than 3 consecutive daily lags.

4. **Spatial neighbours: REMOVED.**
   The earlier draft of this spec included 4 immediate neighbours (N/S/E/W) at the anchor day for an additional 28 features. After the Phase 2c neighbour audit ([scripts/02c_neighbour_audit.py](scripts/02c_neighbour_audit.py)) on `daily.parquet` (1,404,783 rows, 5,147 cells):
   - Only **26.8%** of candidate samples had all 4 neighbours present, due to the GLDAS↔MERRA-2 inner-join coverage mismatch (5,147 shared cells out of 15,159 GLDAS cells).
   - A strict requirement would bias the dataset toward dense continental cells, away from coastal/island cells where hurricanes actually make landfall.
   - Imputation (filling missing neighbours from the centre cell) would result in ~40% of spatial features being duplicates of centre-cell features — corrupting the learned signal.

   Both options compromise model validity, so spatial neighbour features are dropped from the model. We compensate with the richer temporal lag set above.

5. **Land/sea proxy:** skip — not in dataset, would require external data.

**Total input dimension: 4 + 4 + 28 = 36 features.**

### Sample construction
A "sample" = one (lat, lon, target_date) tuple where ALL required centre-cell rows exist:
- target row at `(lat₀, lon₀, t)`           ← provides labels
- anchor row at `(lat₀, lon₀, t − 7)`        ← provides anchor lag features
- anchor−1 row at `(lat₀, lon₀, t − 8)`
- anchor−3 row at `(lat₀, lon₀, t − 10)`
- anchor−7 row at `(lat₀, lon₀, t − 14)`

Drop incomplete samples. Phase 2d audit ([scripts/02d_extended_lag_audit.py](scripts/02d_extended_lag_audit.py)) confirmed this yields **567,563 valid samples** total: 307,996 train / 97,276 val / 162,291 test.

---

## 5. Train / Val / Test Split (Time-Based, NEVER Random)

Random splitting leaks future into past for time series. Use:

- **Train:** target_date in 2023-01-12 → 2024-06-30
- **Val:**   target_date in 2024-07-01 → 2024-12-31
- **Test:**  target_date in 2025-01-01 → 2025-08-30

**Why this rebalance (vs. earlier draft 2024-09-30 / 2024-12-31 / 2025-12-31):**
Phase 1b inspection revealed the dataset stops on **2025-08-30**, not 2025-12-31. With only ~242 valid test days available, the original split would have given the model a tiny test window and an oversized val window. Rebalancing pushes the val/test boundary earlier so each set carries enough samples and at least one full hurricane season's worth of variability.

**Why earliest target_date = 2023-01-12:**
Under the locked feature design (Section 4), a target on date `t` requires centre-cell rows at `t−7`, `t−8`, `t−10`, and `t−14`. So features need data from `t−14` onwards. The earliest joinable date across all 6 variables is **2023-01-02** (Rainf and Wind_dir cover Jan 1, but four others start Jan 2). Therefore the earliest sound target is `2023-01-02 + 14 = 2023-01-16`. The current 2023-01-12 boundary was set under the previous (shorter-lag) design — under the new design, valid samples will simply not exist before 2023-01-16, so the audit numbers above already reflect this implicitly. We retain 2023-01-12 as the nominal train-window start to keep Section 5 stable; the build_features pass will drop rows whose required lag history is missing.

**Report exact train/val/test sample counts** after Phase 4.

---

## 6. Preprocessing

1. **Daily aggregation** (Phase 2): mean of 8 hourly readings → 1 daily value per (lat, lon, date, variable). For wind direction, mean of sin and mean of cos separately.
2. **Inner join** on (lat, lon, date) across all 6 variables.
3. **Drop rows** where any value is NaN (mainly from wind direction; in practice 0 rows dropped because all-NaN daily means are vanishingly rare).
4. **Build feature matrix and label matrix** per Section 4. For each candidate (lat, lon, target_date), require centre-cell rows at `t−7`, `t−8`, `t−10`, `t−14`, and `t` itself; drop incomplete samples. **No spatial neighbour features and no neighbour imputation.**
5. **Standard scaling**: fit `StandardScaler` on TRAIN features only. Apply same transform to val and test. **Do NOT scale labels** at first — easier to interpret losses. Reconsider if training is unstable.
6. **Save** scaler object so the same transform is applied at inference.

---

## 7. Model Architecture (Starting Point)

**Multilayer Perceptron in PyTorch:**
- Input: **36 features** (4 location + 4 temporal + 28 lags; see Section 4)
- Hidden Layer 1: 128 units, ReLU, Dropout(0.2)
- Hidden Layer 2: 64 units, ReLU, Dropout(0.2)
- Hidden Layer 3: 32 units, ReLU
- Output: 5 units, linear (no activation)

**Loss function:** Mean Squared Error (MSE), but with **per-output loss tracking** since the 4 measures have very different scales. Consider standardising labels OR using a weighted MSE if one output dominates.

**Optimizer:** Adam, lr=1e-3, weight_decay=1e-4

**Training:**
- Batch size: 1024
- Max epochs: 100
- **Early stopping:** patience=10 on val loss
- **LR scheduler:** ReduceLROnPlateau (factor=0.5, patience=5)
- Track per-output val RMSE each epoch

**Reproducibility:** set seeds for `random`, `numpy`, `torch`, `torch.cuda` at top of every script.

---

## 8. Overfitting Prevention (For Report Section C — Be Honest)

Strategies actually used (only list these in report):
1. **Dropout** in hidden layers (0.2)
2. **Weight decay** (L2 regularization, 1e-4)
3. **Early stopping** on validation loss
4. **Time-based train/val/test split** prevents temporal leakage (this is *generalisation*, but technically also reduces optimistic bias)

**Do NOT list:** "more data" (we used what we have), "data augmentation" (didn't do it), "batch normalization" (not in our model), unless we actually implement them.

---

## 9. Evaluation

### Metrics (per output)
- RMSE (root mean squared error)
- MAE (mean absolute error)
- For wind direction specifically: also report **mean absolute angular error in degrees** (compute from atan2 of predicted sin/cos), accounting for the circular nature (e.g. error between 350° and 10° is 20°, not 340°).

### Baseline: Persistence forecast
Prediction at (lat, lon, t+7) = value at (lat, lon, t). Compute same metrics. **Our MLP should beat this** to be considered useful — explicitly compare in the report.

### Submission CSV format
File: `outputs/predictions.csv`. Columns:
```
rain_true, rain_pred, wind_speed_true, wind_speed_pred, pressure_true, pressure_pred, wind_dir_true, wind_dir_pred
```
- `wind_dir_true` and `wind_dir_pred` should be in degrees (recovered from sin/cos), in [0, 360).
- Built from the **test set** only.

---

## 10. Reproducibility & Engineering

- Set seeds at script start: `seed = 42`
- Save `requirements.txt` after the project works (just for reproducibility, not submitted)
- All paths relative to project root
- Use `pathlib.Path` not string concatenation
- Use `tqdm` for long loops so the user sees progress
- Save intermediate artifacts to `data/processed/` so we don't re-run heavy steps
- All scripts must be runnable standalone: `python scripts/01_inspect.py` etc.

---

## 11. Phase Plan & Review Gates

After EACH phase, the script's output should be reported back to the user (chat-Claude) for review before proceeding. Phases marked ⚠️ are **review-critical** — do NOT skip review.

| Phase | Script | Output | Review Gate |
|-------|--------|--------|-------------|
| 1 | `01_inspect.py` | Console summary of dataset shapes/ranges/nulls | ⚠️ confirm matches expectations |
| 2 | `02_load_and_aggregate.py` | `data/processed/daily.parquet` + summary stats | ⚠️ confirm row count, date coverage, no surprises |
| 3 | `03_build_features.py` | `data/processed/features.npz` (X, y, meta) | ⚠️ confirm shapes and a few sample rows |
| 4 | `04_split_and_scale.py` | train/val/test splits + scaler | ⚠️ confirm split sizes, no leakage |
| 5 | `05_model.py` + `06_train.py` | trained model + training curves | ⚠️ review curves before tuning |
| 6 | (tuning script if needed) | best hyperparams | ⚠️ |
| 7 | `07_evaluate.py` | metrics + `predictions.csv` + baseline comparison | ⚠️ confirm we beat baseline |
| 8 | `notebooks/final.ipynb` | consolidated notebook | ⚠️ |

---

## 12. Communication Protocol

- After completing a phase, print a clear summary to console: shapes, key stats, any warnings.
- If you (Claude Code) hit a decision point not specified here, **stop and ask** — don't guess. Examples:
  - "Memory error loading all data — should I chunk by year?"
  - "Wind direction missing 60% of rows after join — proceed or investigate?"
  - "Training loss not decreasing — try lower LR or different init?"
- Don't run training jobs longer than 10 minutes without checking in.

---

## 13. What NOT to Do

- ❌ Don't use scikit-learn for the model itself — only PyTorch is allowed for the MLP.
- ❌ Don't use random train/test splits.
- ❌ Don't scale features using stats from val/test (data leakage).
- ❌ Don't predict raw wind direction in degrees — use sin/cos.
- ❌ Don't add extra exploratory code to `final.ipynb` — strip it down to match the report exactly.
- ❌ Don't exceed 10 pages, 3 tables, or 3 figures in the report.
- ❌ Don't list overfitting prevention strategies in the report that weren't actually implemented.

---

**End of spec. Begin work at Phase 1 only when instructed.**
