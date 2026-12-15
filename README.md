# lidar-noise-score

Automatic noise labelling (**ASPRS Class 7 Low Noise** and **Class 18 High Noise**) for aerial LiDAR point clouds using **PDAL + Python + LightGBM**, with native HTTP range-request streaming from **COPC** assets in the Hakai STAC catalog (`https://hive.hakai.org/stac`).

---

## Design Highlights

1. **Stream COPC patches over HTTP (no 150 GB downloads):** `aco-surveys` COPC files on `hive.hakai.org` range from ~0.7 GB to >150 GB (up to 9.3B points). `readers.copc` streams only buffered spatial patches (e.g., `150 m × 150 m` core + `20 m` buffer) sampled strictly inside each survey's `proj:geometry` polygon, then crops the buffer so tile edges never look like low-density noise.
2. **No train/serve label leakage:** Existing `Classification` values are copied into `OrigClass` and reset to `1` before running `filters.elm`, `filters.smrf`, and `filters.hag_nn`, so training and inference always compute identical features.
3. **Uncalibrated intensities + optional Riegl dimensions:** Raw `Intensity` is never used directly—instead it is converted to per-swath (`PointSourceId`) robust z-scores and local 2D neighborhood ratios/z-scores (`5 m` and `20 m` cells). When present in a COPC, Riegl dimensions (`Reflectance`, `Amplitude`, `Deviation`, `Pulse width`, `ScanChannel`) are automatically included and gracefully fall back to `NaN` (handled natively by LightGBM) when absent.
4. **Two-stage training for ground-biased archive labels:**
   - **Stage 1 (`--mode ground-band`):** Trains on existing archive labels only within the ground/below-ground zone (`rough_hag <= 1.5 m` or flagged Class 7), where historical QC reliably separated noise from ground without poisoning negatives with unflagged mid-air/high noise.
   - **Stage 2 (`--mode full` + active learning):** Exports compact review LAZ clips with a `NoiseProb` ExtraBytes dimension so an analyst can rapidly confirm missed noise (both Class 7 and Class 18) in CloudCompare/QGIS and retrain across the entire vertical column.

---

## Setup

Uses [Pixi](https://pixi.sh/) with `libpdal-core` and `python-pdal` locked for both `linux-64` and `osx-arm64` in `pixi.lock`.

```bash
git clone git@github.com:tayden/lidar-noise-score.git
cd lidar-noise-score
pixi install
pixi run test
```

> **Network note:** Streaming COPCs from `https://hive.hakai.org/stac` requires access to the local Hakai network. All scripts also accept local `.las`/`.laz`/`.copc.laz` files.

---

## Example End-to-End Training Workflow

Below is a full worked example starting from the 2024+ `aco-surveys` COPC archive on a Linux server.

### Step 1 — Discover available 2024+ COPC surveys

In `https://hive.hakai.org/stac`, the `aco-release` COPC files live under the **`aco-surveys`** collection (`pointcloud` asset).

```bash
pixi run list-stac \
  --since 2024-01-01 \
  --out data/surveys_2024plus.parquet
```

This prints a summary table of surveys with file size, point count, CRS, and available Riegl extra dimensions (`Reflectance`, `Amplitude`, `Deviation`, `Pulse width`), and saves the full table to `data/surveys_2024plus.parquet`.

### Step 2 — Sample buffered COPC patches & extract features

By default (`--prioritize-noise`), sampling first runs a fast **coarse COPC octree probe** (`--probe-resolution 50.0`, cached in `<out-dir>/noise_probe.csv` + `noise_hotspots.npz`) to rank surveys by noise count/rate, then places **75% of each survey's patches around detected noise hotspots** and **25% randomly** for clean terrain negatives. Pass `--no-prioritize-noise` for uniform random sampling.

```bash
pixi run sample \
  --since 2024-01-01 \
  --max-surveys 30 \
  --patches-per-survey 6 \
  --patch-size 150 \
  --buffer 20 \
  --clean-keep-frac 0.1 \
  --out-dir data/patches_2024plus
```

**Tips:**
- **Resumable:** Existing `<patch_id>.parquet` files in `--out-dir` are automatically skipped, so if a run is interrupted (or you increase `--patches-per-survey`), you can re-run safely.
- **Check label counts:** When sampling finishes, inspect `data/patches_2024plus/manifest.csv` (and the printed per-survey summary table) to verify how many `n_low_noise_c7`, `n_high_noise_c18`, and `n_withheld` points were captured across surveys.
- **Target specific surveys** if you know certain flights have good Class 7/18 coverage or tricky environments (water, steep cliffs, fog, powerlines):

```bash
pixi run sample \
  --survey-id 26_4031_02 \
  --survey-id 26_4012_05 \
  --survey-id 25_4027_02 \
  --patches-per-survey 10 \
  --patch-size 150 \
  --out-dir data/patches_2024plus
```

### Step 3 — Train Stage 1 model (ground-biased archive labels)

Because historical archive noise flags were primarily added to keep noise out of the ground class, train Stage 1 in `ground-band` mode first:

```bash
pixi run train \
  --patches-dir data/patches_2024plus \
  --mode ground-band \
  --hag-max 1.5 \
  --n-splits 5 \
  --n-jobs 8 \
  --max-pos-per-survey 10000 \
  --out-dir models/stage1_ground_band
```

By default, training uses **`StratifiedGroupKFold`** by `survey_id`, inverse-survey-frequency positive weighting (`--balance-surveys`), and `--max-pos-per-survey 10000` so a single high-noise survey cannot skew fold base rates. Pass `--include-withheld` if your QC workflow used the LAS `Withheld` bit rather than (or in addition to) ASPRS Class 7.

**Outputs written to `models/stage1_ground_band/`:**
- `model.joblib` — 5-fold LightGBM ensemble + feature schema + recommended F1 threshold.
- `metrics.json` & `fold_metrics.csv` — Per-fold and pooled out-of-fold PR-AUC, ROC-AUC, precision/recall, and best F1 threshold.
- `feature_importances.csv` — Mean split gain per feature. Check this first to confirm physical signals (`log_cluster_size`, `rough_hag`, `d_k31`, `cross_swath_d3d`, `amplitude`, `reflectance`, `deviation`, `I_local_z_*`) are driving predictions rather than a single artifact.

### Step 4 — Active-learning QA pass (build a clean full-column dataset)

Use the Stage 1 model to score patches from diverse surveys and rank them by how many **high-probability unflagged points** they contain:

```bash
pixi run qa-export \
  --model models/stage1_ground_band/model.joblib \
  --survey-id 26_4031_02 \
  --patches 8 \
  --patch-size 150 \
  --min-prob 0.4 \
  --out-dir outputs/qa_review
```

Repeat for 3–5 representative surveys (e.g., alpine/glacier, dense coastal forest, urban/wires, shoreline/water), then do a fast QA cleanup:

1. Check `outputs/qa_review/<survey_id>_qa_summary.csv` and open the top-ranked `*_qa.laz` files in **CloudCompare** or **QGIS**.
2. Filter/color by the ExtraBytes scalar field **`NoiseProb >= 0.4`** (and compare against **`OrigClass`**).
3. Confirm missed low noise as **Class 7** and missed mid-air/high noise (birds, haze, canopy spikes) as **Class 18**; leave false positives (wires, cliff edges, tree tips) in their valid classes.
4. Save the fully cleaned patches (5–15 diverse patches is usually plenty for LightGBM) into `data/clean_tiles/`.

### Step 5 — Train Stage 2 model (full vertical column: Class 7 + Class 18)

Extract features from your fully cleaned local LAZ tiles (retaining a higher fraction of clean points since the gold dataset is compact), then train in `full` mode:

```bash
# Extract features from fully cleaned QA tiles
pixi run sample \
  --local-glob "data/clean_tiles/*.laz" \
  --clean-keep-frac 0.5 \
  --out-dir data/clean_patches

# Train full-column Class 7 + Class 18 classifier
pixi run train \
  --patches-dir data/clean_patches \
  --mode full \
  --n-splits 5 \
  --out-dir models/stage2_full
```

If needed, run one more active-learning round (`Step 4 -> Step 5`) using `models/stage2_full/model.joblib` to catch any remaining edge cases (e.g., powerlines or steep rock faces).

### Step 6 — Run inference in production

**Safe QA mode (adds `NoiseProb` ExtraBytes, leaves `Classification` untouched):**

```bash
pixi run predict \
  --model models/stage2_full/model.joblib \
  --input path/to/raw_tile.laz \
  --output outputs/raw_tile_scored.laz
```

**Auto-labelling mode (assigns Class 7 where `RoughHAG <= 0` and Class 18 where `RoughHAG > 0` for `NoiseProb >= threshold`):**

```bash
pixi run predict \
  --model models/stage2_full/model.joblib \
  --input path/to/raw_tile.laz \
  --output outputs/raw_tile_classified.laz \
  --threshold 0.75
```

**Score a bounding box directly from a remote STAC COPC:**

```bash
pixi run predict \
  --model models/stage2_full/model.joblib \
  --survey-id 26_4061_02 \
  --bounds 510000 5541000 510250 5541250 \
  --buffer 20 \
  --output outputs/26_4061_02_patch_scored.laz
```

> **Threshold tuning:** Start with `best_f1_threshold` from `metrics.json`, then raise it (e.g., `0.75–0.90`) if you want ultra-low false positives on sparse features like powerlines, or lower it (e.g., `0.35–0.50`) when generating candidates for human QA review.

---

## Standalone Rust CLI (`lns`) for Team Distribution (Windows / macOS / Linux)

For teammates who don't have Python, Pixi, PDAL, or Docker installed (especially on Windows), the pure-Rust [`rust/`](rust/README.md) crate compiles to a single dependency-free binary **`lns`** (`lns.exe` on Windows) that reads/writes LAS/LAZ tiles directly, buffers touching neighbor tiles automatically (`rstar`), computes all 49 features, and evaluates the exported LightGBM JSON ensemble with `rayon`.

> **Privacy note:** `rust/Cargo.toml` sets `publish = false`—nothing is published to crates.io. Release binaries and exported `model.json.gz` files are distributed via **private GitHub Releases** (keeping `models/` out of git history) or an internal shared drive.

### 1. Export your trained model to compact gzipped JSON

```bash
pixi run export-model \
  --model models/stage1_targeted/model.joblib \
  --output models/stage1_targeted/model.json.gz
```

*(Strips unused training diagnostics and flattens trees into compact inference arrays; `.json.gz` is typically ~20–40× smaller than raw LightGBM `dump_model()` JSON. Plain `.json` also works.)*

### 2. Cut a GitHub Release (builds Windows `.exe` and Linux binaries)

```bash
git tag v0.1.0
git push --tags
# Once the "Build CLI Binaries" Action finishes, attach your exported model to the release:
gh release upload v0.1.0 models/stage1_targeted/model.json.gz
```

Or build locally with `cd rust && cargo build --release`.

### 3. Team Usage

Give your team `lns.exe` + `model.json.gz` (see [rust/README.md](rust/README.md) for full CLI reference):

```powershell
# Score a whole folder of tiles (adds float32 NoiseProb ExtraBytes VLR, preserves CRS/Riegl VLRs)
lns.exe score C:\data\tiles --model C:\models\model.json.gz --out-dir C:\data\scored --buffer 20

# Resumable batch run (skip already-scored tiles) and cap threads if desired
lns.exe score C:\data\tiles -m model.json.gz -o C:\data\scored --skip-existing --threads 8

# Optional: also classify Class 7 (low) / Class 18 (high) above a threshold
lns.exe score C:\data\tiles -m model.json.gz -o C:\data\scored --classify-threshold 0.5

# Inspect a model bundle
lns.exe info model.json.gz
```

---

## Feature Set Summary (49 Features)

| Group | Features | Notes |
|---|---|---|
| **Return / Scan** | `ret_num`, `num_ret`, `ret_ratio`, `is_last_ret`, `is_single_ret`, `abs_scan_angle`, `edge_of_flight_line`, `scan_channel` | Captures multi-return anomalies and swath-edge noise |
| **Relative Intensity** | `intensity_zero`, `intensity_z_swath`, `I_ratio_c5`, `I_local_z_c5`, `I_ratio_c20`, `I_local_z_c20` | Calibration-free: robust z-score per `PointSourceId` and local 2D cell ratios |
| **Optional Riegl Dims** | `reflectance`, `reflectance_local_z_c20`, `amplitude`, `amplitude_local_z_c20`, `deviation`, `deviation_local_z_c20`, `pulse_width` | Auto-detected; `NaN` when absent (native LightGBM split handling) |
| **Elevation / Rough HAG** | `rough_hag`, `is_elm_low`, `dz_p05_c5/c20`, `dz_p50_c5/c20`, `dz_p95_c5/c20` | Fresh SMRF HAG + 2D grid elevation quantiles resilient to Class 7 pits |
| **Cluster & k-NN Density** | `log_cluster_size`, `d_k1`, `d_k5`, `d_k15`, `d_k31`, `d_ratio_31_5`, `d_mean_15`, `n_neighbors_r1`, `n_neighbors_r4` | Exposes both isolated outliers and detached noise blobs (birds, fog, multipath) |
| **Multi-Scale 3D Geometry** | `planarity`, `linearity`, `sphericity`, `verticality`, `surface_variation` at `k = 10` and `k = 32` | Vectorized covariance eigenvalues separating wires/roofs from scattered noise |
| **Cross-Swath Overlap** | `cross_swath_d3d` | 3D distance to nearest point from a *different* `PointSourceId` inside 2D overlap (`NaN` outside overlap) |

---

## Repository Layout

```text
├── pyproject.toml                  # Pixi workspace (libpdal-core, python-pdal, lightgbm, laspy)
├── pixi.lock                       # Locked dependencies for linux-64 and osx-arm64
├── src/lidar_noise/
│   ├── stac.py                     # STAC discovery, coarse COPC noise probing & hotspot patch sampling
│   ├── features.py                 # PDAL pre-pass & 49-feature extractor
│   ├── dataset.py                  # Buffered COPC/LAZ -> Parquet shard builder
│   ├── model.py                    # LightGBM StratifiedGroupKFold training & threshold calibration
│   └── inference.py                # Local/remote scoring & NoiseProb ExtraBytes LAZ export
├── scripts/
│   ├── 01_list_stac_copcs.py       # List 2024+ COPCs in Hakai STAC
│   ├── 02_sample_patches.py        # Stream COPC patches (or local LAZ) -> Parquet features
│   ├── 03_train.py                 # Train Stage 1 (ground-band) or Stage 2 (full) model
│   ├── 04_predict.py               # Score local LAZ/COPC or remote STAC bbox
│   ├── 05_active_learning_qa.py    # Export high-prob unflagged noise clips for QA review
│   └── 06_export_model.py          # Export model.joblib -> compact format v2 .json.gz for `lns`
├── rust/                           # Standalone pure-Rust `lns` CLI (Windows/Linux/macOS)
│   ├── README.md                   # End-user CLI guide
│   ├── Cargo.toml
│   └── src/                        # LightGBM JSON/gz evaluator, LAS/LAZ ExtraBytes VLR, 49 features, rstar tiling
├── .github/workflows/
│   ├── release-cli.yml             # Builds Windows/Linux `lns` binaries on `v*` tags
│   └── zizmor.yml                  # Pedantic GitHub Actions security audit
└── tests/
    └── test_features.py            # Synthetic feature, PDAL, LightGBM, and laspy tests
```

## Development

```bash
pixi run test   # Run pytest suite
pixi run lint   # Run ruff linter
```
