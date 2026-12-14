# lidar-noise-ml

Automatic noise labelling (ASPRS Class 7 Low Noise / Class 18 High Noise) for aerial LiDAR point clouds using **PDAL + Python + LightGBM**, with first-class support for streaming spatial patches directly from **COPC** assets in the Hakai STAC catalog (`https://hive.hakai.org/stac`).

## Why this design?

1. **Streams COPC patches over HTTP (no 150 GB downloads):** `aco-surveys` COPCs on `hive.hakai.org` range from ~0.7 GB to >150 GB. `readers.copc` fetches buffered spatial patches (e.g., `100 m × 100 m` core + `20 m` edge buffer) sampled strictly inside each survey's `proj:geometry` polygon.
2. **Handles uncalibrated intensities + Riegl extra dimensions:** Raw `Intensity` is converted into flight-line robust z-scores (`PointSourceId`) and 2D local neighborhood ratios/z-scores (`5 m` and `20 m` cells). When present in a COPC, Riegl waveform/calibration dimensions (`Reflectance`, `Amplitude`, `Deviation`, `Pulse width`, `ScanChannel`) are automatically included and gracefully degrade to `NaN` (handled natively by LightGBM) when absent.
3. **Handles ground-biased archive labels (2-stage workflow):**
   - **Stage 1 (`--mode ground-band`):** Trains on existing archive labels restricted to the ground/below-ground band (`rough_hag < 1.5 m` or flagged Class 7), where historical QC reliably flagged noise without poisoning negatives with unflagged high noise.
   - **Stage 2 (`--mode full` + active learning):** Uses `scripts/05_active_learning_qa.py` to export high-probability *unflagged* noise candidates as compact LAZ patches with a `NoiseProb` ExtraBytes dimension for fast review in CloudCompare/QGIS, then retrains across the full vertical column (Class 7 + Class 18).

## Setup

Uses [Pixi](https://pixi.sh/) so native `pdal`, `python-pdal`, and `lightgbm` (`libomp`) install cleanly on macOS arm64 and Linux:

```bash
pixi install
pixi run test
```

## Quickstart Workflow

### 1. Inspect 2024+ COPC surveys in Hakai STAC

Note: In `https://hive.hakai.org/stac`, the `aco-release` COPC files live under the `aco-surveys` collection (`pointcloud` asset).

```bash
pixi run list-stac --since 2024-01-01 --out data/surveys_2024plus.parquet
```

### 2. Sample buffered COPC patches & extract features

Stream random interior patches from 2024+ surveys, run the PDAL pre-pass (`filters.cluster`, `filters.elm`, rough `filters.smrf` + `filters.hag_nn`), extract multi-scale geometric + relative-intensity + cross-swath features, crop the 20 m buffer, and save feature shards:

```bash
pixi run sample \
  --since 2024-01-01 \
  --max-surveys 15 \
  --patches-per-survey 4 \
  --patch-size 100 \
  --buffer 20 \
  --out-dir data/patches
```

You can also extract features from local `.las`/`.laz`/`.copc.laz` tiles:

```bash
pixi run sample --local-glob "data/clean_tiles/*.laz" --out-dir data/clean_patches
```

### 3. Train LightGBM noise classifier

**Stage 1 (using existing ground-biased archive labels):**

```bash
pixi run train \
  --patches-dir data/patches \
  --mode ground-band \
  --hag-max 1.5 \
  --out-dir models/stage1_ground_band
```

**Stage 2 (on fully cleaned tiles covering Class 7 + Class 18):**

```bash
pixi run train \
  --patches-dir data/clean_patches \
  --mode full \
  --out-dir models/stage2_full
```

Cross-validation always groups by **survey ID** (`GroupKFold`) so points from the same flight never leak across train/validation splits.

### 4. Predict & write `NoiseProb` for QA (or flag classes directly)

On a local LAZ/COPC file:

```bash
pixi run predict \
  --model models/stage1_ground_band/model.joblib \
  --input path/to/tile.laz \
  --output outputs/tile_scored.laz \
  --threshold 0.75
```

Or directly on a bounding box from a STAC survey COPC:

```bash
pixi run predict \
  --model models/stage1_ground_band/model.joblib \
  --survey-id 26_4061_02 \
  --bounds 510000 5541000 510250 5541250 \
  --output outputs/26_4061_02_patch_scored.laz
```

### 5. Active-learning QA export

Find the highest-probability **unflagged** noise candidates across scored patches and export compact review LAZ clips (with `NoiseProb` ExtraBytes) for quick cleanup in CloudCompare/QGIS:

```bash
pixi run qa-export \
  --model models/stage1_ground_band/model.joblib \
  --survey-id 26_4061_02 \
  --patches 6 \
  --min-prob 0.4 \
  --out-dir outputs/qa_review
```

## Feature Set Summary

| Group | Features |
|---|---|
| **Return / Scan** | `ret_num`, `num_ret`, `ret_ratio`, `is_last_ret`, `is_single_ret`, `abs_scan_angle`, `edge_of_flight_line`, `scan_channel` |
| **Relative Intensity** | `intensity_zero`, `intensity_z_swath` (per `PointSourceId`), `I_ratio_c5/c20`, `I_local_z_c5/c20` |
| **Optional Riegl Dims** | `reflectance`, `reflectance_local_z_c20`, `amplitude`, `deviation`, `deviation_local_z_c20`, `pulse_width` (`NaN` if absent) |
| **Elevation / Rough HAG** | `rough_hag` (fresh SMRF), `is_elm_low`, `dz_p05/p50/p95` in `5 m` and `20 m` 2D grid cells |
| **Cluster & k-NN Density** | `log_cluster_size` (`filters.cluster`), `d_k1`, `d_k5`, `d_k15`, `d_k31`, `d_ratio_31_5`, `d_mean_15`, `n_neighbors_r1`, `n_neighbors_r4` |
| **Multi-Scale 3D Geometry** | `planarity`, `linearity`, `sphericity`, `verticality`, `surface_variation` at `k = 10` and `k = 32` |
| **Cross-Swath Overlap** | `cross_swath_d3d` (3D distance to nearest point from a different `PointSourceId` inside 2D overlap) |
