# Development

This guide covers the Python training pipeline and building or releasing the `lns` CLI. For using `lns`, see the [README](README.md).

## Setup

Requires [Pixi](https://pixi.sh/) (`linux-64` or `osx-arm64`). Pixi provides PDAL, python-pdal, LightGBM, and the other dependencies.

```bash
git clone https://github.com/HakaiInstitute/lidar-noise-score.git
cd lidar-noise-score
pixi install
pixi run test
```

The default STAC catalog (`https://hive.hakai.org/stac`, collection `aco-surveys`) is only reachable from the Hakai network. Use `--stac-url`/`--collection` to point at another catalog, or `--local-glob`/`--input` to work with local files.

## Design

- **Patch streaming:** COPC files are read over HTTP range requests, so only small buffered patches (e.g. 150 m core + 20 m buffer) are downloaded. The buffer is cropped after feature extraction so tile edges don't look like sparse noise.
- **No label leakage:** Existing classes are copied to `OrigClass` and reset before ground/HAG filters run, so training and inference compute identical features.
- **Calibration-free intensity:** Intensity is used as per-swath and local z-scores and ratios, not raw values. Riegl dimensions (`Reflectance`, `Amplitude`, `Deviation`, `Pulse width`) are used when present and left as `NaN` otherwise.
- **Two-stage training:** Archive noise labels are mostly reliable near the ground. Stage 1 trains only in that band (`--mode ground-band`). An active-learning QA pass then produces cleaned tiles for a Stage 2 model covering the whole vertical column (`--mode full`).

## Training workflow

Run any command with `--help` to see all of its options.

```bash
# 1. List available COPC surveys
pixi run list-stac --since 2024-01-01 --out data/surveys.parquet

# 2. Sample buffered patches and extract features to Parquet (resumable)
pixi run sample --since 2024-01-01 --max-surveys 30 --patches-per-survey 6 \
  --patch-size 150 --out-dir data/patches

# 3. Train Stage 1 on ground-band archive labels
pixi run train --patches-dir data/patches --mode ground-band --out-dir models/stage1

# 4. Export high-probability unflagged points for manual QA review
pixi run qa-export --model models/stage1/model.joblib --survey-id <SURVEY_ID> \
  --out-dir outputs/qa_review

# 5. Re-extract features from cleaned tiles and train Stage 2 on the full column
pixi run sample --local-glob "data/clean_tiles/*.laz" --clean-keep-frac 0.5 \
  --out-dir data/clean_patches
pixi run train --patches-dir data/clean_patches --mode full --out-dir models/stage2

# 6. Score a tile with Python (add --threshold 0.75 to also write Class 7/18)
pixi run predict --model models/stage2/model.joblib \
  --input tile.laz --output outputs/tile_scored.laz
```

Notes:

- **Sampling** puts 75% of patches near noise hotspots, found with a coarse COPC probe, and 25% at random. Pass `--no-prioritize-noise` for uniform sampling. Per-survey label counts are written to `<out-dir>/manifest.csv`.
- **Training** uses `StratifiedGroupKFold` grouped by survey, caps positives per survey (`--max-pos-per-survey`), and fits a single full-data `--refit` model after CV for faster `lns` inference. It writes `model.joblib`, `metrics.json`, `fold_metrics.csv`, and `feature_importances.csv`. Add `--include-withheld` if your QC used the LAS Withheld bit.
- **QA review:** Open the `*_qa.laz` clips in CloudCompare or QGIS and colour them by `NoiseProb`. Mark missed noise as Class 7 (low) or 18 (high), then save the cleaned tiles to `data/clean_tiles/`. Repeat steps 4–5 if needed.
- **Python prediction output** adds `NoiseProb`, `RoughHAG`, and `OrigClass` as extra dimensions. With `--threshold`, points at or above the threshold become Class 7 where `RoughHAG <= 0` and Class 18 otherwise. Start from `best_f1_threshold` in `metrics.json`.
- **Remote scoring:** `predict` can also score a bounding box straight from STAC with `--survey-id <ID> --bounds XMIN YMIN XMAX YMAX`.

## Exporting a model for `lns`

```bash
pixi run export-model --model models/stage2/model.joblib --output models/stage2/model.json.gz
```

This flattens the LightGBM model into a compact gzipped JSON that `lns` reads (trimming any post-early-stopping trees at `best_iteration_`). Plain `.json` output also works.

- `--export-mode auto` *(default)*: exports the single full-data `--refit` booster if present in `model.joblib` (~5× smaller file and ~5× faster inference in `lns`), otherwise exports all CV folds.
- `--export-mode refit`: requires `refit_model` and exports only that single booster.
- `--export-mode ensemble`: exports all CV fold boosters (optionally capped with `--max-folds N`).

## Features

The Python (`src/lidar_noise/features.py`) and Rust (`rust/src/features.rs`) implementations share the same 49-column schema. `FEATURE_COLUMNS` in `features.py` is the authoritative list. Use `lns extract tile.laz -o features.csv` to check that the two implementations agree.

| Group | Examples |
|---|---|
| Return / scan | `ret_num`, `num_ret`, `ret_ratio`, `abs_scan_angle`, `edge_of_flight_line`, `scan_channel` |
| Relative intensity | `intensity_z_swath`, `I_ratio_c5`, `I_local_z_c20` |
| Riegl (optional) | `reflectance`, `amplitude`, `deviation`, `pulse_width` (+ local z-scores) |
| Elevation | `rough_hag`, `is_elm_low`, `dz_p05/p50/p95` at 5 m and 20 m cells |
| Density / clusters | `log_cluster_size`, `d_k1`…`d_k31`, `n_neighbors_r1/r4` |
| 3D geometry | planarity, linearity, sphericity, verticality, surface variation at k = 10 and 32 |
| Cross-swath | `cross_swath_d3d` (distance to nearest point from another flight line) |

## Repository layout

```text
src/lidar_noise/   Python package (STAC, features, dataset, model, inference)
scripts/           CLI entry points wired to `pixi run` tasks
rust/              Standalone `lns` scoring CLI
tests/             pytest suite
```

## Testing, linting, and benchmarking

```bash
pixi run test   # pytest
pixi run lint   # ruff
cd rust && cargo test --release
cd rust && cargo run --release --example bench_pipeline
```

## Releasing

Pushing a `v*` tag runs `.github/workflows/release-cli.yml`. It tests the Rust crate, builds AVX2/FMA (`x86-64-v3`) Windows and Linux binaries, and attaches them to a GitHub Release. The tag is stamped into `lns --version`.

```bash
git tag v0.1.2
git push --tags
# Once the workflow finishes, attach the exported model:
gh release upload v0.1.2 models/stage2/model.json.gz
```
