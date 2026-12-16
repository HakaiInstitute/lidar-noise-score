# `lns` — LiDAR Noise Scorer CLI

A standalone, zero-dependency Rust CLI (`lns` / `lns.exe`) that scores aerial LiDAR `.las`/`.laz` tiles with an exported LightGBM model JSON, writes a standard LAS 1.4 `float32` **`NoiseProb`** ExtraBytes VLR (`LASF_Spec`, Record ID `4`), and classifies points at or above the model's `recommended_threshold` as ASPRS Class `7` (low noise) or `18` (high noise) by default, while preserving the original file's header, CRS/WKT VLRs, offsets/scales, point format, and existing extra dimensions (such as Riegl `Reflectance`, `Amplitude`, `Deviation`, and `Pulse width`).

No Python, Conda/Pixi, PDAL, or Docker installation is required to run `lns`.

---

## Quick Start

Download the release binary (`lns-windows-x86_64.exe` or `lns-linux-x86_64`) and matching `model.json.gz` (or plain `model.json`) from the repository's **GitHub Releases** page.

### Score a folder of LAZ tiles (Windows PowerShell)

```powershell
# Adds NoiseProb ExtraBytes VLR and classifies points >= model's recommended_threshold as Class 7 / 18
.\lns.exe score C:\data\tiles --model C:\models\model.json.gz --out-dir C:\data\scored

# Override the classification threshold (instead of using the model's recommended_threshold)
.\lns.exe score C:\data\tiles -m C:\models\model.json.gz -o C:\data\scored --classify-threshold 0.5

# Score only: write NoiseProb ExtraBytes VLR without modifying Classification
.\lns.exe score C:\data\tiles -m C:\models\model.json.gz -o C:\data\scored --score-only

# Resumable batch run (skip already-scored tiles) with explicit thread cap
.\lns.exe score C:\data\tiles -m C:\models\model.json.gz -o C:\data\scored --skip-existing --threads 8

# High-throughput server run: 3 concurrent tile workers, exact early-exit, and per-stage timings
./lns-linux-x86_64 score /data/tiles -m model.json.gz -o /data/scored --threads 16 --tile-workers 3 --early-exit 0.005 --timings
```

### Print version & inspect a model bundle

```powershell
.\lns.exe --version
.\lns.exe info C:\models\model.json.gz
```

---

## Commands & Options

### `lns score <INPUTS>... -m <MODEL> -o <OUT_DIR>`

| Flag | Default | Description |
|---|---|---|
| `<INPUTS>...` | *(required)* | One or more `.las`/`.laz` files or directories containing tiles |
| `-m, --model <PATH>` | *(required)* | Path to exported LightGBM model (`.json.gz` or plain `.json`, v1/v2 auto-detected) |
| `-o, --out-dir <DIR>` | *(required)* | Output directory for scored LAS/LAZ files |
| `--buffer <METERS>` | `20.0` | Distance pulled from touching neighbor tiles to prevent tile-edge artifacts (`0` to disable) |
| `--cluster-tolerance <METERS>` | `2.0` | Euclidean clustering tolerance for `log_cluster_size` (must match training) |
| `--classify-threshold <PROB>` | model's `recommended_threshold` | Override the probability threshold for overwriting `Classification` with `7` (`RoughHAG <= 0`) or `18` (`RoughHAG > 0`) for `NoiseProb >= threshold` |
| `--score-only` | `false` | Write only the `NoiseProb` ExtraBytes VLR without modifying `Classification` (conflicts with `--classify-threshold`) |
| `-r, --recursive` | `false` | Recurse into subdirectories when an input is a directory |
| `--skip-existing` | `false` | Skip tiles whose output file already exists in `--out-dir` |
| `--threads <N>` | all CPUs | Cap Rayon worker threads |
| `--tile-workers <N>` | `1` | Process `N` tiles concurrently to overlap LAZ I/O and serial phases (e.g. `2`–`3` on multi-core servers) |
| `--subtile-size <METERS>` | `300.0` | Internal overlapping spatial sub-tile span for large tiles (`0` to disable) |
| `--early-exit <PROB>` | *(none)* | Exact provable early-exit cutoff (e.g. `0.005`): skips remaining trees once guaranteed below `<PROB>` (zero false negatives) |
| `-q, --quiet` | `false` | Suppress progress bar and summary messages |
| `--timings` | `false` | Print per-stage timing breakdown for each tile and a batch summary |

### Global Flags

- `-V, --version`: Print the installed `lns` version (stamped with the git release tag on CI builds).

### `lns info <MODEL>`

Prints fold count, total trees, expected feature count (`49`), and recommended threshold from `model.json.gz` (or plain `model.json`).

### `lns extract <INPUT> -o <OUTPUT.csv>`

Extracts all 49 features for a single LAS/LAZ tile to CSV (useful for feature inspection or verifying Rust/Python parity). Supports `--cluster-tolerance <METERS>` and `--threads <N>`.

---

## How Neighbor-Tile Buffering & Sub-Tiling Work

Scoring contiguous tiles in isolation causes points near tile borders to have artificially low neighbor density and smaller cluster sizes. When you pass a directory of tiles with `--buffer 20` (default):

1. `lns` reads only LAS headers to build a 2D `rstar` bounding-box index (milliseconds for hundreds of tiles).
2. For each tile, it loads the core tile plus a 20 m strip from any touching neighbors. If the tile's XY span exceeds `--subtile-size` (default `300` m), it computes `intensity_z_swath` across the full tile and scores overlapping 300 m sub-tiles (with 20 m buffers) so k-d trees, SMRF grids, and cluster sizes stay cache-friendly and aligned with training patches.
3. All 49 features (SMRF HAG, 2-pass ELM, Euclidean clusters, k-NN/radius density, 3D covariance eigenvalues, relative intensity, 5 m voxel cross-swath distance) and LightGBM inference run on **only the core tile's points**.
4. It writes the original tile out in bulk LAZ slabs with the `NoiseProb` ExtraBytes VLR appended (or updated in-place if `NoiseProb` already exists).

## Performance Tuning

- **Single refit model:** Models trained with `--refit` (default in `03_train.py`) and exported with `06_export_model.py` contain 1 full-data booster (~200–300 trees) instead of 5 CV folds (~1,350 trees) for ~5× faster inference.
- **Concurrent tile workers (`--tile-workers N`):** Processing 2–3 tiles concurrently overlaps LAZ I/O and single-threaded phases over the shared Rayon thread pool, with live per-worker progress bars showing each worker's active tile, sub-tile, and compute stage.
- **Exact early-exit (`--early-exit 0.005`):** Uses exact per-tree leaf upper bounds to stop evaluating remaining trees once a point is mathematically guaranteed to stay below the cutoff (zero false negatives on points `>= cutoff`).
- **Profiling (`--timings`):** Prints per-stage timings (`read`, `meta_grid`, `elm`, `smrf`, `cluster`, `extra`, `knn_build`, `knn_cov`, `radius`, `xswath`, `predict`, `write`) for each tile and a batch summary.

---

## Viewing `NoiseProb` in CloudCompare / QGIS

- **CloudCompare:** Open a scored `.laz` (ensure extra dimensions are checked in the LAS dialog and accept Global Shift). In **Properties → Scalar Fields → Active**, select **`NoiseProb`**, or run **Edit → Scalar fields → Filter by Value → Split** (e.g., `0.3` to `1.0`) to toggle noise candidates over the terrain.
- **QGIS:** Open the scored `.laz` and style the point cloud layer by **Attribute by Ramp → `NoiseProb`**.

---

## Building & Testing From Source

Requires a standard Rust toolchain (`rustup`). All dependencies are pure Rust. The crate is not published to crates.io (`publish = false`).

```bash
cd rust
cargo test --release
cargo build --release
# Output binary: target/release/lns (or target/release/lns.exe on Windows)
```

Pre-built binaries for Windows (`x86_64`) and Linux (`x86_64`) targeting `x86-64-v3` (AVX2 + FMA) are built automatically by [`.github/workflows/release-cli.yml`](../.github/workflows/release-cli.yml) when a `v*` tag is pushed or triggered manually via **Actions → Build CLI Binaries**.
