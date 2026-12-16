# lidar-noise-score

Automatic noise detection for aerial LiDAR point clouds.

`lns` is a standalone command-line tool that scores every point in your LAS/LAZ tiles with a machine-learned noise probability, writes `NoiseProb` as an extra dimension (viewable in CloudCompare or QGIS), and reclassifies likely noise as **ASPRS Class 7 (Low Noise)** or **Class 18 (High Noise)** using the model's recommended threshold.

- **Single binary:** no Python, PDAL, or other installs needed. Runs on Windows and Linux; other platforms can build from source.
- **Preserves metadata:** the original header, CRS, point format, and extra dimensions (including Riegl `Reflectance`, `Amplitude`, `Deviation`, `Pulse width`) are kept. Pass `--score-only` to add `NoiseProb` without modifying `Classification`.
- **Tile-aware:** when scoring a folder of adjacent tiles, `lns` pulls a buffer of points from neighbouring tiles so tile edges aren't mistaken for sparse noise.
- **Parallel:** uses every CPU core by default.

## Install

Download the binary for your platform (`lns-windows-x86_64.exe` or `lns-linux-x86_64`, targeting x86-64-v3 / AVX2 CPUs from ~2013+) and a trained `model.json.gz` from the [GitHub Releases](https://github.com/HakaiInstitute/lidar-noise-score/releases) page.

On other platforms, build from source with a [Rust toolchain](https://rustup.rs/):

```bash
cd rust
cargo build --release   # binary at rust/target/release/lns
```

## Usage

```bash
# Score and classify every tile using the model's recommended threshold (adds NoiseProb + Class 7 / 18)
lns score tiles/ --model model.json.gz --out-dir scored/

# Override the classification threshold
lns score tiles/ -m model.json.gz -o scored/ --classify-threshold 0.5

# Score only: write NoiseProb without modifying Classification
lns score tiles/ -m model.json.gz -o scored/ --score-only

# Resume an interrupted run and limit CPU use
lns score tiles/ -m model.json.gz -o scored/ --skip-existing --threads 8

# High-throughput batch run with concurrent tile workers, exact early-exit, and timings
lns score tiles/ -m model.json.gz -o scored/ --threads 16 --tile-workers 3 --early-exit 0.005 --timings

# Show model details (fold count, trees, recommended threshold)
lns info model.json.gz
```

By default, points with `NoiseProb` at or above the model's `recommended_threshold` (or `--classify-threshold`) become Class 7 at or below the estimated ground surface and Class 18 above it. A higher threshold gives fewer false positives; a lower one flags more candidates for manual review. Use `--score-only` to write `NoiseProb` without changing `Classification`.

See [rust/README.md](rust/README.md) for every option.

## Viewing results

- **CloudCompare:** open the scored `.laz` with extra dimensions enabled, then set the active scalar field to `NoiseProb`. To isolate noise candidates, use *Edit → Scalar fields → Filter by Value* (e.g. 0.5–1.0).
- **QGIS:** style the point cloud layer by *Attribute by Ramp* on `NoiseProb`.

## How it works

Each point is described by 49 features computed from its neighbourhood:

- return number and scan angle
- intensity relative to its flight line and surroundings, so no intensity calibration is needed
- height above a freshly estimated ground surface
- local point density and cluster size
- 3D shape, separating wires and roofs from scattered points
- agreement with overlapping flight lines
- Riegl waveform attributes, when present

A LightGBM model trained on labelled survey data turns those features into a noise probability.

Models are trained and exported with the Python pipeline in this repository. See [DEVELOPMENT.md](DEVELOPMENT.md) to train your own model or contribute.

## License

[MIT](LICENSE)
