//! Spatial tile indexing (`rstar`) and buffered batch scoring across directories of LAS/LAZ tiles.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use indicatif::{ProgressBar, ProgressStyle};
use rstar::{RTree, RTreeObject, AABB};
use walkdir::WalkDir;

use crate::features::{extract_features_timed, FeatureParams, FeatureTimings};
use crate::las_io::{read_buffered_tile, read_tile_bounds, write_noise_prob_las, TileBounds};
use crate::model::NoiseModel;

#[derive(Debug, Clone)]
struct IndexedTile {
    idx: usize,
    path: PathBuf,
    bounds: TileBounds,
}

impl RTreeObject for IndexedTile {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners(
            [self.bounds.min_x, self.bounds.min_y],
            [self.bounds.max_x, self.bounds.max_y],
        )
    }
}

#[derive(Debug, Clone)]
pub struct ScoreOptions {
    pub buffer_m: f64,
    pub skip_existing: bool,
    pub classify_threshold: Option<f32>,
    pub feature_params: FeatureParams,
    pub quiet: bool,
    pub timings: bool,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct TileTimings {
    pub read: Duration,
    pub features: FeatureTimings,
    pub predict: Duration,
    pub write: Duration,
}

impl TileTimings {
    pub fn total(&self) -> Duration {
        self.read + self.features.total() + self.predict + self.write
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.read += other.read;
        self.features.add_assign(&other.features);
        self.predict += other.predict;
        self.write += other.write;
    }
}

#[derive(Debug, Clone)]
pub struct TileScoreReport {
    pub input: PathBuf,
    pub output: PathBuf,
    pub n_points: usize,
    pub n_neighbors_used: usize,
    pub n_above_recommended: usize,
    pub max_prob: f32,
    pub skipped: bool,
    pub timings: TileTimings,
}

/// Collect `.las` and `.laz` files from a mix of files and directories.
pub fn discover_las_files(inputs: &[PathBuf], recursive: bool) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for inp in inputs {
        if inp.is_file() {
            files.push(inp.clone());
        } else if inp.is_dir() {
            let max_depth = if recursive { usize::MAX } else { 1 };
            for entry in WalkDir::new(inp).max_depth(max_depth).into_iter().flatten() {
                if !entry.file_type().is_file() {
                    continue;
                }
                let p = entry.path();
                let is_las = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("las") || e.eq_ignore_ascii_case("laz"));
                if is_las {
                    files.push(p.to_path_buf());
                }
            }
        } else {
            bail!("Input path does not exist: {}", inp.display());
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

/// Score a collection of LAS/LAZ tiles with automatic neighbor-tile buffering and write
/// `NoiseProb` ExtraBytes VLR outputs into `out_dir`.
pub fn score_tiles_batch(
    files: &[PathBuf],
    out_dir: &Path,
    model: &NoiseModel,
    opts: &ScoreOptions,
) -> Result<Vec<TileScoreReport>> {
    if files.is_empty() {
        bail!("No .las/.laz files found to score.");
    }
    std::fs::create_dir_all(out_dir)?;

    // Step 1: Fast header-only scan to build the 2D tile R-tree for neighbor buffering
    let mut indexed = Vec::with_capacity(files.len());
    for (idx, path) in files.iter().enumerate() {
        let bounds = read_tile_bounds(path)?;
        indexed.push(IndexedTile {
            idx,
            path: path.clone(),
            bounds,
        });
    }
    let rtree = RTree::bulk_load(indexed.clone());

    let pb = if opts.quiet {
        ProgressBar::hidden()
    } else {
        let pb = ProgressBar::new(files.len() as u64);
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} tiles ({eta}) {msg}",
            )
            .unwrap()
            .progress_chars("=>-"),
        );
        pb
    };

    let mut reports = Vec::with_capacity(files.len());

    // Process tiles sequentially while Rayon saturates all cores *inside* each tile's KD-tree,
    // covariance, and LightGBM evaluation—keeping peak RAM bounded to 1 buffered tile at a time.
    for tile in &indexed {
        let file_name = tile
            .path
            .file_name()
            .expect("tile path has filename")
            .to_owned();
        let out_path = out_dir.join(&file_name);

        if opts.skip_existing && out_path.exists() {
            pb.set_message(format!("skipped {}", file_name.to_string_lossy()));
            pb.inc(1);
            reports.push(TileScoreReport {
                input: tile.path.clone(),
                output: out_path,
                n_points: tile.bounds.num_points as usize,
                n_neighbors_used: 0,
                n_above_recommended: 0,
                max_prob: 0.0,
                skipped: true,
                timings: TileTimings::default(),
            });
            continue;
        }

        pb.set_message(format!("scoring {}", file_name.to_string_lossy()));

        let neighbor_paths: Vec<&Path> = if opts.buffer_m > 0.0 && indexed.len() > 1 {
            let query_env = AABB::from_corners(
                [
                    tile.bounds.min_x - opts.buffer_m,
                    tile.bounds.min_y - opts.buffer_m,
                ],
                [
                    tile.bounds.max_x + opts.buffer_m,
                    tile.bounds.max_y + opts.buffer_m,
                ],
            );
            rtree
                .locate_in_envelope_intersecting(query_env)
                .filter(|nb| nb.idx != tile.idx)
                .map(|nb| nb.path.as_path())
                .collect()
        } else {
            Vec::new()
        };

        let t_read = Instant::now();
        let (cloud, core_count) = read_buffered_tile(&tile.path, &neighbor_paths, opts.buffer_m)?;
        let read_dur = t_read.elapsed();

        let (feats, feat_timings) =
            extract_features_timed(&cloud, core_count, &opts.feature_params);

        let t_pred = Instant::now();
        let probs = model.predict_proba_columns(&feats.columns, core_count);
        let pred_dur = t_pred.elapsed();
        let core_hag = &feats.rough_hag()[..core_count];

        let t_write = Instant::now();
        write_noise_prob_las(
            &tile.path,
            &out_path,
            &probs,
            Some(core_hag),
            opts.classify_threshold,
        )?;
        let write_dur = t_write.elapsed();

        let tile_timings = TileTimings {
            read: read_dur,
            features: feat_timings,
            predict: pred_dur,
            write: write_dur,
        };

        if opts.timings && !opts.quiet {
            let f = &tile_timings.features;
            pb.println(format!(
                "[timings] {} ({} core / {} total pts): total={:.2}s | read={:.2}s meta_grid={:.2}s elm={:.2}s smrf={:.2}s cluster={:.2}s extra={:.2}s knn_build={:.2}s knn_cov={:.2}s radius={:.2}s xswath={:.2}s predict={:.2}s write={:.2}s",
                file_name.to_string_lossy(),
                core_count,
                cloud.len(),
                tile_timings.total().as_secs_f64(),
                tile_timings.read.as_secs_f64(),
                f.meta_grid.as_secs_f64(),
                f.elm.as_secs_f64(),
                f.smrf_hag.as_secs_f64(),
                f.cluster.as_secs_f64(),
                f.extra_dims.as_secs_f64(),
                f.knn_build.as_secs_f64(),
                f.knn_cov.as_secs_f64(),
                f.radius.as_secs_f64(),
                f.cross_swath.as_secs_f64(),
                tile_timings.predict.as_secs_f64(),
                tile_timings.write.as_secs_f64(),
            ));
        }

        let thr = opts
            .classify_threshold
            .unwrap_or(model.recommended_threshold);
        let n_above = probs.iter().filter(|&&p| p >= thr).count();
        let max_p = probs.iter().copied().fold(0.0f32, f32::max);

        reports.push(TileScoreReport {
            input: tile.path.clone(),
            output: out_path,
            n_points: core_count,
            n_neighbors_used: neighbor_paths.len(),
            n_above_recommended: n_above,
            max_prob: max_p,
            skipped: false,
            timings: tile_timings,
        });
        pb.inc(1);
    }

    pb.finish_with_message("done");
    Ok(reports)
}
