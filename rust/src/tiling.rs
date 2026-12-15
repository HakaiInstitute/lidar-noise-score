//! Spatial tile indexing (`rstar`), spatial sub-tiling, and buffered batch scoring across LAS/LAZ tiles.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressState, ProgressStyle};
use rstar::{RTree, RTreeObject, AABB};
use walkdir::WalkDir;

use crate::features::{
    compute_intensity_z_swath, extract_features_with_progress, FeatureParams, FeatureTimings,
};
use crate::las_io::{
    read_buffered_tile, read_tile_bounds, write_noise_prob_las, PointCloud, TileBounds,
};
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
    /// Number of tiles processed concurrently (overlaps LAZ I/O and single-threaded phases).
    pub tile_workers: usize,
    /// Maximum XY span (m) per internal sub-tile (`0.0` disables sub-tiling).
    pub subtile_size: f64,
    /// Optional mathematically exact early-exit probability cutoff (e.g. `Some(0.005)`).
    pub early_exit_prob: Option<f32>,
}

impl Default for ScoreOptions {
    fn default() -> Self {
        Self {
            buffer_m: 20.0,
            skip_existing: false,
            classify_threshold: None,
            feature_params: FeatureParams::default(),
            quiet: false,
            timings: false,
            tile_workers: 1,
            subtile_size: 300.0,
            early_exit_prob: None,
        }
    }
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

/// Format a duration cleanly for ETA display (never overflows into absurd year counts).
fn format_eta(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m{:02}s", secs / 60, secs % 60)
    } else if secs < 86_400 {
        format!("{}h{:02}m", secs / 3600, (secs % 3600) / 60)
    } else {
        format!("{}d{:02}h", secs / 86_400, (secs % 86_400) / 3600)
    }
}

fn format_points_compact(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", (n as f64) / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.1}M", (n as f64) / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}k", (n as f64) / 1e3)
    } else {
        format!("{n}")
    }
}

/// Shared point-weighted progress counters for stable cumulative ETA calculation.
struct BatchPointTracker {
    total_points: u64,
    scored_points: AtomicU64,
    skipped_points: AtomicU64,
}

impl BatchPointTracker {
    fn new(total_points: u64) -> Self {
        Self {
            total_points,
            scored_points: AtomicU64::new(0),
            skipped_points: AtomicU64::new(0),
        }
    }

    fn add_scored(&self, n: u64) {
        self.scored_points.fetch_add(n, Ordering::Relaxed);
    }

    fn add_skipped(&self, n: u64) {
        self.skipped_points.fetch_add(n, Ordering::Relaxed);
    }
}

/// Score a buffered `PointCloud` (first `core_count` points), automatically partitioning large
/// tiles into overlapping spatial sub-tiles when XY extent exceeds `opts.subtile_size`.
pub fn score_buffered_cloud(
    cloud: &PointCloud,
    core_count: usize,
    model: &NoiseModel,
    opts: &ScoreOptions,
) -> (Vec<f32>, Vec<f32>, FeatureTimings, Duration) {
    score_buffered_cloud_with_progress(cloud, core_count, model, opts, None, None, "")
}

fn score_buffered_cloud_with_progress(
    cloud: &PointCloud,
    core_count: usize,
    model: &NoiseModel,
    opts: &ScoreOptions,
    worker_pb: Option<&ProgressBar>,
    tracker: Option<&BatchPointTracker>,
    tile_label: &str,
) -> (Vec<f32>, Vec<f32>, FeatureTimings, Duration) {
    if core_count == 0 {
        return (
            Vec::new(),
            Vec::new(),
            FeatureTimings::default(),
            Duration::ZERO,
        );
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..core_count {
        let xi = cloud.x[i];
        let yi = cloud.y[i];
        if xi < min_x {
            min_x = xi;
        }
        if xi > max_x {
            max_x = xi;
        }
        if yi < min_y {
            min_y = yi;
        }
        if yi > max_y {
            max_y = yi;
        }
    }

    let span_x = max_x - min_x;
    let span_y = max_y - min_y;

    // Single-shot fast path if tile already fits within one sub-tile (or sub-tiling is disabled)
    if opts.subtile_size <= 0.0
        || (span_x <= opts.subtile_size && span_y <= opts.subtile_size)
    {
        if let Some(pb) = worker_pb {
            // Steps: read (1) + features/predict (1) + write (1) = 3
            pb.set_length(3);
            pb.set_position(1);
        }
        let stage_cb = |stage: &str| {
            if let Some(pb) = worker_pb {
                pb.set_message(format!("{tile_label} · {stage}"));
            }
        };
        let (feats, ft) = extract_features_with_progress(
            cloud,
            core_count,
            &opts.feature_params,
            None,
            worker_pb.map(|_| &stage_cb as &dyn Fn(&str)),
        );
        if let Some(pb) = worker_pb {
            pb.set_message(format!("{tile_label} · predict"));
        }
        let t_pred = Instant::now();
        let probs = model.predict_proba_columns_with_early_exit(
            &feats.columns,
            core_count,
            opts.early_exit_prob,
        );
        let pred_dur = t_pred.elapsed();
        if let Some(pb) = worker_pb {
            pb.set_position(2);
        }
        if let Some(tr) = tracker {
            tr.add_scored(core_count as u64);
        }
        let hag = feats.rough_hag()[..core_count].to_vec();
        return (probs, hag, ft, pred_dur);
    }

    // Spatial sub-tiling path for large tiles (e.g. 1 km x 1 km -> overlapping 300m sub-tiles)
    if let Some(pb) = worker_pb {
        pb.set_message(format!("{tile_label} · partitioning subtiles"));
    }
    let t_swath = Instant::now();
    let full_swath_z =
        compute_intensity_z_swath(&cloud.intensity, &cloud.point_source_id, core_count);
    let swath_dur = t_swath.elapsed();

    let cell = opts.subtile_size;
    let inv_cell = 1.0 / cell;
    let sub_buf = opts.buffer_m.max(20.0);

    // Bucket all points into the sub-tile grid so buffer gathering only touches 3x3 adjacent cells
    let mut core_cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut all_cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for i in 0..cloud.len() {
        let cx = ((cloud.x[i] - min_x) * inv_cell).floor() as i64;
        let cy = ((cloud.y[i] - min_y) * inv_cell).floor() as i64;
        all_cells.entry((cx, cy)).or_default().push(i);
        if i < core_count {
            core_cells.entry((cx, cy)).or_default().push(i);
        }
    }

    let mut cell_keys: Vec<(i64, i64)> = core_cells.keys().copied().collect();
    cell_keys.sort_unstable();
    let n_subtiles = cell_keys.len();

    if let Some(pb) = worker_pb {
        // Steps: read (1) + n_subtiles + write (1)
        pb.set_length((n_subtiles + 2) as u64);
        pb.set_position(1);
    }

    let mut probs = vec![0.0f32; core_count];
    let mut core_hag = vec![0.0f32; core_count];
    let mut total_ft = FeatureTimings::default();
    total_ft.meta_grid += swath_dur;
    let mut total_pred = Duration::ZERO;

    for (sub_idx, (cx, cy)) in cell_keys.into_iter().enumerate() {
        let core_indices = &core_cells[&(cx, cy)];
        let sub_core_n = core_indices.len();

        let x0 = min_x + (cx as f64) * cell - sub_buf;
        let x1 = min_x + ((cx + 1) as f64) * cell + sub_buf;
        let y0 = min_y + (cy as f64) * cell - sub_buf;
        let y1 = min_y + ((cy + 1) as f64) * cell + sub_buf;

        let mut sub_cloud = PointCloud::with_optional_like(sub_core_n + sub_core_n / 3, cloud);
        let mut sub_swath_z = Vec::with_capacity(sub_core_n);

        // First push this sub-tile's core points (indices 0..sub_core_n)
        for &idx in core_indices {
            sub_cloud.push_from(cloud, idx);
            sub_swath_z.push(full_swath_z[idx]);
        }

        // Next push buffer points from the 3x3 surrounding grid cells within `sub_buf`
        for ox in -1..=1i64 {
            for oy in -1..=1i64 {
                let Some(cand) = all_cells.get(&(cx + ox, cy + oy)) else {
                    continue;
                };
                if ox == 0 && oy == 0 {
                    // Only non-core points in this cell weren't added above
                    for &idx in cand {
                        if idx >= core_count {
                            let xi = cloud.x[idx];
                            let yi = cloud.y[idx];
                            if xi >= x0 && xi <= x1 && yi >= y0 && yi <= y1 {
                                sub_cloud.push_from(cloud, idx);
                            }
                        }
                    }
                } else {
                    for &idx in cand {
                        let xi = cloud.x[idx];
                        let yi = cloud.y[idx];
                        if xi >= x0 && xi <= x1 && yi >= y0 && yi <= y1 {
                            sub_cloud.push_from(cloud, idx);
                        }
                    }
                }
            }
        }

        let sub_num = sub_idx + 1;
        let stage_cb = |stage: &str| {
            if let Some(pb) = worker_pb {
                pb.set_message(format!(
                    "{tile_label} · subtile {sub_num}/{n_subtiles} · {stage}"
                ));
            }
        };
        let (feats, ft) = extract_features_with_progress(
            &sub_cloud,
            sub_core_n,
            &opts.feature_params,
            Some(&sub_swath_z),
            worker_pb.map(|_| &stage_cb as &dyn Fn(&str)),
        );
        total_ft.add_assign(&ft);

        if let Some(pb) = worker_pb {
            pb.set_message(format!(
                "{tile_label} · subtile {sub_num}/{n_subtiles} · predict"
            ));
        }
        let t_pred = Instant::now();
        let sub_probs = model.predict_proba_columns_with_early_exit(
            &feats.columns,
            sub_core_n,
            opts.early_exit_prob,
        );
        total_pred += t_pred.elapsed();

        let sub_hag = feats.rough_hag();
        for (local_i, &orig_idx) in core_indices.iter().enumerate() {
            probs[orig_idx] = sub_probs[local_i];
            core_hag[orig_idx] = sub_hag[local_i];
        }

        if let Some(pb) = worker_pb {
            pb.set_position((sub_num + 1) as u64);
        }
        if let Some(tr) = tracker {
            tr.add_scored(sub_core_n as u64);
        }
    }

    (probs, core_hag, total_ft, total_pred)
}

#[allow(clippy::too_many_arguments)]
fn process_one_tile(
    tile: &IndexedTile,
    indexed_len: usize,
    rtree: &RTree<IndexedTile>,
    out_dir: &Path,
    model: &NoiseModel,
    opts: &ScoreOptions,
    mp: &MultiProgress,
    overall_pb: &ProgressBar,
    worker_pb: &ProgressBar,
    tracker: &BatchPointTracker,
) -> Result<TileScoreReport> {
    let file_name = tile
        .path
        .file_name()
        .expect("tile path has filename")
        .to_owned();
    let tile_label = file_name.to_string_lossy().into_owned();
    let out_path = out_dir.join(&file_name);

    worker_pb.reset();
    if opts.skip_existing && out_path.exists() {
        worker_pb.set_length(1);
        worker_pb.set_position(1);
        worker_pb.set_message(format!("{tile_label} · skipped"));
        tracker.add_skipped(tile.bounds.num_points);
        overall_pb.inc(1);
        return Ok(TileScoreReport {
            input: tile.path.clone(),
            output: out_path,
            n_points: tile.bounds.num_points as usize,
            n_neighbors_used: 0,
            n_above_recommended: 0,
            max_prob: 0.0,
            skipped: true,
            timings: TileTimings::default(),
        });
    }

    worker_pb.set_length(3);
    worker_pb.set_position(0);
    worker_pb.set_message(format!("{tile_label} · reading"));

    let neighbor_paths: Vec<&Path> = if opts.buffer_m > 0.0 && indexed_len > 1 {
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

    let pb_opt = (!opts.quiet).then_some(worker_pb);
    let (probs, core_hag, feat_timings, pred_dur) = score_buffered_cloud_with_progress(
        &cloud,
        core_count,
        model,
        opts,
        pb_opt,
        Some(tracker),
        &tile_label,
    );

    worker_pb.set_message(format!("{tile_label} · writing LAZ"));
    let t_write = Instant::now();
    write_noise_prob_las(
        &tile.path,
        &out_path,
        &probs,
        Some(&core_hag),
        opts.classify_threshold,
    )?;
    let write_dur = t_write.elapsed();
    worker_pb.set_position(worker_pb.length().unwrap_or(3));

    let tile_timings = TileTimings {
        read: read_dur,
        features: feat_timings,
        predict: pred_dur,
        write: write_dur,
    };

    if opts.timings && !opts.quiet {
        let f = &tile_timings.features;
        let _ = mp.println(format!(
            "[timings] {} ({} core / {} total pts): total={:.2}s | read={:.2}s meta_grid={:.2}s elm={:.2}s smrf={:.2}s cluster={:.2}s extra={:.2}s knn_build={:.2}s knn_cov={:.2}s radius={:.2}s xswath={:.2}s predict={:.2}s write={:.2}s",
            tile_label,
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

    overall_pb.inc(1);
    Ok(TileScoreReport {
        input: tile.path.clone(),
        output: out_path,
        n_points: core_count,
        n_neighbors_used: neighbor_paths.len(),
        n_above_recommended: n_above,
        max_prob: max_p,
        skipped: false,
        timings: tile_timings,
    })
}

/// Score a collection of LAS/LAZ tiles with automatic neighbor-tile buffering, optional spatial
/// sub-tiling, and optional tile-level concurrency, writing `NoiseProb` ExtraBytes VLRs to `out_dir`.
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

    let total_points: u64 = indexed.iter().map(|t| t.bounds.num_points).sum();
    let tracker = Arc::new(BatchPointTracker::new(total_points));

    let mp = if opts.quiet {
        MultiProgress::with_draw_target(ProgressDrawTarget::hidden())
    } else {
        MultiProgress::new()
    };

    let overall_pb = mp.add(ProgressBar::new(files.len() as u64));
    if !opts.quiet {
        let tr_eta = Arc::clone(&tracker);
        let tr_pts = Arc::clone(&tracker);
        let tr_rate = Arc::clone(&tracker);
        overall_pb.set_style(
            ProgressStyle::with_template(
                "{spinner:.green} [{elapsed_precise}] [{bar:36.cyan/blue}] {pos}/{len} tiles · {pts_done} (eta {eta_pts}, {pts_rate}) {msg}",
            )
            .unwrap()
            .with_key("pts_done", move |_state: &ProgressState, w: &mut dyn std::fmt::Write| {
                let scored = tr_pts.scored_points.load(Ordering::Relaxed);
                let skipped = tr_pts.skipped_points.load(Ordering::Relaxed);
                let done = (scored + skipped).min(tr_pts.total_points);
                let _ = write!(
                    w,
                    "{}/{} pts",
                    format_points_compact(done),
                    format_points_compact(tr_pts.total_points)
                );
            })
            .with_key("eta_pts", move |state: &ProgressState, w: &mut dyn std::fmt::Write| {
                let scored = tr_eta.scored_points.load(Ordering::Relaxed);
                let skipped = tr_eta.skipped_points.load(Ordering::Relaxed);
                let remaining = tr_eta.total_points.saturating_sub(scored + skipped);
                if remaining == 0 {
                    let _ = write!(w, "0s");
                    return;
                }
                let elapsed = state.elapsed().as_secs_f64();
                if scored == 0 || elapsed < 0.5 {
                    let _ = write!(w, "--");
                    return;
                }
                let rate = (scored as f64) / elapsed;
                let eta_s = ((remaining as f64) / rate).round() as u64;
                let _ = write!(w, "{}", format_eta(eta_s));
            })
            .with_key("pts_rate", move |state: &ProgressState, w: &mut dyn std::fmt::Write| {
                let scored = tr_rate.scored_points.load(Ordering::Relaxed);
                let elapsed = state.elapsed().as_secs_f64();
                if scored == 0 || elapsed < 0.5 {
                    let _ = write!(w, "-- pts/s");
                    return;
                }
                let rate = ((scored as f64) / elapsed).round() as u64;
                let _ = write!(w, "{} pts/s", format_points_compact(rate));
            })
            .progress_chars("=>-"),
        );
        overall_pb.enable_steady_tick(Duration::from_millis(120));
    }

    let n_workers = opts.tile_workers.max(1).min(indexed.len());
    let worker_style = ProgressStyle::with_template(
        "  {prefix:.bold.dim} {spinner:.cyan} [{elapsed_precise}] [{bar:18.yellow/dim}] {pos:>2}/{len:<2} {wide_msg}",
    )
    .unwrap()
    .progress_chars("=>-");

    let make_worker_pb = |worker_id: usize| {
        let pb = mp.add(ProgressBar::new(1));
        if !opts.quiet {
            pb.set_style(worker_style.clone());
            pb.set_prefix(format!("w{}", worker_id + 1));
            pb.set_message("starting...");
            pb.enable_steady_tick(Duration::from_millis(120));
        }
        pb
    };

    let reports = if n_workers <= 1 {
        let worker_pb = make_worker_pb(0);
        let mut out = Vec::with_capacity(indexed.len());
        for tile in &indexed {
            out.push(process_one_tile(
                tile,
                indexed.len(),
                &rtree,
                out_dir,
                model,
                opts,
                &mp,
                &overall_pb,
                &worker_pb,
                &tracker,
            )?);
        }
        worker_pb.finish_and_clear();
        out
    } else {
        let next_idx = AtomicUsize::new(0);
        let slots: Mutex<Vec<Option<Result<TileScoreReport>>>> =
            Mutex::new((0..indexed.len()).map(|_| None).collect());

        let worker_pbs: Vec<ProgressBar> = (0..n_workers).map(make_worker_pb).collect();

        std::thread::scope(|s| {
            let tracker_ref = tracker.as_ref();
            for worker_pb in &worker_pbs {
                s.spawn(|| {
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= indexed.len() {
                            break;
                        }
                        let res = process_one_tile(
                            &indexed[i],
                            indexed.len(),
                            &rtree,
                            out_dir,
                            model,
                            opts,
                            &mp,
                            &overall_pb,
                            worker_pb,
                            tracker_ref,
                        );
                        slots.lock().unwrap()[i] = Some(res);
                    }
                    worker_pb.finish_and_clear();
                });
            }
        });

        let mut out = Vec::with_capacity(indexed.len());
        for slot in slots.into_inner().unwrap() {
            out.push(slot.expect("every tile processed")?);
        }
        out
    };

    overall_pb.finish_with_message("done");
    Ok(reports)
}
