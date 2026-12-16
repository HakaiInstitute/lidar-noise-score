use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use lidar_noise_score::features::{extract_features, FeatureParams, FEATURE_COLUMNS};
use lidar_noise_score::las_io::read_buffered_tile;
use lidar_noise_score::model::NoiseModel;
use lidar_noise_score::tiling::{
    discover_las_files, score_tiles_batch, ScoreOptions, TileTimings,
};

const VERSION: &str = match option_env!("LNS_VERSION") {
    Some(v) if !v.is_empty() => v,
    _ => env!("CARGO_PKG_VERSION"),
};

#[derive(Parser)]
#[command(
    name = "lns",
    version = VERSION,
    about = "Score and classify aerial LiDAR LAS/LAZ tiles with a LightGBM model, writing a NoiseProb ExtraBytes VLR."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Score one or more LAS/LAZ files or directories, adding a float32 `NoiseProb` ExtraBytes VLR
    /// and classifying noise as Class 7 (low) / 18 (high) using the model's recommended threshold by default.
    Score {
        /// Input .las/.laz files or directories containing tiles.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Path to exported LightGBM model (.json.gz or .json) from `scripts/06_export_model.py`.
        #[arg(short, long)]
        model: PathBuf,

        /// Output directory for scored LAS/LAZ tiles.
        #[arg(short, long)]
        out_dir: PathBuf,

        /// Buffer distance (m) pulled from touching neighbor tiles to avoid tile-edge artifacts (0 to disable).
        #[arg(long, default_value_t = 20.0)]
        buffer: f64,

        /// Euclidean clustering tolerance (m) for `log_cluster_size` (must match training).
        #[arg(long, default_value_t = 2.0)]
        cluster_tolerance: f64,

        /// Override the probability threshold for classifying points as Class 7 (low) / 18 (high)
        /// (defaults to the model's recommended_threshold).
        #[arg(long)]
        classify_threshold: Option<f32>,

        /// Score only: write the `NoiseProb` ExtraBytes VLR without modifying point Classification.
        #[arg(long, conflicts_with = "classify_threshold")]
        score_only: bool,

        /// Recurse into subdirectories when an input is a directory.
        #[arg(short, long)]
        recursive: bool,

        /// Skip tiles whose output file already exists in --out-dir.
        #[arg(long)]
        skip_existing: bool,

        /// Suppress progress bar output.
        #[arg(short, long)]
        quiet: bool,

        /// Print per-stage timing breakdown for each tile and a batch summary.
        #[arg(long)]
        timings: bool,

        /// Number of Rayon worker threads (defaults to all available CPUs).
        #[arg(long)]
        threads: Option<usize>,

        /// Number of tiles to process concurrently (overlaps LAZ I/O and serial phases).
        #[arg(long, default_value_t = 1)]
        tile_workers: usize,

        /// Internal spatial sub-tile span in meters for large tiles (0 to disable sub-tiling).
        #[arg(long, default_value_t = 300.0)]
        subtile_size: f64,

        /// Optional exact early-exit probability cutoff (e.g. 0.005) to skip remaining trees
        /// once a point is mathematically guaranteed to stay below this probability.
        #[arg(long)]
        early_exit: Option<f32>,
    },

    /// Inspect an exported model bundle (.json.gz or .json).
    Info {
        /// Path to exported LightGBM model (.json.gz or .json).
        model: PathBuf,
    },

    /// Extract all 49 features from a LAS/LAZ tile to CSV (useful for Rust/Python parity checks).
    Extract {
        /// Input .las/.laz file.
        input: PathBuf,

        /// Output CSV file path.
        #[arg(short, long)]
        output: PathBuf,

        /// Euclidean clustering tolerance (m).
        #[arg(long, default_value_t = 2.0)]
        cluster_tolerance: f64,

        /// Number of Rayon worker threads (defaults to all available CPUs).
        #[arg(long)]
        threads: Option<usize>,
    },
}

fn configure_threads(threads: Option<usize>) -> Result<()> {
    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n.max(1))
            .build_global()
            .context("Failed to configure Rayon thread pool")?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Score {
            inputs,
            model,
            out_dir,
            buffer,
            cluster_tolerance,
            classify_threshold,
            score_only,
            recursive,
            skip_existing,
            quiet,
            timings,
            threads,
            tile_workers,
            subtile_size,
            early_exit,
        } => {
            configure_threads(threads)?;

            let loaded_model = NoiseModel::from_json_path(&model)?;
            let effective_classify_threshold = if score_only {
                None
            } else {
                Some(classify_threshold.unwrap_or(loaded_model.recommended_threshold))
            };
            let files = discover_las_files(&inputs, recursive)?;
            if !quiet {
                match effective_classify_threshold {
                    Some(thr) => eprintln!(
                        "Loaded model ({} folds, {} trees, rec. threshold {:.4}); classifying at threshold {:.4} across {} tile(s)...",
                        loaded_model.folds.len(),
                        loaded_model.total_trees(),
                        loaded_model.recommended_threshold,
                        thr,
                        files.len()
                    ),
                    None => eprintln!(
                        "Loaded model ({} folds, {} trees, rec. threshold {:.4}); scoring only across {} tile(s)...",
                        loaded_model.folds.len(),
                        loaded_model.total_trees(),
                        loaded_model.recommended_threshold,
                        files.len()
                    ),
                }
            }

            let opts = ScoreOptions {
                buffer_m: buffer,
                skip_existing,
                classify_threshold: effective_classify_threshold,
                feature_params: FeatureParams {
                    cluster_tolerance,
                    ..FeatureParams::default()
                },
                quiet,
                timings,
                tile_workers: tile_workers.max(1),
                subtile_size,
                early_exit_prob: early_exit,
            };

            let reports = score_tiles_batch(&files, &out_dir, &loaded_model, &opts)?;
            let scored: usize = reports.iter().filter(|r| !r.skipped).count();
            let total_pts: usize = reports.iter().filter(|r| !r.skipped).map(|r| r.n_points).sum();
            let total_flagged: usize = reports
                .iter()
                .filter(|r| !r.skipped)
                .map(|r| r.n_above_recommended)
                .sum();

            if !quiet {
                match effective_classify_threshold {
                    Some(thr) => eprintln!(
                        "Scored {scored}/{} tiles ({total_pts} points, {total_flagged} classified >= {:.4}) -> {}",
                        reports.len(),
                        thr,
                        out_dir.display()
                    ),
                    None => eprintln!(
                        "Scored {scored}/{} tiles ({total_pts} points, {total_flagged} >= rec. threshold {:.4}; score-only) -> {}",
                        reports.len(),
                        loaded_model.recommended_threshold,
                        out_dir.display()
                    ),
                }
                if timings && scored > 0 {
                    let mut sum = TileTimings::default();
                    for r in reports.iter().filter(|r| !r.skipped) {
                        sum.add_assign(&r.timings);
                    }
                    let f = &sum.features;
                    eprintln!(
                        "Timing summary ({scored} tiles): total={:.2}s | read={:.2}s meta_grid={:.2}s elm={:.2}s smrf={:.2}s cluster={:.2}s extra={:.2}s knn_build={:.2}s knn_cov={:.2}s radius={:.2}s xswath={:.2}s predict={:.2}s write={:.2}s",
                        sum.total().as_secs_f64(),
                        sum.read.as_secs_f64(),
                        f.meta_grid.as_secs_f64(),
                        f.elm.as_secs_f64(),
                        f.smrf_hag.as_secs_f64(),
                        f.cluster.as_secs_f64(),
                        f.extra_dims.as_secs_f64(),
                        f.knn_build.as_secs_f64(),
                        f.knn_cov.as_secs_f64(),
                        f.radius.as_secs_f64(),
                        f.cross_swath.as_secs_f64(),
                        sum.predict.as_secs_f64(),
                        sum.write.as_secs_f64(),
                    );
                }
            }
        }

        Commands::Info { model } => {
            let m = NoiseModel::from_json_path(&model)?;
            println!("Model:                 {}", model.display());
            println!("Folds:                 {}", m.folds.len());
            println!("Total trees:           {}", m.total_trees());
            println!("Features:              {}", m.feature_columns.len());
            println!("Recommended threshold: {:.4}", m.recommended_threshold);
        }

        Commands::Extract {
            input,
            output,
            cluster_tolerance,
            threads,
        } => {
            configure_threads(threads)?;
            let (cloud, n_core) = read_buffered_tile(&input, &[], 0.0)?;
            let params = FeatureParams {
                cluster_tolerance,
                ..FeatureParams::default()
            };
            let table = extract_features(&cloud, &params);
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let mut w = BufWriter::new(File::create(&output)?);
            writeln!(w, "{}", FEATURE_COLUMNS.join(","))?;
            for i in 0..n_core {
                for (c, col) in table.columns.iter().enumerate() {
                    if c > 0 {
                        write!(w, ",")?;
                    }
                    let v = col[i];
                    if v.is_nan() {
                        write!(w, "NaN")?;
                    } else {
                        write!(w, "{v}")?;
                    }
                }
                writeln!(w)?;
            }
            w.flush()?;
            eprintln!("Extracted {n_core} rows x {} features -> {}", FEATURE_COLUMNS.len(), output.display());
        }
    }

    Ok(())
}
