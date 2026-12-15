use std::time::Instant;

use las::{Builder, Point, Writer};
use lidar_noise_score::features::{extract_features_timed, FeatureParams, FEATURE_COLUMNS};
use lidar_noise_score::las_io::{read_buffered_tile, write_noise_prob_las, PointCloud};
use lidar_noise_score::model::NoiseModel;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn build_realistic_cloud(n_core: usize, n_buf: usize) -> PointCloud {
    let n = n_core + n_buf;
    let mut cloud = PointCloud::with_capacity(n);
    cloud.reflectance = Some(Vec::with_capacity(n));
    cloud.amplitude = Some(Vec::with_capacity(n));
    cloud.deviation = Some(Vec::with_capacity(n));
    let mut rng = Rng(0xDEADBEEF_12345678);

    for i in 0..n {
        let is_core = i < n_core;
        let (x, y) = if is_core {
            (
                500_000.0 + rng.next_f64() * 350.0,
                5_500_000.0 + rng.next_f64() * 350.0,
            )
        } else {
            // 20m buffer strip around the 350x350m core
            let side = i % 4;
            match side {
                0 => (
                    500_000.0 - rng.next_f64() * 20.0,
                    5_500_000.0 + rng.next_f64() * 350.0,
                ),
                1 => (
                    500_350.0 + rng.next_f64() * 20.0,
                    5_500_000.0 + rng.next_f64() * 350.0,
                ),
                2 => (
                    500_000.0 + rng.next_f64() * 350.0,
                    5_500_000.0 - rng.next_f64() * 20.0,
                ),
                _ => (
                    500_000.0 + rng.next_f64() * 350.0,
                    5_500_350.0 + rng.next_f64() * 20.0,
                ),
            }
        };

        // Quantize to 1 cm like real LAS
        let x = (x * 100.0).round() * 0.01;
        let y = (y * 100.0).round() * 0.01;
        let lx = x - 500_000.0;
        let ly = y - 5_500_000.0;
        let ground_z = 1200.0 + 0.12 * lx + 8.0 * (ly * 0.02).sin() + 4.0 * (lx * 0.03).cos();

        let u = rng.next_f64();
        let (z, ret_num, num_ret, intensity) = if u < 0.01 {
            // Isolated low or high noise
            let dz = if rng.next_f64() < 0.7 {
                -5.0 - rng.next_f64() * 15.0
            } else {
                25.0 + rng.next_f64() * 40.0
            };
            (ground_z + dz, 1.0f32, 1.0f32, 50.0 + (rng.next_f64() * 200.0) as f32)
        } else if u < 0.45 {
            // Vegetation canopy
            let dz = 1.0 + rng.next_f64() * 18.0;
            (ground_z + dz, 1.0f32, 2.0f32, 400.0 + (rng.next_f64() * 800.0) as f32)
        } else {
            // Ground
            let dz = (rng.next_f64() - 0.5) * 0.15;
            (ground_z + dz, 1.0f32, 1.0f32, 900.0 + (rng.next_f64() * 600.0) as f32)
        };
        let z = (z * 100.0).round() * 0.01;

        // 4 overlapping flightlines
        let swath = (((lx / 100.0).floor() as i32) + if rng.next_f64() < 0.3 { 1 } else { 0 })
            .clamp(0, 3)
            + 1;

        cloud.x.push(x);
        cloud.y.push(y);
        cloud.z.push(z);
        cloud.intensity.push(intensity);
        cloud.return_number.push(ret_num);
        cloud.number_of_returns.push(num_ret);
        cloud.scan_angle.push((rng.next_f64() * 25.0) as f32);
        cloud.edge_of_flight_line.push(0.0);
        cloud.scan_channel.push(0.0);
        cloud.point_source_id.push(swath);
        cloud.orig_class.push(2);
        cloud
            .reflectance
            .as_mut()
            .unwrap()
            .push(-10.0 + (rng.next_f64() * 15.0) as f32);
        cloud
            .amplitude
            .as_mut()
            .unwrap()
            .push(5.0 + (rng.next_f64() * 25.0) as f32);
        cloud
            .deviation
            .as_mut()
            .unwrap()
            .push((rng.next_f64() * 8.0) as f32);
    }
    cloud
}

fn build_realistic_model_json(n_folds: usize, trees_per_fold: usize, depth: usize) -> Vec<u8> {
    let mut rng = Rng(0xCAFEBABE_87654321);
    let cols_json = serde_json::to_string(&FEATURE_COLUMNS.to_vec()).unwrap();
    let mut out = String::with_capacity(4 * 1024 * 1024);
    out.push_str("{\"format_version\":2,\"feature_columns\":");
    out.push_str(&cols_json);
    out.push_str(",\"recommended_threshold\":0.067,\"folds\":[");

    let n_internal = (1usize << depth) - 1;
    let n_leaves = 1usize << depth;
    for f in 0..n_folds {
        if f > 0 {
            out.push(',');
        }
        out.push('[');
        for t in 0..trees_per_fold {
            if t > 0 {
                out.push(',');
            }
            out.push('[');
            for idx in 0..(n_internal + n_leaves) {
                if idx > 0 {
                    out.push(',');
                }
                if idx < n_internal {
                    let feat = (rng.next_u64() as usize) % FEATURE_COLUMNS.len();
                    let thr = (rng.next_f64() - 0.3) * 10.0;
                    let flags = (rng.next_u64() & 1) as u64;
                    let left = 2 * idx + 1;
                    let right = 2 * idx + 2;
                    out.push_str(&format!("[{feat},{thr:.5},{flags},{left},{right}]"));
                } else {
                    let val = (rng.next_f64() - 0.5) * 0.08;
                    out.push_str(&format!("[{val:.6}]"));
                }
            }
            out.push(']');
        }
        out.push(']');
    }
    out.push_str("]}");
    out.into_bytes()
}

fn main() {
    let n_core = 500_000usize;
    let n_buf = 90_000usize;
    println!(
        "Benchmarking {} core + {} buffer = {} pts (Rayon threads = {})",
        n_core,
        n_buf,
        n_core + n_buf,
        rayon::current_num_threads()
    );

    let cloud = build_realistic_cloud(n_core, n_buf);
    let model_bytes = build_realistic_model_json(5, 270, 6);
    let model = NoiseModel::from_json_bytes(&model_bytes).unwrap();
    println!(
        "Model: {} folds, {} trees",
        model.folds.len(),
        model.total_trees()
    );

    let t_total = Instant::now();
    let (feats, ft) = extract_features_timed(&cloud, n_core, &FeatureParams::default());
    let t_pred = Instant::now();
    let probs = model.predict_proba_columns(&feats.columns, n_core);
    let pred_dur = t_pred.elapsed();
    let feat_pred_total = t_total.elapsed();

    let refit_bytes = build_realistic_model_json(1, 270, 6);
    let refit_model = NoiseModel::from_json_bytes(&refit_bytes).unwrap();
    let t_refit = Instant::now();
    let _refit_probs = refit_model.predict_proba_columns(&feats.columns, n_core);
    let refit_dur = t_refit.elapsed();

    println!("\n=== Feature + Inference Timings ===");
    println!("  meta_grid   : {:7.1} ms", ft.meta_grid.as_secs_f64() * 1000.0);
    println!("  elm         : {:7.1} ms", ft.elm.as_secs_f64() * 1000.0);
    println!("  smrf_hag    : {:7.1} ms", ft.smrf_hag.as_secs_f64() * 1000.0);
    println!("  cluster     : {:7.1} ms", ft.cluster.as_secs_f64() * 1000.0);
    println!("  extra_dims  : {:7.1} ms", ft.extra_dims.as_secs_f64() * 1000.0);
    println!("  knn_build   : {:7.1} ms", ft.knn_build.as_secs_f64() * 1000.0);
    println!("  knn_cov     : {:7.1} ms", ft.knn_cov.as_secs_f64() * 1000.0);
    println!("  radius      : {:7.1} ms", ft.radius.as_secs_f64() * 1000.0);
    println!("  cross_swath : {:7.1} ms", ft.cross_swath.as_secs_f64() * 1000.0);
    println!("  predict 5x  : {:7.1} ms (5 folds, 1350 trees)", pred_dur.as_secs_f64() * 1000.0);
    println!("  predict 1x  : {:7.1} ms (1 refit, 270 trees)", refit_dur.as_secs_f64() * 1000.0);
    println!("  TOTAL (5x)  : {:7.1} ms", feat_pred_total.as_secs_f64() * 1000.0);
    println!(
        "  TOTAL (1x)  : {:7.1} ms",
        (ft.total() + refit_dur).as_secs_f64() * 1000.0
    );

    // Parity summary stats across core points
    let mut prob_sum = 0.0f64;
    for &p in &probs {
        prob_sum += p as f64;
    }
    println!("\n=== Parity Digest (core points) ===");
    println!("  prob_mean   : {:.8}", prob_sum / (n_core as f64));
    for (ci, name) in FEATURE_COLUMNS.iter().enumerate() {
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for &v in &feats.columns[ci][..n_core] {
            if v.is_finite() {
                s += v as f64;
                cnt += 1;
            }
        }
        if matches!(
            *name,
            "rough_hag"
                | "log_cluster_size"
                | "dz_p50_c5"
                | "I_local_z_c20"
                | "d_k1"
                | "d_k31"
                | "d_mean_15"
                | "n_neighbors_r1"
                | "n_neighbors_r4"
                | "planarity_k10"
                | "sphericity_k32"
                | "verticality_k32"
                | "cross_swath_d3d"
        ) {
            println!(
                "  {:<18}: mean={:10.6} (finite={})",
                name,
                if cnt > 0 { s / (cnt as f64) } else { f64::NAN },
                cnt
            );
        }
    }

    // LAZ I/O benchmark on 250k points
    let tmp = std::env::temp_dir().join("lns_bench_io");
    let _ = std::fs::create_dir_all(&tmp);
    let in_laz = tmp.join("in.laz");
    let out_laz = tmp.join("out.laz");
    let n_io = 250_000usize;
    {
        let mut builder = Builder::from((1, 4));
        builder.point_format = las::point::Format::new(6).unwrap();
        builder.point_format.is_compressed = true;
        builder.transforms.x.offset = 500_000.0;
        builder.transforms.y.offset = 5_500_000.0;
        let header = builder.into_header().unwrap();
        let mut writer = Writer::from_path(&in_laz, header).unwrap();
        for i in 0..n_io {
            let pt = Point {
                x: cloud.x[i],
                y: cloud.y[i],
                z: cloud.z[i],
                intensity: cloud.intensity[i] as u16,
                return_number: cloud.return_number[i] as u8,
                number_of_returns: cloud.number_of_returns[i] as u8,
                point_source_id: cloud.point_source_id[i] as u16,
                gps_time: Some(i as f64 * 1e-4),
                classification: las::point::Classification::new(2).unwrap(),
                ..Default::default()
            };
            writer.write_point(pt).unwrap();
        }
        writer.close().unwrap();
    }
    let t_read = Instant::now();
    let (_c, _cnt) = read_buffered_tile(&in_laz, &[], 0.0).unwrap();
    let read_dur = t_read.elapsed();

    let t_write = Instant::now();
    write_noise_prob_las(
        &in_laz,
        &out_laz,
        &probs[..n_io],
        Some(&feats.rough_hag()[..n_io]),
        Some(0.1),
    )
    .unwrap();
    let write_dur = t_write.elapsed();

    println!("\n=== LAZ I/O Timings ({n_io} pts) ===");
    println!("  laz_read    : {:7.1} ms", read_dur.as_secs_f64() * 1000.0);
    println!("  laz_write   : {:7.1} ms", write_dur.as_secs_f64() * 1000.0);

    let _ = std::fs::remove_dir_all(&tmp);
}
