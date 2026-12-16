use std::path::Path;

use las::{Builder, Point, Reader, Writer};
use lidar_noise_score::features::{extract_features, FeatureParams, FEATURE_COLUMNS};
use lidar_noise_score::las_io::{parse_extra_dims, read_buffered_tile};
use lidar_noise_score::model::NoiseModel;
use lidar_noise_score::tiling::{score_tiles_batch, ScoreOptions};
use tempfile::tempdir;

fn write_synthetic_laz(path: &Path, x_offset: f64, n_ground: usize, n_low_noise: usize) {
    let mut builder = Builder::from((1, 4));
    builder.point_format = las::point::Format::new(6).unwrap();
    builder.point_format.is_compressed = true;
    builder.transforms.x.offset = 500_000.0;
    builder.transforms.y.offset = 5_500_000.0;
    let header = builder.into_header().unwrap();
    let mut writer = Writer::from_path(path, header).unwrap();

    // Deterministic grid of ground points
    let side = (n_ground as f64).sqrt().ceil() as usize;
    let mut written = 0usize;
    for r in 0..side {
        for c in 0..side {
            if written >= n_ground {
                break;
            }
            let pt = Point {
                x: 500_000.0 + x_offset + (c as f64) * 2.0,
                y: 5_500_000.0 + (r as f64) * 2.0,
                z: 100.0 + 0.01 * (c as f64),
                intensity: 1200,
                return_number: 1,
                number_of_returns: 1,
                point_source_id: if c % 2 == 0 { 1 } else { 2 },
                gps_time: Some(0.0),
                classification: las::point::Classification::new(2).unwrap(),
                ..Default::default()
            };
            writer.write_point(pt).unwrap();
            written += 1;
        }
    }

    // Isolated low noise points 8m below ground
    for k in 0..n_low_noise {
        let pt = Point {
            x: 500_000.0 + x_offset + 10.0 + (k as f64) * 3.0,
            y: 5_500_000.0 + 10.0 + (k as f64) * 2.5,
            z: 92.0,
            intensity: 100,
            return_number: 1,
            number_of_returns: 1,
            point_source_id: 1,
            gps_time: Some(0.0),
            classification: las::point::Classification::new(7).unwrap(),
            ..Default::default()
        };
        writer.write_point(pt).unwrap();
    }

    writer.close().unwrap();
}

fn minimal_model_json() -> String {
    // 1-fold, 1-tree LightGBM JSON splitting on `rough_hag` (feature index 9) <= -2.0
    let cols_json = serde_json::to_string(&FEATURE_COLUMNS.to_vec()).unwrap();
    format!(
        r#"{{
          "format_version": 1,
          "feature_columns": {cols_json},
          "recommended_threshold": 0.5,
          "models": [
            {{
              "tree_info": [
                {{
                  "tree_structure": {{
                    "split_feature": 9,
                    "threshold": -2.0,
                    "default_left": false,
                    "missing_type": "None",
                    "left_child": {{ "leaf_value": 4.0 }},
                    "right_child": {{ "leaf_value": -4.0 }}
                  }}
                }}
              ]
            }}
          ]
        }}"#
    )
}

#[test]
fn test_buffered_tile_scoring_writes_valid_noise_prob_vlr() {
    let tmp = tempdir().unwrap();
    let in_dir = tmp.path().join("in");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&in_dir).unwrap();

    // Two adjacent tiles touching along x = 500_040
    let tile_a = in_dir.join("tile_a.laz");
    let tile_b = in_dir.join("tile_b.laz");
    write_synthetic_laz(&tile_a, 0.0, 400, 10);
    write_synthetic_laz(&tile_b, 40.0, 400, 10);

    let model = NoiseModel::from_json_bytes(minimal_model_json().as_bytes()).unwrap();
    let opts = ScoreOptions {
        buffer_m: 10.0,
        skip_existing: false,
        classify_threshold: None,
        feature_params: FeatureParams::default(),
        quiet: true,
        timings: false,
        tile_workers: 2,
        subtile_size: 25.0,
        early_exit_prob: None,
    };

    let reports = score_tiles_batch(&[tile_a.clone(), tile_b.clone()], &out_dir, &model, &opts)
        .unwrap();
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0].n_neighbors_used, 1);
    assert_eq!(reports[0].n_points, 410);
    assert_eq!(reports[0].n_above_recommended, 10);

    // Re-read scored LAZ and verify ExtraBytes VLR + decoded float32 values
    let out_a = out_dir.join("tile_a.laz");
    let mut reader = Reader::from_path(&out_a).unwrap();
    let specs = parse_extra_dims(reader.header());
    let np_spec = specs
        .iter()
        .find(|s| s.name == "NoiseProb")
        .expect("NoiseProb ExtraBytes VLR present");
    assert_eq!(np_spec.data_type, 9);
    assert_eq!(np_spec.byte_size, 4);

    let mut ground_probs = Vec::new();
    let mut noise_probs = Vec::new();
    let pd = reader.read_all().unwrap();
    for pt_res in pd.points() {
        let pt = pt_res.unwrap();
        let p = f32::from_le_bytes(
            pt.extra_bytes[np_spec.byte_offset..np_spec.byte_offset + 4]
                .try_into()
                .unwrap(),
        );
        if u8::from(pt.classification) == 7 {
            noise_probs.push(p);
        } else {
            ground_probs.push(p);
        }
    }
    assert_eq!(noise_probs.len(), 10);
    assert_eq!(ground_probs.len(), 400);
    assert!(noise_probs.iter().all(|&p| p > 0.95));
    assert!(ground_probs.iter().all(|&p| p < 0.05));

    // Also verify raw feature extraction schema length
    let (cloud, n_core) = read_buffered_tile(&tile_a, &[], 0.0).unwrap();
    let table = extract_features(&cloud, &FeatureParams::default());
    assert_eq!(table.columns.len(), 49);
    assert_eq!(table.n_points, n_core);
}

#[test]
fn test_extract_features_handles_duplicate_and_quantized_coordinates() {
    use lidar_noise_score::las_io::PointCloud;

    // Quantized coplanar grid + 200 identical points across 2 swaths (triggers kiddo v4 `mid > len` panic).
    let n = 2_000usize;
    let mut cloud = PointCloud::with_capacity(n);
    for i in 0..n {
        let (x, y, z) = if i < 200 {
            (500_010.0, 5_500_010.0, 100.0)
        } else {
            let j = i - 200;
            (
                500_000.0 + ((j % 30) as f64),
                5_500_000.0 + (((j / 30) % 30) as f64),
                100.0,
            )
        };
        cloud.x.push(x);
        cloud.y.push(y);
        cloud.z.push(z);
        cloud.intensity.push(500.0);
        cloud.return_number.push(1.0);
        cloud.number_of_returns.push(1.0);
        cloud.scan_angle.push(5.0);
        cloud.edge_of_flight_line.push(0.0);
        cloud.scan_channel.push(0.0);
        cloud.point_source_id.push(if i % 2 == 0 { 1 } else { 2 });
        cloud.orig_class.push(2);
    }

    let table = extract_features(&cloud, &FeatureParams::default());
    assert_eq!(table.columns.len(), 49);
    assert_eq!(table.n_points, n);
    // Identical points should have d_k1 == 0.0 and finite rough_hag
    assert_eq!(table.columns[30][0], 0.0);
    assert!(table.rough_hag()[0].is_finite());
}

#[test]
fn test_classify_threshold_and_rescore_preserves_extra_bytes() {
    let tmp = tempdir().unwrap();
    let in_dir = tmp.path().join("in");
    let out_dir1 = tmp.path().join("out1");
    let out_dir2 = tmp.path().join("out2");
    std::fs::create_dir_all(&in_dir).unwrap();

    let tile = in_dir.join("tile.laz");
    // Write ground as class 1 and low noise as class 1 so we verify classification overwrite
    {
        let mut builder = Builder::from((1, 4));
        builder.point_format = las::point::Format::new(6).unwrap();
        builder.point_format.is_compressed = true;
        builder.transforms.x.offset = 500_000.0;
        builder.transforms.y.offset = 5_500_000.0;
        let header = builder.into_header().unwrap();
        let mut writer = Writer::from_path(&tile, header).unwrap();
        for r in 0..20 {
            for c in 0..20 {
                writer
                    .write_point(Point {
                        x: 500_000.0 + (c as f64) * 2.0,
                        y: 5_500_000.0 + (r as f64) * 2.0,
                        z: 100.0,
                        intensity: 1000,
                        return_number: 1,
                        number_of_returns: 1,
                        point_source_id: 1,
                        gps_time: Some(0.0),
                        classification: las::point::Classification::new(2).unwrap(),
                        ..Default::default()
                    })
                    .unwrap();
            }
        }
        for k in 0..10 {
            writer
                .write_point(Point {
                    x: 500_010.0 + (k as f64) * 2.0,
                    y: 5_500_010.0,
                    z: 90.0,
                    intensity: 100,
                    return_number: 1,
                    number_of_returns: 1,
                    point_source_id: 1,
                    gps_time: Some(0.0),
                    classification: las::point::Classification::new(1).unwrap(),
                    ..Default::default()
                })
                .unwrap();
        }
        writer.close().unwrap();
    }

    let model = NoiseModel::from_json_bytes(minimal_model_json().as_bytes()).unwrap();
    let opts = ScoreOptions {
        buffer_m: 0.0,
        skip_existing: false,
        classify_threshold: Some(0.5),
        feature_params: FeatureParams::default(),
        quiet: true,
        timings: false,
        ..ScoreOptions::default()
    };

    score_tiles_batch(&[tile], &out_dir1, &model, &opts).unwrap();
    let scored1 = out_dir1.join("tile.laz");

    // Re-score the already-scored file to test in-place NoiseProb overwrite path
    score_tiles_batch(&[scored1.clone()], &out_dir2, &model, &opts).unwrap();
    let scored2 = out_dir2.join("tile.laz");

    for path in [&scored1, &scored2] {
        let mut reader = Reader::from_path(path).unwrap();
        let specs = parse_extra_dims(reader.header());
        let np_spec = specs
            .iter()
            .find(|s| s.name == "NoiseProb")
            .expect("NoiseProb VLR present");
        let pd = reader.read_all().unwrap();
        let mut n_class7 = 0usize;
        let mut n_class2 = 0usize;
        for pt_res in pd.points() {
            let pt = pt_res.unwrap();
            let p = f32::from_le_bytes(
                pt.extra_bytes[np_spec.byte_offset..np_spec.byte_offset + 4]
                    .try_into()
                    .unwrap(),
            );
            match u8::from(pt.classification) {
                7 => {
                    assert!(p > 0.95);
                    n_class7 += 1;
                }
                2 => {
                    assert!(p < 0.05);
                    n_class2 += 1;
                }
                other => panic!("unexpected classification {other}"),
            }
        }
        assert_eq!(n_class7, 10);
        assert_eq!(n_class2, 400);
    }
}

#[test]
fn test_compact_model_nan_and_batch_parity() {
    // Format v2 tree splitting on feature 23 (`reflectance`) with default_left=true vs false
    let cols_json = serde_json::to_string(&FEATURE_COLUMNS.to_vec()).unwrap();
    let json = format!(
        r#"{{
          "format_version": 2,
          "feature_columns": {cols_json},
          "recommended_threshold": 0.5,
          "folds": [
            [
              [[23, 0.0, 1, 1, 2], [2.0], [-2.0]],
              [[23, 0.0, 0, 1, 2], [1.0], [-1.0]]
            ]
          ]
        }}"#
    );
    let model = NoiseModel::from_json_bytes(json.as_bytes()).unwrap();

    // 135 points (> 64 block + non-multiple of 8 remainder) mixing finite and NaN values
    let n = 135usize;
    let mut cols = vec![vec![0.0f32; n]; FEATURE_COLUMNS.len()];
    for i in 0..n {
        cols[23][i] = match i % 3 {
            0 => -1.0,
            1 => 1.0,
            _ => f32::NAN,
        };
    }

    let probs = model.predict_proba_columns(&cols, n);
    let sig = |x: f64| (1.0 / (1.0 + (-x).exp())) as f32;
    for i in 0..n {
        let expected = match i % 3 {
            0 => sig(3.0),  // left + left = +2 + +1
            1 => sig(-3.0), // right + right = -2 + -1
            _ => sig(1.0),  // NaN: default_left=true (+2) + default_left=false (-1) = +1
        };
        assert!(
            (probs[i] - expected).abs() < 1e-6,
            "mismatch at i={i}: got {}, expected {}",
            probs[i],
            expected
        );
    }

    // Verify exact early-exit never produces false negatives on a 40-tree fold
    let mut tree_strs = Vec::new();
    for _ in 0..40 {
        tree_strs.push("[[23, 0.0, 0, 1, 2], [-0.25], [0.15]]");
    }
    let deep_json = format!(
        r#"{{
          "format_version": 2,
          "feature_columns": {cols_json},
          "recommended_threshold": 0.5,
          "folds": [[{}]]
        }}"#,
        tree_strs.join(",")
    );
    let deep_model = NoiseModel::from_json_bytes(deep_json.as_bytes()).unwrap();
    let exact_probs = deep_model.predict_proba_columns(&cols, n);
    let fast_probs = deep_model.predict_proba_columns_with_early_exit(&cols, n, Some(0.05));
    for i in 0..n {
        if exact_probs[i] >= 0.05 {
            assert!(
                (fast_probs[i] - exact_probs[i]).abs() < 1e-6,
                "early-exit altered candidate at i={i}: exact={}, fast={}",
                exact_probs[i],
                fast_probs[i]
            );
        } else {
            assert!(
                fast_probs[i] < 0.05,
                "early-exit exceeded cutoff at i={i}: fast={}",
                fast_probs[i]
            );
        }
    }
}

#[test]
fn test_cli_default_threshold_override_and_score_only() {
    use std::process::Command;

    let tmp = tempdir().unwrap();
    let tile = tmp.path().join("tile.laz");
    let model_path = tmp.path().join("model.json");

    // 400 ground points (class 2, z=100), 5 moderate-low noise (class 1, z=95),
    // and 5 very-low noise (class 1, z=85).
    {
        let mut builder = Builder::from((1, 4));
        builder.point_format = las::point::Format::new(6).unwrap();
        builder.point_format.is_compressed = true;
        builder.transforms.x.offset = 500_000.0;
        builder.transforms.y.offset = 5_500_000.0;
        let header = builder.into_header().unwrap();
        let mut writer = Writer::from_path(&tile, header).unwrap();
        for r in 0..20 {
            for c in 0..20 {
                writer
                    .write_point(Point {
                        x: 500_000.0 + (c as f64) * 2.0,
                        y: 5_500_000.0 + (r as f64) * 2.0,
                        z: 100.0,
                        intensity: 1000,
                        return_number: 1,
                        number_of_returns: 1,
                        point_source_id: 1,
                        gps_time: Some(0.0),
                        classification: las::point::Classification::new(2).unwrap(),
                        ..Default::default()
                    })
                    .unwrap();
            }
        }
        for k in 0..5 {
            writer
                .write_point(Point {
                    x: 500_010.0 + (k as f64) * 4.0,
                    y: 5_500_010.0,
                    z: 95.0,
                    intensity: 100,
                    return_number: 1,
                    number_of_returns: 1,
                    point_source_id: 1,
                    gps_time: Some(0.0),
                    classification: las::point::Classification::new(1).unwrap(),
                    ..Default::default()
                })
                .unwrap();
        }
        for k in 0..5 {
            writer
                .write_point(Point {
                    x: 500_010.0 + (k as f64) * 4.0,
                    y: 5_500_025.0,
                    z: 85.0,
                    intensity: 100,
                    return_number: 1,
                    number_of_returns: 1,
                    point_source_id: 1,
                    gps_time: Some(0.0),
                    classification: las::point::Classification::new(1).unwrap(),
                    ..Default::default()
                })
                .unwrap();
        }
        writer.close().unwrap();
    }

    // Two-tier tree on rough_hag (feature 9) with recommended_threshold = 0.5:
    //   rough_hag <= -10 -> leaf 4.0 (prob ~ 0.982)
    //   -10 < rough_hag <= -2 -> leaf 0.8 (prob ~ 0.690)
    //   rough_hag > -2 -> leaf -4.0 (prob ~ 0.018)
    let cols_json = serde_json::to_string(&FEATURE_COLUMNS.to_vec()).unwrap();
    let model_json = format!(
        r#"{{
          "format_version": 1,
          "feature_columns": {cols_json},
          "recommended_threshold": 0.5,
          "models": [
            {{
              "tree_info": [
                {{
                  "tree_structure": {{
                    "split_feature": 9,
                    "threshold": -2.0,
                    "default_left": false,
                    "missing_type": "None",
                    "left_child": {{
                      "split_feature": 9,
                      "threshold": -10.0,
                      "default_left": false,
                      "missing_type": "None",
                      "left_child": {{ "leaf_value": 4.0 }},
                      "right_child": {{ "leaf_value": 0.8 }}
                    }},
                    "right_child": {{ "leaf_value": -4.0 }}
                  }}
                }}
              ]
            }}
          ]
        }}"#
    );
    std::fs::write(&model_path, model_json).unwrap();

    let count_classes = |path: &Path| -> (usize, usize, usize) {
        let mut reader = Reader::from_path(path).unwrap();
        let specs = parse_extra_dims(reader.header());
        let np_spec = specs
            .iter()
            .find(|s| s.name == "NoiseProb")
            .expect("NoiseProb VLR present");
        let pd = reader.read_all().unwrap();
        let (mut c1, mut c2, mut c7) = (0, 0, 0);
        for pt_res in pd.points() {
            let pt = pt_res.unwrap();
            let p = f32::from_le_bytes(
                pt.extra_bytes[np_spec.byte_offset..np_spec.byte_offset + 4]
                    .try_into()
                    .unwrap(),
            );
            assert!((0.0..=1.0).contains(&p));
            match u8::from(pt.classification) {
                1 => c1 += 1,
                2 => c2 += 1,
                7 => c7 += 1,
                other => panic!("unexpected classification {other}"),
            }
        }
        (c1, c2, c7)
    };

    let bin = env!("CARGO_BIN_EXE_lns");

    // 1. Default mode: classifies using model's recommended_threshold (0.5) -> all 10 noise become class 7
    let out_default = tmp.path().join("out_default");
    let status = Command::new(bin)
        .args(["score", tile.to_str().unwrap(), "-m", model_path.to_str().unwrap(), "-o", out_default.to_str().unwrap(), "--buffer", "0", "--quiet"])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(count_classes(&out_default.join("tile.laz")), (0, 400, 10));

    // 2. Override threshold: --classify-threshold 0.9 -> only the 5 very-low noise points become class 7
    let out_override = tmp.path().join("out_override");
    let status = Command::new(bin)
        .args(["score", tile.to_str().unwrap(), "-m", model_path.to_str().unwrap(), "-o", out_override.to_str().unwrap(), "--buffer", "0", "--classify-threshold", "0.9", "--quiet"])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(count_classes(&out_override.join("tile.laz")), (5, 400, 5));

    // 3. Score-only mode: --score-only -> writes NoiseProb without modifying Classification
    let out_score_only = tmp.path().join("out_score_only");
    let status = Command::new(bin)
        .args(["score", tile.to_str().unwrap(), "-m", model_path.to_str().unwrap(), "-o", out_score_only.to_str().unwrap(), "--buffer", "0", "--score-only", "--quiet"])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(count_classes(&out_score_only.join("tile.laz")), (10, 400, 0));

    // 4. Conflicting flags: --score-only with --classify-threshold must fail
    let out_conflict = tmp.path().join("out_conflict");
    let output = Command::new(bin)
        .args(["score", tile.to_str().unwrap(), "-m", model_path.to_str().unwrap(), "-o", out_conflict.to_str().unwrap(), "--score-only", "--classify-threshold", "0.9"])
        .output()
        .unwrap();
    assert!(!output.status.success());
}
