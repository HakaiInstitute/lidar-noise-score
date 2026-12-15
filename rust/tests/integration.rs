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
