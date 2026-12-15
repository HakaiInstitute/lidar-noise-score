"""Unit tests for feature extraction, optional Riegl dims, buffer cropping, and LightGBM training."""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
import pandas as pd

from lidar_noise.features import FEATURE_COLUMNS, core_mask, extract_features, read_and_prepass
from lidar_noise.inference import score_source
from lidar_noise.model import (
    NoiseModelBundle,
    TrainConfig,
    _survey_balanced_weights,
    train_noise_classifier,
)
from lidar_noise.stac import SurveyCOPC, sample_interior_patches, sample_noise_targeted_patches


def _make_synthetic_cloud(
    n_ground: int = 1200,
    n_low_noise: int = 60,
    n_high_noise: int = 40,
    include_riegl: bool = True,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    # Flat terrain across [0, 60] x [0, 60] with two overlapping flight lines
    gx = rng.uniform(0.0, 60.0, n_ground)
    gy = rng.uniform(0.0, 60.0, n_ground)
    gz = 100.0 + 0.02 * gx + rng.normal(0.0, 0.05, n_ground)
    g_int = rng.normal(1200, 120, n_ground).clip(10, 65000)
    g_psid = np.where(gx < 40.0, 1, 2)
    g_psid[: n_ground // 3] = 2  # overlap region

    # Low noise points below ground
    lx = rng.uniform(10.0, 50.0, n_low_noise)
    ly = rng.uniform(10.0, 50.0, n_low_noise)
    lz = 94.0 + rng.normal(0.0, 0.5, n_low_noise)
    l_int = rng.normal(250, 50, n_low_noise).clip(0, 65000)
    l_psid = np.ones(n_low_noise, dtype=np.int32)

    # High noise points above ground
    hx = rng.uniform(10.0, 50.0, n_high_noise)
    hy = rng.uniform(10.0, 50.0, n_high_noise)
    hz = 135.0 + rng.normal(0.0, 1.0, n_high_noise)
    h_int = rng.normal(150, 40, n_high_noise).clip(0, 65000)
    h_psid = np.ones(n_high_noise, dtype=np.int32)

    x = np.concatenate([gx, lx, hx])
    y = np.concatenate([gy, ly, hy])
    z = np.concatenate([gz, lz, hz])
    intensity = np.concatenate([g_int, l_int, h_int])
    psid = np.concatenate([g_psid, l_psid, h_psid])
    orig_cls = np.concatenate(
        [
            np.full(n_ground, 2, dtype=np.uint8),
            np.full(n_low_noise, 7, dtype=np.uint8),
            np.full(n_high_noise, 18, dtype=np.uint8),
        ]
    )

    n = len(x)
    fields = [
        ("X", np.float64),
        ("Y", np.float64),
        ("Z", np.float64),
        ("Intensity", np.uint16),
        ("ReturnNumber", np.uint8),
        ("NumberOfReturns", np.uint8),
        ("ScanAngleRank", np.float32),
        ("EdgeOfFlightLine", np.uint8),
        ("PointSourceId", np.uint16),
        ("ClusterID", np.int64),
        ("ElmClass", np.uint8),
        ("HeightAboveGround", np.float32),
        ("OrigClass", np.uint8),
        ("Withheld", np.uint8),
    ]
    if include_riegl:
        fields.extend(
            [
                ("Reflectance", np.float32),
                ("Amplitude", np.float32),
                ("Deviation", np.float32),
                ("ScanChannel", np.uint8),
            ]
        )

    arr = np.zeros(n, dtype=fields)
    arr["X"] = x
    arr["Y"] = y
    arr["Z"] = z
    arr["Intensity"] = intensity.astype(np.uint16)
    arr["ReturnNumber"] = 1
    arr["NumberOfReturns"] = 1
    arr["ScanAngleRank"] = rng.uniform(-15, 15, n)
    arr["PointSourceId"] = psid
    arr["ClusterID"] = np.concatenate([np.ones(n_ground), np.arange(2, 2 + n_low_noise + n_high_noise)])
    arr["ElmClass"] = np.where(orig_cls == 7, 7, 1)
    arr["HeightAboveGround"] = (z - 100.0).astype(np.float32)
    arr["OrigClass"] = orig_cls

    if include_riegl:
        arr["Reflectance"] = np.where(orig_cls == 2, -6.0, -22.0) + rng.normal(0, 1.0, n)
        arr["Amplitude"] = np.where(orig_cls == 2, 12.0, 2.0) + rng.normal(0, 0.5, n)
        arr["Deviation"] = np.where(orig_cls == 2, 3.0, 40.0) + rng.normal(0, 1.0, n)
        arr["ScanChannel"] = 1

    return arr


def test_extract_features_schema_and_optional_riegl():
    arr_with = _make_synthetic_cloud(include_riegl=True, seed=1)
    df_with = extract_features(arr_with)
    assert list(df_with.columns) == list(FEATURE_COLUMNS)
    assert len(df_with) == len(arr_with)
    assert np.isfinite(df_with["reflectance"]).all()
    assert np.isfinite(df_with["deviation"]).all()

    arr_without = _make_synthetic_cloud(include_riegl=False, seed=2)
    df_without = extract_features(arr_without)
    assert list(df_without.columns) == list(FEATURE_COLUMNS)
    assert df_without["reflectance"].isna().all()
    assert df_without["deviation"].isna().all()


def test_core_mask_crops_buffer():
    arr = _make_synthetic_cloud(seed=3)
    mask = core_mask(arr, (10.0, 10.0, 50.0, 50.0))
    assert mask.sum() > 0
    assert arr["X"][mask].min() >= 10.0
    assert arr["X"][mask].max() < 50.0


def test_sample_interior_patches_respects_polygon():
    survey = SurveyCOPC(
        survey_id="26_test_01",
        title="Test",
        year=2026,
        datetime="2026-06-01T00:00:00Z",
        project=1,
        crs="EPSG:32610",
        href="https://example.com/test.copc.laz",
        point_count=1_000_000,
        file_size_bytes=10_000_000,
        proj_bbox=(0.0, 0.0, 1000.0, 1000.0),
        proj_geometry={
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0], [0.0, 0.0]]],
        },
        dimensions=("X", "Y", "Z"),
    )
    patches = sample_interior_patches(survey, n_patches=4, patch_size=100.0, buffer=20.0, seed=42)
    assert len(patches) == 4
    for p in patches:
        assert p.core[2] - p.core[0] == 100.0
        assert p.buffered[0] == p.core[0] - 20.0

    # Noise-targeted sampling should center 75% (3/4) on noise hotspots + 1 background patch
    hotspots = np.array([[200.0, 200.0], [500.0, 500.0], [800.0, 800.0]], dtype=np.float64)
    t_patches = sample_noise_targeted_patches(
        survey, noise_xy=hotspots, n_patches=4, noise_patch_frac=0.75, patch_size=100.0, buffer=20.0
    )
    assert len(t_patches) == 4
    assert sum(p.targeted for p in t_patches) == 3
    assert sum(not p.targeted for p in t_patches) == 1


def test_survey_balanced_weights_preserves_total_positive_mass():
    y = np.array([0] * 100 + [1] * 200 + [1] * 10, dtype=np.int32)
    groups = np.array(["s1"] * 50 + ["s2"] * 50 + ["s1"] * 200 + ["s2"] * 10)
    w = _survey_balanced_weights(y, groups)
    assert np.allclose(w[y == 0], 1.0)
    assert np.isclose(w[y == 1].sum(), y.sum(), rtol=1e-4)
    # Rare survey positives should get higher per-point weight than dominant survey positives
    assert w[(y == 1) & (groups == "s2")].mean() > w[(y == 1) & (groups == "s1")].mean()


def test_train_and_reload_ground_band_and_full(tmp_path: Path):
    frames = []
    for sid in ("s1", "s2", "s3"):
        arr = _make_synthetic_cloud(seed=hash(sid) % 1000)
        df = extract_features(arr)
        df["orig_class"] = arr["OrigClass"]
        df["withheld"] = arr["Withheld"]
        df["survey_id"] = sid
        frames.append(df)
    full_df = pd.concat(frames, ignore_index=True)

    cfg = TrainConfig(
        mode="ground-band", n_splits=3, n_estimators=50, min_child_samples=10, refit_full=True
    )
    bundle, imp_df = train_noise_classifier(full_df, config=cfg, out_dir=tmp_path / "m1")
    assert bundle.metrics["oof_pr_auc"] > 0.9
    assert bundle.refit_model is not None
    assert len(imp_df) == len(FEATURE_COLUMNS)

    reloaded = NoiseModelBundle.load(tmp_path / "m1" / "model.joblib")
    assert reloaded.refit_model is not None
    probs = reloaded.predict_proba(full_df)
    refit_probs = reloaded.predict_proba(full_df, use_refit=True)
    assert probs.shape == (len(full_df),)
    assert refit_probs.shape == (len(full_df),)
    assert 0.0 <= probs.min() <= probs.max() <= 1.0
    assert 0.0 <= refit_probs.min() <= refit_probs.max() <= 1.0

    # End-to-end PDAL pre-pass + laspy ExtraBytes scoring test on a real LAS file
    in_las = tmp_path / "synthetic.las"
    out_laz = tmp_path / "scored.laz"
    arr = _make_synthetic_cloud(include_riegl=False, seed=7)
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.offsets = np.array([500000.0, 5500000.0, 0.0])
    hdr.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(hdr)
    las.x = arr["X"] + 500000.0
    las.y = arr["Y"] + 5500000.0
    las.z = arr["Z"]
    las.intensity = arr["Intensity"]
    las.classification = arr["OrigClass"]
    las.point_source_id = arr["PointSourceId"]
    las.write(str(in_las))

    pdal_arr = read_and_prepass(str(in_las))
    assert len(pdal_arr) == len(arr)
    assert "OrigClass" in pdal_arr.dtype.names
    assert "HeightAboveGround" in pdal_arr.dtype.names

    res = score_source(reloaded, str(in_las), out_laz, apply_class_threshold=0.5)
    assert res["status"] == "ok"
    assert out_laz.exists()
    scored = laspy.read(str(out_laz))
    assert "NoiseProb" in scored.point_format.extra_dimension_names
    assert len(scored) == len(arr)

