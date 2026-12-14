"""PDAL pre-pass and Python feature extraction for aerial LiDAR noise detection."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

EPS = 1e-6

GEOM_FEATURE_NAMES: tuple[str, ...] = (
    "planarity",
    "linearity",
    "sphericity",
    "verticality",
    "surface_variation",
)

# Deterministic feature schema (optional Riegl dims are NaN when absent -> native LightGBM handling)
FEATURE_COLUMNS: tuple[str, ...] = (
    # Return / scan metadata
    "ret_num",
    "num_ret",
    "ret_ratio",
    "is_last_ret",
    "is_single_ret",
    "abs_scan_angle",
    "edge_of_flight_line",
    "scan_channel",
    # PDAL pre-pass signals
    "is_elm_low",
    "rough_hag",
    "log_cluster_size",
    # Relative / uncalibrated intensity
    "intensity_zero",
    "intensity_z_swath",
    "dz_p05_c5",
    "dz_p50_c5",
    "dz_p95_c5",
    "I_ratio_c5",
    "I_local_z_c5",
    "dz_p05_c20",
    "dz_p50_c20",
    "dz_p95_c20",
    "I_ratio_c20",
    "I_local_z_c20",
    # Optional Riegl extra dimensions (NaN when not present in LAS/COPC)
    "reflectance",
    "reflectance_local_z_c20",
    "amplitude",
    "amplitude_local_z_c20",
    "deviation",
    "deviation_local_z_c20",
    "pulse_width",
    # Multi-scale k-NN distance & radius-density profile
    "d_k1",
    "d_k5",
    "d_k15",
    "d_k31",
    "d_ratio_31_5",
    "d_mean_15",
    "n_neighbors_r1",
    "n_neighbors_r4",
    # Multi-scale 3D covariance geometry (k=10 fine scale & k=32 coarse scale)
    "planarity_k10",
    "linearity_k10",
    "sphericity_k10",
    "verticality_k10",
    "surface_variation_k10",
    "planarity_k32",
    "linearity_k32",
    "sphericity_k32",
    "verticality_k32",
    "surface_variation_k32",
    # Cross-swath overlap consistency (NaN outside flight-line overlap)
    "cross_swath_d3d",
)


def _is_copc_source(source: str) -> bool:
    low = source.lower()
    return low.startswith(("http://", "https://")) or low.endswith(".copc.laz")


def _format_pdal_bounds(bounds: tuple[float, float, float, float]) -> str:
    xmin, ymin, xmax, ymax = bounds
    return f"([{xmin}, {xmax}], [{ymin}, {ymax}])"


def read_and_prepass(
    source: str,
    bounds: tuple[float, float, float, float] | None = None,
    cluster_tolerance: float = 2.0,
    elm_cell: float = 10.0,
    elm_threshold: float = 1.0,
    threads: int = 4,
) -> np.ndarray:
    """Read a COPC/LAZ (optionally spatially cropped) and run the PDAL pre-pass.

    Important: Existing classifications are copied into ``OrigClass`` and reset to 1
    before running ``filters.elm``, ``filters.smrf``, and ``filters.hag_nn`` so training
    and inference compute identical features without label leakage.
    """
    # Avoid scanning optional external PDAL plugins (e.g. HDF/IceBridge) that can emit
    # noisy dlopen errors on conda-forge HDF5 ABI mismatches; all stages used here are built-in.
    os.environ.setdefault("PDAL_DRIVER_PATH", "/nonexistent")
    import pdal

    is_copc = _is_copc_source(source)
    reader: dict = {"type": "readers.copc" if is_copc else "readers.las", "filename": source}
    if is_copc:
        reader["threads"] = threads
        if bounds is not None:
            reader["bounds"] = _format_pdal_bounds(bounds)

    base_stages: list[dict] = [reader]
    if not is_copc and bounds is not None:
        base_stages.append({"type": "filters.crop", "bounds": _format_pdal_bounds(bounds)})

    base_stages.extend(
        [
            {"type": "filters.ferry", "dimensions": "Classification=>OrigClass"},
            {"type": "filters.assign", "value": "Classification = 1"},
            {"type": "filters.cluster", "tolerance": cluster_tolerance, "min_points": 1},
            {"type": "filters.elm", "cell": elm_cell, "threshold": elm_threshold},
            {"type": "filters.ferry", "dimensions": "Classification=>ElmClass"},
        ]
    )

    full_stages = base_stages + [
        {"type": "filters.smrf", "ignore": "Classification[7:7]"},
        {"type": "filters.hag_nn", "count": 6, "allow_extrapolation": True},
    ]

    try:
        pipe = pdal.Pipeline(json.dumps({"pipeline": full_stages}))
        pipe.execute()
        if not pipe.arrays:
            return np.empty(0)
        return pipe.arrays[0]
    except RuntimeError as exc:
        # Fallback for edge cases like pure-water patches where SMRF finds 0 ground returns
        logger.warning(
            "PDAL SMRF/HAG failed on %s (%s); falling back to quantile-based rough HAG.",
            source,
            exc,
        )
        pipe = pdal.Pipeline(json.dumps({"pipeline": base_stages}))
        pipe.execute()
        if not pipe.arrays:
            return np.empty(0)
        return pipe.arrays[0]


def _get_dim_case_insensitive(
    arr: np.ndarray, candidates: Sequence[str]
) -> np.ndarray | None:
    if arr.dtype.names is None:
        return None
    lookup = {name.lower(): name for name in arr.dtype.names}
    for cand in candidates:
        key = cand.lower()
        if key in lookup:
            return arr[lookup[key]].astype(np.float32)
    return None


def _robust_z_per_group(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.zeros(len(values), dtype=np.float32)
    for g in np.unique(groups):
        m = groups == g
        v = values[m]
        med = float(np.median(v))
        q25, q75 = np.percentile(v, [25, 75])
        out[m] = (v - med) / (float(q75 - q25) + EPS)
    return out


def _cell_ids(xy: np.ndarray, cell: float) -> np.ndarray:
    gx = np.floor((xy[:, 0] - xy[:, 0].min()) / cell).astype(np.int64)
    gy = np.floor((xy[:, 1] - xy[:, 1].min()) / cell).astype(np.int64)
    stride = int(gy.max()) + 1 if len(gy) else 1
    return gx * stride + gy


def _cell_local_z(values: np.ndarray, cell_id: np.ndarray) -> np.ndarray:
    s = pd.Series(values)
    g = s.groupby(cell_id, sort=False)
    med = g.transform("median").to_numpy(np.float32)
    q75 = g.transform(lambda x: np.percentile(x, 75)).to_numpy(np.float32)
    q25 = g.transform(lambda x: np.percentile(x, 25)).to_numpy(np.float32)
    return (values - med) / (q75 - q25 + 1.0)


def _grid_stats(
    xy: np.ndarray, z: np.ndarray, intensity: np.ndarray, cell: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cid = _cell_ids(xy, cell)
    df = pd.DataFrame({"cell": cid, "z": z, "I": intensity})
    g = df.groupby("cell", sort=False)

    z_p05 = g["z"].transform(lambda s: np.percentile(s, 5)).to_numpy(np.float32)
    z_p50 = g["z"].transform("median").to_numpy(np.float32)
    z_p95 = g["z"].transform(lambda s: np.percentile(s, 95)).to_numpy(np.float32)
    i_med = g["I"].transform("median").to_numpy(np.float32)
    i_iqr = (
        g["I"]
        .transform(lambda s: np.percentile(s, 75) - np.percentile(s, 25))
        .to_numpy(np.float32)
    )
    return cid, z_p05, z_p50, z_p95, i_med, i_iqr


def _cross_swath_nn_dist(
    xyz: np.ndarray, psid: np.ndarray, overlap_2d_radius: float = 5.0, max_dist: float = 10.0
) -> np.ndarray:
    """3D distance to nearest point from a different flight line (only inside 2D overlap)."""
    uniq = np.unique(psid)
    out = np.full(len(xyz), np.nan, dtype=np.float32)
    if len(uniq) < 2:
        return out

    xy_all = xyz[:, :2]
    for s in uniq:
        in_s = psid == s
        other = ~in_s
        if not np.any(other):
            continue
        tree_2d = cKDTree(xy_all[other])
        d2d, _ = tree_2d.query(
            xy_all[in_s], k=1, distance_upper_bound=overlap_2d_radius, workers=-1
        )
        in_overlap = np.isfinite(d2d)
        if not np.any(in_overlap):
            continue

        idx_s = np.flatnonzero(in_s)[in_overlap]
        tree_3d = cKDTree(xyz[other])
        d3d, _ = tree_3d.query(xyz[idx_s], k=1, distance_upper_bound=max_dist, workers=-1)
        out[idx_s] = np.where(np.isfinite(d3d), d3d, max_dist)
    return out


def _knn_covariance_features(
    xyz: np.ndarray,
    knn_indices: np.ndarray,
    k: int,
    chunk_size: int = 50_000,
) -> dict[str, np.ndarray]:
    """Vectorized 3D covariance eigenvalue descriptors over k-NN neighborhoods."""
    n = len(xyz)
    out = {name: np.full(n, np.nan, dtype=np.float32) for name in GEOM_FEATURE_NAMES}
    k_eff = min(k, knn_indices.shape[1])
    if k_eff < 3 or n < 3:
        return out

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        pts = xyz[knn_indices[start:end, :k_eff]]  # (B, k, 3)
        centered = pts - pts.mean(axis=1, keepdims=True)
        cov = np.einsum("bki,bkj->bij", centered, centered) / float(k_eff)
        evals, evecs = np.linalg.eigh(cov)  # ascending: e3 <= e2 <= e1
        evals = np.maximum(evals, 0.0)
        e3 = evals[:, 0]
        e2 = evals[:, 1]
        e1 = evals[:, 2]
        esum = e1 + e2 + e3 + EPS

        out["planarity"][start:end] = ((e2 - e3) / (e1 + EPS)).astype(np.float32)
        out["linearity"][start:end] = ((e1 - e2) / (e1 + EPS)).astype(np.float32)
        out["sphericity"][start:end] = (e3 / (e1 + EPS)).astype(np.float32)
        out["surface_variation"][start:end] = (e3 / esum).astype(np.float32)
        out["verticality"][start:end] = (1.0 - np.abs(evecs[:, 2, 0])).astype(np.float32)

    return out


def extract_features(
    arr: np.ndarray,
    radii: tuple[float, float] = (1.0, 4.0),
    knn_k: int = 32,
    cross_swath_max_dist: float = 10.0,
) -> pd.DataFrame:
    """Extract the full feature table from a PDAL structured point array."""
    n = len(arr)
    if n == 0:
        return pd.DataFrame(columns=list(FEATURE_COLUMNS), dtype=np.float32)

    x = arr["X"].astype(np.float64)
    y = arr["Y"].astype(np.float64)
    z = arr["Z"].astype(np.float64)
    xyz = np.column_stack([x - x.min(), y - y.min(), z - z.min()])

    intensity = _get_dim_case_insensitive(arr, ("Intensity",))
    if intensity is None:
        intensity = np.zeros(n, dtype=np.float32)

    ret_num = _get_dim_case_insensitive(arr, ("ReturnNumber",))
    if ret_num is None:
        ret_num = np.ones(n, dtype=np.float32)
    num_ret = _get_dim_case_insensitive(arr, ("NumberOfReturns",))
    if num_ret is None:
        num_ret = np.ones(n, dtype=np.float32)
    num_ret = np.maximum(num_ret, 1.0)

    psid_raw = _get_dim_case_insensitive(arr, ("PointSourceId",))
    psid = np.zeros(n, dtype=np.int32) if psid_raw is None else psid_raw.astype(np.int32)

    scan_angle = _get_dim_case_insensitive(arr, ("ScanAngleRank", "ScanAngle"))
    abs_scan_angle = np.zeros(n, dtype=np.float32) if scan_angle is None else np.abs(scan_angle)

    edge_flag = _get_dim_case_insensitive(arr, ("EdgeOfFlightLine",))
    if edge_flag is None:
        edge_flag = np.zeros(n, dtype=np.float32)

    scan_channel = _get_dim_case_insensitive(arr, ("ScanChannel",))
    if scan_channel is None:
        scan_channel = np.full(n, np.nan, dtype=np.float32)

    elm_class = _get_dim_case_insensitive(arr, ("ElmClass",))
    is_elm_low = np.zeros(n, dtype=np.float32) if elm_class is None else (elm_class == 7).astype(np.float32)

    rough_hag = _get_dim_case_insensitive(arr, ("HeightAboveGround",))

    # Cluster size from PDAL filters.cluster
    cid = _get_dim_case_insensitive(arr, ("ClusterID",))
    if cid is None:
        log_cluster_size = np.full(n, np.nan, dtype=np.float32)
    else:
        _, inv, counts = np.unique(cid.astype(np.int64), return_inverse=True, return_counts=True)
        log_cluster_size = np.log1p(counts[inv].astype(np.float32))

    feats: dict[str, np.ndarray] = {
        "ret_num": ret_num,
        "num_ret": num_ret,
        "ret_ratio": ret_num / num_ret,
        "is_last_ret": (ret_num == num_ret).astype(np.float32),
        "is_single_ret": (num_ret == 1).astype(np.float32),
        "abs_scan_angle": abs_scan_angle,
        "edge_of_flight_line": edge_flag,
        "scan_channel": scan_channel,
        "is_elm_low": is_elm_low,
        "log_cluster_size": log_cluster_size,
        "intensity_zero": (intensity == 0).astype(np.float32),
        "intensity_z_swath": _robust_z_per_group(intensity, psid),
    }

    # 2D grid elevation & local intensity contrast at 5m and 20m
    cell20_id = None
    for cell in (5.0, 20.0):
        c_id, z05, z50, z95, imed, iiqr = _grid_stats(xyz[:, :2], xyz[:, 2], intensity, cell=cell)
        tag = f"c{int(cell)}"
        feats[f"dz_p05_{tag}"] = (xyz[:, 2] - z05).astype(np.float32)
        feats[f"dz_p50_{tag}"] = (xyz[:, 2] - z50).astype(np.float32)
        feats[f"dz_p95_{tag}"] = (xyz[:, 2] - z95).astype(np.float32)
        feats[f"I_ratio_{tag}"] = intensity / (imed + 1.0)
        feats[f"I_local_z_{tag}"] = (intensity - imed) / (iiqr + 1.0)
        if cell == 20.0:
            cell20_id = c_id

    feats["rough_hag"] = rough_hag if rough_hag is not None else feats["dz_p05_c20"]

    # Optional Riegl waveform / calibration dimensions
    assert cell20_id is not None
    for col_name, candidates, add_local_z in (
        ("reflectance", ("Reflectance",), True),
        ("amplitude", ("Amplitude",), True),
        ("deviation", ("Deviation",), True),
        ("pulse_width", ("Pulse width", "PulseWidth", "Pulse_Width"), False),
    ):
        vals = _get_dim_case_insensitive(arr, candidates)
        if vals is None:
            feats[col_name] = np.full(n, np.nan, dtype=np.float32)
            if add_local_z:
                feats[f"{col_name}_local_z_c20"] = np.full(n, np.nan, dtype=np.float32)
        else:
            feats[col_name] = vals
            if add_local_z:
                feats[f"{col_name}_local_z_c20"] = _cell_local_z(vals, cell20_id)

    # Multi-scale k-NN distance profile & radius neighbor counts
    k_eff = min(knn_k, n)
    tree = cKDTree(xyz)
    dists, indices = tree.query(xyz, k=k_eff, workers=-1)
    if k_eff == 1:
        dists = dists[:, None]
        indices = indices[:, None]

    def _kcol(idx: int) -> np.ndarray:
        if idx < k_eff:
            return dists[:, idx].astype(np.float32)
        return np.full(n, np.nan, dtype=np.float32)

    feats["d_k1"] = _kcol(1)
    feats["d_k5"] = _kcol(5)
    feats["d_k15"] = _kcol(15)
    feats["d_k31"] = _kcol(31)
    feats["d_ratio_31_5"] = feats["d_k31"] / (feats["d_k5"] + EPS)
    end_15 = min(16, k_eff)
    feats["d_mean_15"] = (
        dists[:, 1:end_15].mean(axis=1).astype(np.float32)
        if end_15 > 1
        else np.full(n, np.nan, dtype=np.float32)
    )

    for radius, rtag in zip(radii, ("r1", "r4")):
        counts = tree.query_ball_point(xyz, r=float(radius), return_length=True, workers=-1)
        feats[f"n_neighbors_{rtag}"] = np.maximum(np.asarray(counts, dtype=np.float32) - 1.0, 0.0)

    # Multi-scale 3D covariance geometry (fine k=10 and coarse k=32)
    for k_scale, suffix in ((10, "k10"), (32, "k32")):
        cov_feats = _knn_covariance_features(xyz, indices, k=k_scale)
        for gname, vals in cov_feats.items():
            feats[f"{gname}_{suffix}"] = vals

    # Cross-swath overlap distance
    feats["cross_swath_d3d"] = _cross_swath_nn_dist(xyz, psid, max_dist=cross_swath_max_dist)

    return pd.DataFrame({col: feats[col] for col in FEATURE_COLUMNS})


def core_mask(arr: np.ndarray, core_bounds: tuple[float, float, float, float]) -> np.ndarray:
    """Boolean mask selecting points inside the unbuffered core XY bounds."""
    xmin, ymin, xmax, ymax = core_bounds
    x = arr["X"]
    y = arr["Y"]
    return (x >= xmin) & (x < xmax) & (y >= ymin) & (y < ymax)
