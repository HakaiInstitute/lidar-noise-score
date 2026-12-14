"""Score local LAZ/COPC files or remote COPC patches and write NoiseProb ExtraBytes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import laspy
import numpy as np

from lidar_noise.features import core_mask, extract_features, read_and_prepass
from lidar_noise.model import NoiseModelBundle


def _write_scored_array_to_laz(
    arr: np.ndarray,
    probs: np.ndarray,
    rough_hag: np.ndarray,
    out_path: Path,
    apply_class_threshold: float | None = None,
) -> None:
    """Write a PDAL structured array + NoiseProb/RoughHAG ExtraBytes to a LAS 1.4 LAZ file."""
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.offsets = np.array([arr["X"].min(), arr["Y"].min(), arr["Z"].min()], dtype=np.float64)
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)

    las = laspy.LasData(header)
    las.x = arr["X"]
    las.y = arr["Y"]
    las.z = arr["Z"]

    names = set(arr.dtype.names or ())
    if "Intensity" in names:
        las.intensity = np.clip(arr["Intensity"], 0, 65535).astype(np.uint16)
    if "ReturnNumber" in names:
        las.return_number = np.clip(arr["ReturnNumber"], 0, 15).astype(np.uint8)
    if "NumberOfReturns" in names:
        las.number_of_returns = np.clip(arr["NumberOfReturns"], 0, 15).astype(np.uint8)
    if "PointSourceId" in names:
        las.point_source_id = np.clip(arr["PointSourceId"], 0, 65535).astype(np.uint16)
    if "GpsTime" in names:
        las.gps_time = arr["GpsTime"].astype(np.float64)
    if "ScanAngleRank" in names:
        las.scan_angle = np.clip(np.round(arr["ScanAngleRank"] / 0.006), -30000, 30000).astype(
            np.int16
        )

    orig_cls = (
        arr["OrigClass"].astype(np.uint8)
        if "OrigClass" in names
        else np.ones(len(arr), dtype=np.uint8)
    )
    if apply_class_threshold is not None:
        new_cls = orig_cls.copy()
        flagged = probs >= apply_class_threshold
        new_cls[flagged & (rough_hag <= 0.0)] = 7
        new_cls[flagged & (rough_hag > 0.0)] = 18
        las.classification = new_cls
    else:
        las.classification = orig_cls

    las.add_extra_dim(laspy.ExtraBytesParams(name="NoiseProb", type=np.float32))
    las.add_extra_dim(laspy.ExtraBytesParams(name="RoughHAG", type=np.float32))
    las.add_extra_dim(laspy.ExtraBytesParams(name="OrigClass", type=np.uint8))
    las["NoiseProb"] = probs.astype(np.float32)
    las["RoughHAG"] = rough_hag.astype(np.float32)
    las["OrigClass"] = orig_cls

    out_path.parent.mkdir(parents=True, exist_ok=True)
    las.write(str(out_path))


def score_source(
    model: NoiseModelBundle,
    source: str,
    out_path: Path,
    core_bounds: tuple[float, float, float, float] | None = None,
    buffer: float = 20.0,
    apply_class_threshold: float | None = None,
    cluster_tolerance: float = 2.0,
) -> dict[str, Any]:
    """Run feature extraction and LightGBM inference on a local file or remote COPC bbox."""
    read_bounds: tuple[float, float, float, float] | None = None
    if core_bounds is not None:
        read_bounds = (
            core_bounds[0] - buffer,
            core_bounds[1] - buffer,
            core_bounds[2] + buffer,
            core_bounds[3] + buffer,
        )

    arr = read_and_prepass(source=source, bounds=read_bounds, cluster_tolerance=cluster_tolerance)
    if len(arr) == 0:
        return {"n_points": 0, "n_flagged": 0, "status": "empty"}

    feats = extract_features(arr)
    probs = model.predict_proba(feats)
    rough_hag = feats["rough_hag"].to_numpy(np.float32)

    if core_bounds is not None:
        mask = core_mask(arr, core_bounds)
        arr = arr[mask]
        probs = probs[mask]
        rough_hag = rough_hag[mask]

    if len(arr) == 0:
        return {"n_points": 0, "n_flagged": 0, "status": "empty_core"}

    # Preserve original header/VLRs when scoring an uncropped local LAS/LAZ file
    src_path = Path(source)
    if core_bounds is None and src_path.exists() and not source.lower().endswith(".copc.laz"):
        las = laspy.read(str(src_path))
        if len(las) == len(arr):
            if "NoiseProb" not in las.point_format.extra_dimension_names:
                las.add_extra_dim(laspy.ExtraBytesParams(name="NoiseProb", type=np.float32))
            las["NoiseProb"] = probs.astype(np.float32)
            if apply_class_threshold is not None:
                cls = np.array(las.classification, dtype=np.uint8)
                flagged = probs >= apply_class_threshold
                cls[flagged & (rough_hag <= 0.0)] = 7
                cls[flagged & (rough_hag > 0.0)] = 18
                las.classification = cls
            out_path.parent.mkdir(parents=True, exist_ok=True)
            las.write(str(out_path))
        else:
            _write_scored_array_to_laz(arr, probs, rough_hag, out_path, apply_class_threshold)
    else:
        _write_scored_array_to_laz(arr, probs, rough_hag, out_path, apply_class_threshold)

    thr = apply_class_threshold if apply_class_threshold is not None else model.recommended_threshold
    orig_cls = arr["OrigClass"] if arr.dtype.names and "OrigClass" in arr.dtype.names else np.ones(len(arr))
    unflagged_high_prob = int(np.sum((probs >= thr) & (~np.isin(orig_cls, (7, 18)))))

    return {
        "n_points": len(arr),
        "threshold": float(thr),
        "n_above_threshold": int(np.sum(probs >= thr)),
        "n_unflagged_candidates": unflagged_high_prob,
        "max_prob": float(probs.max()),
        "out_path": str(out_path),
        "status": "ok",
    }
