"""Build Parquet feature shards from remote COPC patches or local LAZ/LAS files."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lidar_noise.features import core_mask, extract_features, read_and_prepass
from lidar_noise.stac import PatchBounds, SurveyCOPC

logger = logging.getLogger(__name__)

NOISE_CLASSES = (7, 18)


def _subsample_training_rows(
    df: pd.DataFrame,
    orig_class: np.ndarray,
    withheld: np.ndarray,
    clean_keep_frac: float = 0.15,
    hard_negative_hag_low: float = -0.3,
    hard_negative_dk15_quantile: float = 0.95,
    seed: int = 42,
) -> np.ndarray:
    """Keep 100% of noise/withheld points + hard negatives + random clean subsample."""
    n = len(df)
    if clean_keep_frac >= 1.0 or n == 0:
        return np.ones(n, dtype=bool)

    rng = np.random.default_rng(seed)
    is_noise = np.isin(orig_class, NOISE_CLASSES) | (withheld > 0)

    # Always retain hard negatives (sparse/high/below-ground clean points) so the model
    # learns not to over-flag wires, tree tips, and terrain breaks.
    dk15 = df["d_k15"].to_numpy()
    dk15_finite = dk15[np.isfinite(dk15)]
    dk15_thr = float(np.quantile(dk15_finite, hard_negative_dk15_quantile)) if len(dk15_finite) else np.inf
    is_hard_neg = (df["rough_hag"].to_numpy() < hard_negative_hag_low) | (dk15 >= dk15_thr)

    rand_keep = rng.random(n) < clean_keep_frac
    return is_noise | is_hard_neg | rand_keep


def extract_patch_to_parquet(
    source: str,
    patch: PatchBounds,
    out_path: Path,
    clean_keep_frac: float = 0.2,
    cluster_tolerance: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream a buffered COPC patch, extract features, crop buffer, and write Parquet."""
    arr = read_and_prepass(
        source=source,
        bounds=patch.buffered,
        cluster_tolerance=cluster_tolerance,
    )
    if len(arr) == 0:
        return {"patch_id": patch.patch_id, "survey_id": patch.survey_id, "n_core": 0, "status": "empty"}

    feats = extract_features(arr)
    mask = core_mask(arr, patch.core)
    arr_core = arr[mask]
    feats_core = feats.loc[mask].reset_index(drop=True)

    n_core = len(arr_core)
    if n_core == 0:
        return {"patch_id": patch.patch_id, "survey_id": patch.survey_id, "n_core": 0, "status": "empty_core"}

    orig_class = arr_core["OrigClass"].astype(np.int16)
    withheld = (
        arr_core["Withheld"].astype(np.int8)
        if arr_core.dtype.names and "Withheld" in arr_core.dtype.names
        else np.zeros(n_core, dtype=np.int8)
    )

    n_c2 = int(np.sum(orig_class == 2))
    n_c7 = int(np.sum(orig_class == 7))
    n_c18 = int(np.sum(orig_class == 18))
    n_withheld = int(np.sum(withheld > 0))

    keep = _subsample_training_rows(
        feats_core,
        orig_class=orig_class,
        withheld=withheld,
        clean_keep_frac=clean_keep_frac,
        seed=seed,
    )

    out_df = feats_core.loc[keep].reset_index(drop=True)
    out_df["X"] = arr_core["X"][keep].astype(np.float64)
    out_df["Y"] = arr_core["Y"][keep].astype(np.float64)
    out_df["Z"] = arr_core["Z"][keep].astype(np.float32)
    out_df["orig_class"] = orig_class[keep]
    out_df["withheld"] = withheld[keep]
    out_df["survey_id"] = patch.survey_id
    out_df["patch_id"] = patch.patch_id

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    return {
        "patch_id": patch.patch_id,
        "survey_id": patch.survey_id,
        "n_core": n_core,
        "n_saved": len(out_df),
        "n_ground_c2": n_c2,
        "n_low_noise_c7": n_c7,
        "n_high_noise_c18": n_c18,
        "n_withheld": n_withheld,
        "core_xmin": patch.core[0],
        "core_ymin": patch.core[1],
        "core_xmax": patch.core[2],
        "core_ymax": patch.core[3],
        "parquet": str(out_path),
        "status": "ok",
    }


def extract_local_file_to_parquet(
    las_path: Path,
    out_path: Path,
    survey_id: str | None = None,
    clean_keep_frac: float = 0.25,
    cluster_tolerance: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract features from an entire local LAS/LAZ/COPC file into a Parquet shard."""
    sid = survey_id or las_path.stem
    arr = read_and_prepass(source=str(las_path), bounds=None, cluster_tolerance=cluster_tolerance)
    if len(arr) == 0:
        return {"patch_id": las_path.stem, "survey_id": sid, "n_core": 0, "status": "empty"}

    feats = extract_features(arr)
    orig_class = arr["OrigClass"].astype(np.int16)
    withheld = (
        arr["Withheld"].astype(np.int8)
        if arr.dtype.names and "Withheld" in arr.dtype.names
        else np.zeros(len(arr), dtype=np.int8)
    )

    keep = _subsample_training_rows(
        feats, orig_class=orig_class, withheld=withheld, clean_keep_frac=clean_keep_frac, seed=seed
    )
    out_df = feats.loc[keep].reset_index(drop=True)
    out_df["X"] = arr["X"][keep].astype(np.float64)
    out_df["Y"] = arr["Y"][keep].astype(np.float64)
    out_df["Z"] = arr["Z"][keep].astype(np.float32)
    out_df["orig_class"] = orig_class[keep]
    out_df["withheld"] = withheld[keep]
    out_df["survey_id"] = sid
    out_df["patch_id"] = las_path.stem

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    return {
        "patch_id": las_path.stem,
        "survey_id": sid,
        "n_core": len(arr),
        "n_saved": len(out_df),
        "n_ground_c2": int(np.sum(orig_class == 2)),
        "n_low_noise_c7": int(np.sum(orig_class == 7)),
        "n_high_noise_c18": int(np.sum(orig_class == 18)),
        "n_withheld": int(np.sum(withheld > 0)),
        "parquet": str(out_path),
        "status": "ok",
    }


def summarize_survey_labels(surveys: list[SurveyCOPC], manifest: pd.DataFrame) -> pd.DataFrame:
    """Aggregate class counts per survey from a sampled patch manifest."""
    if manifest.empty:
        return pd.DataFrame()
    return (
        manifest.groupby("survey_id", as_index=False)[
            ["n_core", "n_saved", "n_ground_c2", "n_low_noise_c7", "n_high_noise_c18", "n_withheld"]
        ]
        .sum()
        .assign(
            noise_pct=lambda d: 100.0
            * (d["n_low_noise_c7"] + d["n_high_noise_c18"])
            / np.maximum(d["n_core"], 1)
        )
    )
