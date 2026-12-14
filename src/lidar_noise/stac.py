"""Query Hakai STAC COPC assets and sample buffered interior spatial patches."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from pystac_client import Client
from shapely.geometry import Point, box, shape

DEFAULT_STAC_URL = "https://hive.hakai.org/stac/"
DEFAULT_COLLECTION = "aco-surveys"
DEFAULT_ASSET_KEY = "pointcloud"


@dataclass(frozen=True)
class SurveyCOPC:
    """Metadata for a single survey COPC asset in STAC."""

    survey_id: str
    title: str
    year: int | None
    datetime: str | None
    project: int | None
    crs: str | None
    href: str
    point_count: int | None
    file_size_bytes: int | None
    proj_bbox: tuple[float, float, float, float]
    proj_geometry: dict[str, Any] | None
    dimensions: tuple[str, ...]

    def to_record(self) -> dict[str, Any]:
        rec = asdict(self)
        rec["dimensions"] = ",".join(self.dimensions)
        rec["proj_xmin"], rec["proj_ymin"], rec["proj_xmax"], rec["proj_ymax"] = self.proj_bbox
        del rec["proj_bbox"]
        del rec["proj_geometry"]
        return rec


@dataclass(frozen=True)
class PatchBounds:
    """Core and buffered XY bounds (in projected meters) for a single patch."""

    patch_id: str
    survey_id: str
    core: tuple[float, float, float, float]
    buffered: tuple[float, float, float, float]
    targeted: bool = False


@dataclass(frozen=True)
class NoiseProbeResult:
    """Coarse-octree COPC noise summary and hotspot XY coordinates for one survey."""

    survey_id: str
    n_coarse: int
    n_c7: int
    n_c18: int
    n_withheld: int
    noise_rate: float
    noise_xy: np.ndarray  # shape (M, 2) float64 of detected coarse noise coordinates


def probe_survey_noise(
    survey: SurveyCOPC,
    resolution: float = 50.0,
    include_withheld: bool = False,
    threads: int = 4,
    max_hotspots: int = 5000,
    seed: int = 42,
) -> NoiseProbeResult:
    """Stream only the coarse COPC octree levels to measure noise rate and locate hotspots."""
    import pdal

    pipe = pdal.Pipeline(
        json.dumps(
            {
                "pipeline": [
                    {
                        "type": "readers.copc",
                        "filename": survey.href,
                        "resolution": float(resolution),
                        "threads": int(threads),
                    }
                ]
            }
        )
    )
    pipe.execute()
    if not pipe.arrays or len(pipe.arrays[0]) == 0:
        return NoiseProbeResult(
            survey_id=survey.survey_id,
            n_coarse=0,
            n_c7=0,
            n_c18=0,
            n_withheld=0,
            noise_rate=0.0,
            noise_xy=np.empty((0, 2), dtype=np.float64),
        )

    arr = pipe.arrays[0]
    cls = arr["Classification"]
    c7_mask = cls == 7
    c18_mask = cls == 18
    wh_mask = (
        (arr["Withheld"] > 0)
        if (arr.dtype.names and "Withheld" in arr.dtype.names)
        else np.zeros(len(arr), dtype=bool)
    )

    noise_mask = c7_mask | c18_mask | (wh_mask if include_withheld else False)
    n_coarse = len(arr)
    n_c7 = int(np.sum(c7_mask))
    n_c18 = int(np.sum(c18_mask))
    n_wh = int(np.sum(wh_mask))
    n_noise = int(np.sum(noise_mask))

    xy = np.column_stack([arr["X"][noise_mask], arr["Y"][noise_mask]]).astype(np.float64)
    if len(xy) > max_hotspots:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(xy), size=max_hotspots, replace=False)
        xy = xy[idx]

    return NoiseProbeResult(
        survey_id=survey.survey_id,
        n_coarse=n_coarse,
        n_c7=n_c7,
        n_c18=n_c18,
        n_withheld=n_wh,
        noise_rate=float(n_noise) / max(n_coarse, 1),
        noise_xy=xy,
    )


def _extract_xy_bbox(proj_bbox: list[float] | None) -> tuple[float, float, float, float] | None:
    if not proj_bbox:
        return None
    if len(proj_bbox) == 6:
        return (float(proj_bbox[0]), float(proj_bbox[1]), float(proj_bbox[3]), float(proj_bbox[4]))
    if len(proj_bbox) == 4:
        return (float(proj_bbox[0]), float(proj_bbox[1]), float(proj_bbox[2]), float(proj_bbox[3]))
    return None


def list_copc_surveys(
    stac_url: str = DEFAULT_STAC_URL,
    collection: str = DEFAULT_COLLECTION,
    asset_key: str = DEFAULT_ASSET_KEY,
    since: str | None = "2024-01-01",
    until: str | None = None,
    survey_ids: list[str] | None = None,
    max_items: int | None = None,
) -> list[SurveyCOPC]:
    """Query STAC and return surveys that have a COPC pointcloud asset."""
    client = Client.open(stac_url)

    dt_filter: str | None = None
    if since and until:
        dt_filter = f"{since}/{until}"
    elif since:
        dt_filter = f"{since}/.."
    elif until:
        dt_filter = f"../{until}"

    search_kwargs: dict[str, Any] = {"collections": [collection]}
    if dt_filter:
        search_kwargs["datetime"] = dt_filter
    if survey_ids:
        search_kwargs["ids"] = survey_ids
    if max_items:
        search_kwargs["max_items"] = max_items

    search = client.search(**search_kwargs)
    surveys: list[SurveyCOPC] = []

    for item in search.items():
        asset = item.assets.get(asset_key)
        if asset is None:
            continue
        href = asset.href
        if not href:
            continue

        extra = asset.extra_fields
        xy_bbox = _extract_xy_bbox(extra.get("proj:bbox"))
        if xy_bbox is None:
            continue

        schemas = extra.get("pc:schemas") or []
        dim_names = tuple(s["name"] for s in schemas if isinstance(s, dict) and "name" in s)

        props = item.properties
        surveys.append(
            SurveyCOPC(
                survey_id=item.id,
                title=str(props.get("title") or item.id),
                year=props.get("aco:year"),
                datetime=props.get("datetime"),
                project=props.get("aco:project"),
                crs=extra.get("proj:code") or props.get("aco:crs"),
                href=href,
                point_count=extra.get("pc:count"),
                file_size_bytes=extra.get("file:size"),
                proj_bbox=xy_bbox,
                proj_geometry=extra.get("proj:geometry"),
                dimensions=dim_names,
            )
        )

    surveys.sort(key=lambda s: (s.datetime or "", s.survey_id), reverse=True)
    return surveys


def sample_interior_patches(
    survey: SurveyCOPC,
    n_patches: int = 4,
    patch_size: float = 100.0,
    buffer: float = 20.0,
    seed: int = 42,
    min_separation: float | None = None,
    max_attempts: int = 5000,
) -> list[PatchBounds]:
    """Sample non-overlapping square patches strictly inside a survey's footprint polygon."""
    rng = np.random.default_rng(seed)
    half = patch_size / 2.0
    sep = min_separation if min_separation is not None else patch_size * 1.5

    footprint = (
        shape(survey.proj_geometry)
        if survey.proj_geometry is not None
        else box(*survey.proj_bbox)
    )
    if not footprint.is_valid:
        footprint = footprint.buffer(0)

    # Prefer centers whose full core patch lies inside the survey footprint
    eroded = footprint.buffer(-half)
    target_geom = eroded if (not eroded.is_empty and eroded.area > 0) else footprint
    minx, miny, maxx, maxy = target_geom.bounds

    centers: list[tuple[float, float]] = []
    for _ in range(max_attempts):
        if len(centers) >= n_patches:
            break
        cx = float(rng.uniform(minx, maxx))
        cy = float(rng.uniform(miny, maxy))
        if not target_geom.contains(Point(cx, cy)):
            continue
        if any(np.hypot(cx - ox, cy - oy) < sep for ox, oy in centers):
            continue
        centers.append((cx, cy))

    patches: list[PatchBounds] = []
    for idx, (cx, cy) in enumerate(centers):
        core = (cx - half, cy - half, cx + half, cy + half)
        buffered = (
            core[0] - buffer,
            core[1] - buffer,
            core[2] + buffer,
            core[3] + buffer,
        )
        patches.append(
            PatchBounds(
                patch_id=f"{survey.survey_id}_p{idx:03d}",
                survey_id=survey.survey_id,
                core=core,
                buffered=buffered,
            )
        )
    return patches


def sample_noise_targeted_patches(
    survey: SurveyCOPC,
    noise_xy: np.ndarray,
    n_patches: int = 4,
    noise_patch_frac: float = 0.75,
    patch_size: float = 100.0,
    buffer: float = 20.0,
    seed: int = 42,
    min_separation: float | None = None,
) -> list[PatchBounds]:
    """Place most patches around detected noise hotspots, plus random clean background patches."""
    if len(noise_xy) == 0 or noise_patch_frac <= 0.0:
        return sample_interior_patches(
            survey=survey,
            n_patches=n_patches,
            patch_size=patch_size,
            buffer=buffer,
            seed=seed,
            min_separation=min_separation,
        )

    rng = np.random.default_rng(seed)
    half = patch_size / 2.0
    sep = min_separation if min_separation is not None else patch_size * 1.5
    jitter = patch_size * 0.25

    n_targeted = min(n_patches, max(1, round(n_patches * noise_patch_frac)))
    footprint = (
        shape(survey.proj_geometry)
        if survey.proj_geometry is not None
        else box(*survey.proj_bbox)
    )
    if not footprint.is_valid:
        footprint = footprint.buffer(0)

    centers: list[tuple[float, float, bool]] = []
    order = rng.permutation(len(noise_xy))
    for i in order:
        if len(centers) >= n_targeted:
            break
        cx = float(noise_xy[i, 0] + rng.uniform(-jitter, jitter))
        cy = float(noise_xy[i, 1] + rng.uniform(-jitter, jitter))
        if not footprint.contains(Point(cx, cy)):
            cx, cy = float(noise_xy[i, 0]), float(noise_xy[i, 1])
        if any(np.hypot(cx - ox, cy - oy) < sep for ox, oy, _ in centers):
            continue
        centers.append((cx, cy, True))

    # Fill remaining slots with random interior background patches
    eroded = footprint.buffer(-half)
    target_geom = eroded if (not eroded.is_empty and eroded.area > 0) else footprint
    minx, miny, maxx, maxy = target_geom.bounds
    for _ in range(5000):
        if len(centers) >= n_patches:
            break
        cx = float(rng.uniform(minx, maxx))
        cy = float(rng.uniform(miny, maxy))
        if not target_geom.contains(Point(cx, cy)):
            continue
        if any(np.hypot(cx - ox, cy - oy) < sep for ox, oy, _ in centers):
            continue
        centers.append((cx, cy, False))

    patches: list[PatchBounds] = []
    for idx, (cx, cy, is_targeted) in enumerate(centers):
        core = (cx - half, cy - half, cx + half, cy + half)
        buffered = (
            core[0] - buffer,
            core[1] - buffer,
            core[2] + buffer,
            core[3] + buffer,
        )
        patches.append(
            PatchBounds(
                patch_id=f"{survey.survey_id}_p{idx:03d}",
                survey_id=survey.survey_id,
                core=core,
                buffered=buffered,
                targeted=is_targeted,
            )
        )
    return patches
