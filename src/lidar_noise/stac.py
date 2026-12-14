"""Query Hakai STAC COPC assets and sample buffered interior spatial patches."""

from __future__ import annotations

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
