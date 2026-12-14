#!/usr/bin/env python3
"""Sample buffered patches from Hakai STAC COPCs (or local LAZ files) and extract features."""

from __future__ import annotations

import glob
from pathlib import Path

import click
import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import track
from rich.table import Table

from lidar_noise.dataset import (
    extract_local_file_to_parquet,
    extract_patch_to_parquet,
    summarize_survey_labels,
)
from lidar_noise.stac import (
    DEFAULT_COLLECTION,
    DEFAULT_STAC_URL,
    NoiseProbeResult,
    SurveyCOPC,
    list_copc_surveys,
    probe_survey_noise,
    sample_interior_patches,
    sample_noise_targeted_patches,
)

console = Console()


def _probe_and_rank_surveys(
    surveys: list[SurveyCOPC],
    cache_dir: Path,
    probe_resolution: float,
    include_withheld: bool,
    seed: int,
) -> tuple[list[SurveyCOPC], dict[str, NoiseProbeResult]]:
    """Probe coarse COPC octree levels (with on-disk caching) and rank by noise presence."""
    probe_csv = cache_dir / "noise_probe.csv"
    hotspots_npz = cache_dir / "noise_hotspots.npz"

    cached_rows: dict[str, dict] = {}
    cached_xy: dict[str, np.ndarray] = {}
    if probe_csv.exists():
        cdf = pd.read_csv(probe_csv)
        cached_rows = {str(r["survey_id"]): r for r in cdf.to_dict(orient="records")}
    if hotspots_npz.exists():
        with np.load(hotspots_npz) as npz:
            cached_xy = {k: npz[k] for k in npz.files}

    results: dict[str, NoiseProbeResult] = {}
    to_probe = [s for s in surveys if s.survey_id not in cached_rows]

    for s in surveys:
        if s.survey_id in cached_rows:
            r = cached_rows[s.survey_id]
            results[s.survey_id] = NoiseProbeResult(
                survey_id=s.survey_id,
                n_coarse=int(r["n_coarse"]),
                n_c7=int(r["n_c7"]),
                n_c18=int(r["n_c18"]),
                n_withheld=int(r["n_withheld"]),
                noise_rate=float(r["noise_rate"]),
                noise_xy=cached_xy.get(s.survey_id, np.empty((0, 2), dtype=np.float64)),
            )

    if to_probe:
        console.print(
            f"Probing coarse COPC octree (res={probe_resolution}m) for "
            f"[bold]{len(to_probe)}[/bold] surveys ({len(surveys) - len(to_probe)} cached)..."
        )
        for i, survey in enumerate(track(to_probe, description="Probing COPC noise")):
            try:
                res = probe_survey_noise(
                    survey=survey,
                    resolution=probe_resolution,
                    include_withheld=include_withheld,
                    seed=seed + i,
                )
            except Exception as exc:  # noqa: BLE001
                console.print(f"[yellow]Probe failed for {survey.survey_id}: {exc}[/yellow]")
                res = NoiseProbeResult(
                    survey_id=survey.survey_id,
                    n_coarse=0,
                    n_c7=0,
                    n_c18=0,
                    n_withheld=0,
                    noise_rate=0.0,
                    noise_xy=np.empty((0, 2), dtype=np.float64),
                )
            results[survey.survey_id] = res
            cached_rows[survey.survey_id] = {
                "survey_id": res.survey_id,
                "n_coarse": res.n_coarse,
                "n_c7": res.n_c7,
                "n_c18": res.n_c18,
                "n_withheld": res.n_withheld,
                "noise_rate": res.noise_rate,
                "n_hotspots": len(res.noise_xy),
            }
            cached_xy[survey.survey_id] = res.noise_xy

        cache_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(list(cached_rows.values())).sort_values(
            "noise_rate", ascending=False
        ).to_csv(probe_csv, index=False)
        np.savez_compressed(hotspots_npz, **cached_xy)

    # Prioritize surveys with more detected noise (count + rate), keeping highest-noise first
    ranked = sorted(
        surveys,
        key=lambda s: (
            results[s.survey_id].n_c7 + results[s.survey_id].n_c18,
            results[s.survey_id].noise_rate,
        ),
        reverse=True,
    )
    return ranked, results


@click.command()
@click.option("--stac-url", default=DEFAULT_STAC_URL, show_default=True)
@click.option("--collection", default=DEFAULT_COLLECTION, show_default=True)
@click.option("--since", default="2024-01-01", show_default=True)
@click.option("--until", default=None)
@click.option("--survey-id", "survey_ids", multiple=True, help="Optional specific survey ID(s).")
@click.option("--max-surveys", type=int, default=20, show_default=True)
@click.option("--patches-per-survey", type=int, default=4, show_default=True)
@click.option("--patch-size", type=float, default=100.0, show_default=True, help="Core patch size (m).")
@click.option("--buffer", type=float, default=20.0, show_default=True, help="Edge buffer (m).")
@click.option(
    "--prioritize-noise/--no-prioritize-noise",
    default=True,
    show_default=True,
    help="Coarse-probe COPC octrees to rank surveys by noise and center patches on noise hotspots.",
)
@click.option(
    "--probe-resolution",
    type=float,
    default=50.0,
    show_default=True,
    help="COPC coarse octree spacing (m) used when probing surveys for noise.",
)
@click.option(
    "--noise-patch-frac",
    type=float,
    default=0.75,
    show_default=True,
    help="Fraction of patches per survey centered near detected noise hotspots (rest are random clean background).",
)
@click.option("--include-withheld", is_flag=True, help="Count LAS Withheld points during noise probing.")
@click.option(
    "--clean-keep-frac",
    type=float,
    default=0.2,
    show_default=True,
    help="Fraction of easy clean points to retain (noise & hard negatives are always kept 100%).",
)
@click.option("--cluster-tolerance", type=float, default=2.0, show_default=True)
@click.option("--local-glob", default=None, help="Instead of STAC, extract features from local LAZ/LAS glob.")
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("data/patches"), show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def main(
    stac_url: str,
    collection: str,
    since: str,
    until: str | None,
    survey_ids: tuple[str, ...],
    max_surveys: int,
    patches_per_survey: int,
    patch_size: float,
    buffer: float,
    prioritize_noise: bool,
    probe_resolution: float,
    noise_patch_frac: float,
    include_withheld: bool,
    clean_keep_frac: float,
    cluster_tolerance: float,
    local_glob: str | None,
    out_dir: Path,
    seed: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    if local_glob:
        paths = sorted(Path(p) for p in glob.glob(local_glob))
        console.print(f"Extracting features from {len(paths)} local files...")
        for i, path in enumerate(track(paths, description="Local LAZ")):
            out_pq = out_dir / f"{path.stem}.parquet"
            rec = extract_local_file_to_parquet(
                las_path=path,
                out_path=out_pq,
                clean_keep_frac=clean_keep_frac,
                cluster_tolerance=cluster_tolerance,
                seed=seed + i,
            )
            records.append(rec)
    else:
        surveys = list_copc_surveys(
            stac_url=stac_url,
            collection=collection,
            since=since if not survey_ids else None,
            until=until if not survey_ids else None,
            survey_ids=list(survey_ids) or None,
        )

        probe_results: dict[str, NoiseProbeResult] = {}
        if prioritize_noise and surveys:
            ranked, probe_results = _probe_and_rank_surveys(
                surveys=surveys,
                cache_dir=out_dir,
                probe_resolution=probe_resolution,
                include_withheld=include_withheld,
                seed=seed,
            )
            if not survey_ids and max_surveys and len(ranked) > max_surveys:
                surveys = ranked[:max_surveys]
            else:
                surveys = ranked

            ptable = Table(title=f"Selected Surveys Ranked by Coarse Noise (top {len(surveys)})")
            for col in ("Survey ID", "Coarse Pts", "Coarse C7", "Coarse C18", "Noise %"):
                ptable.add_column(col, justify="right" if col != "Survey ID" else "left")
            for s in surveys[:25]:
                pr = probe_results[s.survey_id]
                ptable.add_row(
                    s.survey_id,
                    f"{pr.n_coarse:,}",
                    f"{pr.n_c7:,}",
                    f"{pr.n_c18:,}",
                    f"{100.0 * pr.noise_rate:.3f}%",
                )
            console.print(ptable)
        elif not survey_ids and max_surveys and len(surveys) > max_surveys:
            idx = [round(i * (len(surveys) - 1) / (max_surveys - 1)) for i in range(max_surveys)]
            surveys = [surveys[i] for i in idx]

        console.print(
            f"Sampling {patches_per_survey} patches/survey from {len(surveys)} COPC surveys..."
        )
        work = []
        for s_idx, survey in enumerate(surveys):
            pr = probe_results.get(survey.survey_id)
            if prioritize_noise and pr is not None and len(pr.noise_xy) > 0:
                patches = sample_noise_targeted_patches(
                    survey=survey,
                    noise_xy=pr.noise_xy,
                    n_patches=patches_per_survey,
                    noise_patch_frac=noise_patch_frac,
                    patch_size=patch_size,
                    buffer=buffer,
                    seed=seed + s_idx * 97,
                )
            else:
                patches = sample_interior_patches(
                    survey=survey,
                    n_patches=patches_per_survey,
                    patch_size=patch_size,
                    buffer=buffer,
                    seed=seed + s_idx * 97,
                )
            for p in patches:
                work.append((survey, p))

        for i, (survey, patch) in enumerate(track(work, description="Streaming COPC patches")):
            out_pq = out_dir / f"{patch.patch_id}.parquet"
            if out_pq.exists():
                console.print(f"[dim]Skipping existing {out_pq.name}[/dim]")
                continue
            try:
                rec = extract_patch_to_parquet(
                    source=survey.href,
                    patch=patch,
                    out_path=out_pq,
                    clean_keep_frac=clean_keep_frac,
                    cluster_tolerance=cluster_tolerance,
                    seed=seed + i,
                )
                rec["targeted"] = patch.targeted
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]Failed {patch.patch_id}: {exc}[/red]")
                rec = {
                    "patch_id": patch.patch_id,
                    "survey_id": survey.survey_id,
                    "status": f"error: {exc}",
                }
            records.append(rec)

        if records:
            manifest = pd.DataFrame(records)
            manifest.to_parquet(out_dir / "manifest.parquet", index=False)
            manifest.to_csv(out_dir / "manifest.csv", index=False)
            ok = manifest[manifest["status"] == "ok"]
            if not ok.empty:
                summary = summarize_survey_labels(surveys, ok)
                console.print("\n[bold]Per-survey sampled label counts:[/bold]")
                console.print(summary.to_string(index=False))
            return

    if records:
        manifest = pd.DataFrame(records)
        manifest.to_parquet(out_dir / "manifest.parquet", index=False)
        manifest.to_csv(out_dir / "manifest.csv", index=False)
        console.print(f"Wrote manifest to [green]{out_dir / 'manifest.csv'}[/green]")


if __name__ == "__main__":
    main()
