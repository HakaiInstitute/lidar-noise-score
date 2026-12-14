#!/usr/bin/env python3
"""Sample buffered patches from Hakai STAC COPCs (or local LAZ files) and extract features."""

from __future__ import annotations

import glob
from pathlib import Path

import click
import pandas as pd
from rich.console import Console
from rich.progress import track

from lidar_noise.dataset import (
    extract_local_file_to_parquet,
    extract_patch_to_parquet,
    summarize_survey_labels,
)
from lidar_noise.stac import (
    DEFAULT_COLLECTION,
    DEFAULT_STAC_URL,
    list_copc_surveys,
    sample_interior_patches,
)

console = Console()


@click.command()
@click.option("--stac-url", default=DEFAULT_STAC_URL, show_default=True)
@click.option("--collection", default=DEFAULT_COLLECTION, show_default=True)
@click.option("--since", default="2024-01-01", show_default=True)
@click.option("--until", default=None)
@click.option("--survey-id", "survey_ids", multiple=True, help="Optional specific survey ID(s).")
@click.option("--max-surveys", type=int, default=15, show_default=True)
@click.option("--patches-per-survey", type=int, default=4, show_default=True)
@click.option("--patch-size", type=float, default=100.0, show_default=True, help="Core patch size (m).")
@click.option("--buffer", type=float, default=20.0, show_default=True, help="Edge buffer (m).")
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
        if not survey_ids and max_surveys and len(surveys) > max_surveys:
            # Spread selection evenly across the filtered date range for temporal/site diversity
            idx = [round(i * (len(surveys) - 1) / (max_surveys - 1)) for i in range(max_surveys)]
            surveys = [surveys[i] for i in idx]

        console.print(f"Sampling {patches_per_survey} patches/survey from {len(surveys)} COPC surveys...")
        work = []
        for s_idx, survey in enumerate(surveys):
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
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]Failed {patch.patch_id}: {exc}[/red]")
                rec = {"patch_id": patch.patch_id, "survey_id": survey.survey_id, "status": f"error: {exc}"}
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
