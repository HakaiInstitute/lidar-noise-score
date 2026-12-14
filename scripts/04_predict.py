#!/usr/bin/env python3
"""Score a local LAZ/COPC file or a remote STAC COPC bounding box with NoiseProb."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from lidar_noise.inference import score_source
from lidar_noise.model import NoiseModelBundle
from lidar_noise.stac import DEFAULT_COLLECTION, DEFAULT_STAC_URL, list_copc_surveys

console = Console()


@click.command()
@click.option("--model", "model_path", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--input", "input_path", default=None, help="Local LAS/LAZ/COPC path or HTTP COPC URL.")
@click.option("--survey-id", default=None, help="Alternative to --input: resolve COPC href from STAC.")
@click.option("--stac-url", default=DEFAULT_STAC_URL, show_default=True)
@click.option("--collection", default=DEFAULT_COLLECTION, show_default=True)
@click.option(
    "--bounds",
    nargs=4,
    type=float,
    default=None,
    help="Optional core XY bounds in projected meters: XMIN YMIN XMAX YMAX.",
)
@click.option("--buffer", type=float, default=20.0, show_default=True)
@click.option(
    "--threshold",
    type=float,
    default=None,
    help="If set, overwrite Classification with 7 (low) / 18 (high) for NoiseProb >= threshold.",
)
@click.option("--output", "out_path", type=click.Path(path_type=Path), required=True)
def main(
    model_path: Path,
    input_path: str | None,
    survey_id: str | None,
    stac_url: str,
    collection: str,
    bounds: tuple[float, float, float, float] | None,
    buffer: float,
    threshold: float | None,
    out_path: Path,
) -> None:
    if not input_path and not survey_id:
        raise click.UsageError("Provide either --input or --survey-id.")

    source = input_path
    if survey_id:
        surveys = list_copc_surveys(
            stac_url=stac_url, collection=collection, since=None, survey_ids=[survey_id]
        )
        if not surveys:
            raise click.ClickException(f"Survey {survey_id!r} not found in {collection}")
        source = surveys[0].href
        if bounds is None:
            raise click.UsageError(
                "When using --survey-id on a multi-GB COPC, pass --bounds XMIN YMIN XMAX YMAX."
            )

    assert source is not None
    bundle = NoiseModelBundle.load(model_path)
    console.print(f"Scoring [bold]{source}[/bold] -> {out_path}")
    summary = score_source(
        model=bundle,
        source=source,
        out_path=out_path,
        core_bounds=bounds,
        buffer=buffer,
        apply_class_threshold=threshold,
    )
    console.print(summary)


if __name__ == "__main__":
    main()
