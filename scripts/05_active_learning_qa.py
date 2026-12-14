#!/usr/bin/env python3
"""Active-learning QA helper: export scored review patches ranked by unflagged noise candidates."""

from __future__ import annotations

from pathlib import Path

import click
import pandas as pd
from rich.console import Console

from lidar_noise.inference import score_source
from lidar_noise.model import NoiseModelBundle
from lidar_noise.stac import (
    DEFAULT_COLLECTION,
    DEFAULT_STAC_URL,
    list_copc_surveys,
    sample_interior_patches,
)

console = Console()


@click.command()
@click.option("--model", "model_path", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--survey-id", required=True, help="STAC survey ID to sample QA patches from.")
@click.option("--stac-url", default=DEFAULT_STAC_URL, show_default=True)
@click.option("--collection", default=DEFAULT_COLLECTION, show_default=True)
@click.option("--patches", "n_patches", type=int, default=6, show_default=True)
@click.option("--patch-size", type=float, default=150.0, show_default=True)
@click.option("--buffer", type=float, default=20.0, show_default=True)
@click.option("--min-prob", type=float, default=0.4, show_default=True)
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("outputs/qa_review"), show_default=True)
@click.option("--seed", type=int, default=123, show_default=True)
def main(
    model_path: Path,
    survey_id: str,
    stac_url: str,
    collection: str,
    n_patches: int,
    patch_size: float,
    buffer: float,
    min_prob: float,
    out_dir: Path,
    seed: int,
) -> None:
    surveys = list_copc_surveys(
        stac_url=stac_url, collection=collection, since=None, survey_ids=[survey_id]
    )
    if not surveys:
        raise click.ClickException(f"Survey {survey_id!r} not found in {collection}")
    survey = surveys[0]

    bundle = NoiseModelBundle.load(model_path)
    patches = sample_interior_patches(
        survey=survey, n_patches=n_patches, patch_size=patch_size, buffer=buffer, seed=seed
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for patch in patches:
        out_laz = out_dir / f"{patch.patch_id}_qa.laz"
        res = score_source(
            model=bundle,
            source=survey.href,
            out_path=out_laz,
            core_bounds=patch.core,
            buffer=buffer,
            apply_class_threshold=None,  # Keep original classes intact; review via NoiseProb in CloudCompare/QGIS
        )
        res["patch_id"] = patch.patch_id
        rows.append(res)
        console.print(
            f"{patch.patch_id}: n={res.get('n_points', 0):,}, "
            f"unflagged_candidates={res.get('n_unflagged_candidates', 0):,}, "
            f"max_prob={res.get('max_prob', 0.0):.3f}"
        )

    summary = pd.DataFrame(rows).sort_values("n_unflagged_candidates", ascending=False)
    summary.to_csv(out_dir / f"{survey_id}_qa_summary.csv", index=False)
    console.print(
        f"\nOpen the top LAZ files in CloudCompare/QGIS and filter [bold]NoiseProb >= {min_prob}[/bold] "
        f"(with [bold]OrigClass != 7[/bold]) to confirm missed noise before Stage 2 retraining."
    )


if __name__ == "__main__":
    main()
