#!/usr/bin/env python3
"""Train a LightGBM aerial LiDAR noise classifier with survey-grouped CV."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from lidar_noise.model import TrainConfig, load_patches_dataframe, train_noise_classifier

console = Console()


@click.command()
@click.option("--patches-dir", type=click.Path(path_type=Path, exists=True), required=True)
@click.option(
    "--mode",
    type=click.Choice(["ground-band", "full"]),
    default="ground-band",
    show_default=True,
    help="'ground-band' for Stage 1 ground-biased archive labels; 'full' for completely cleaned tiles.",
)
@click.option("--hag-max", type=float, default=1.5, show_default=True, help="Max rough HAG (m) in ground-band mode.")
@click.option("--include-withheld", is_flag=True, help="Treat LAS Withheld bit as noise.")
@click.option("--n-splits", type=int, default=5, show_default=True)
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("models/lgbm_noise"), show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def main(
    patches_dir: Path,
    mode: str,
    hag_max: float,
    include_withheld: bool,
    n_splits: int,
    out_dir: Path,
    seed: int,
) -> None:
    df = load_patches_dataframe(patches_dir)
    console.print(f"Loaded [bold]{len(df):,}[/bold] points from {patches_dir}")

    cfg = TrainConfig(
        mode=mode,  # type: ignore[arg-type]
        hag_max=hag_max,
        include_withheld_as_noise=include_withheld,
        n_splits=n_splits,
        seed=seed,
    )
    bundle, imp_df = train_noise_classifier(df, config=cfg, out_dir=out_dir)

    console.print(f"\n[bold green]Saved model bundle to {out_dir / 'model.joblib'}[/bold green]")
    for k, v in bundle.metrics.items():
        console.print(f"  {k}: {v:.4f}" if isinstance(v, float) and v < 100 else f"  {k}: {v:,.1f}")

    table = Table(title="Top 15 Features by Gain")
    table.add_column("Feature")
    table.add_column("Gain", justify="right")
    for _, row in imp_df.head(15).iterrows():
        table.add_row(str(row["feature"]), f"{row['gain']:.1f}")
    console.print(table)


if __name__ == "__main__":
    main()
