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
@click.option("--n-jobs", type=int, default=None, help="LightGBM thread count (defaults to min(cpus, 16)).")
@click.option("--n-estimators", type=int, default=1500, show_default=True)
@click.option("--early-stopping", type=int, default=50, show_default=True)
@click.option("--scale-pos-weight", type=float, default=1.0, show_default=True, help="Keep at 1.0 for calibrated probabilities; threshold tunes precision/recall.")
@click.option("--balance-surveys/--no-balance-surveys", default=True, show_default=True, help="Weight positive samples inversely by per-survey positive count so one noisy survey cannot dominate.")
@click.option("--max-pos-per-survey", type=int, default=10000, show_default=True, help="Cap positives per survey to keep fold base rates calibrated (0 = no cap).")
@click.option("--refit/--no-refit", default=True, show_default=True, help="Train a single full-data refit model after CV (4-5x faster inference in lns).")
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("models/lgbm_noise"), show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def main(
    patches_dir: Path,
    mode: str,
    hag_max: float,
    include_withheld: bool,
    n_splits: int,
    n_jobs: int | None,
    n_estimators: int,
    early_stopping: int,
    scale_pos_weight: float,
    balance_surveys: bool,
    max_pos_per_survey: int,
    refit: bool,
    out_dir: Path,
    seed: int,
) -> None:
    import os

    df = load_patches_dataframe(patches_dir, show_progress=True)
    eff_jobs = n_jobs if n_jobs is not None else min(os.cpu_count() or 8, 16)
    console.print(
        f"Loaded [bold]{len(df):,}[/bold] points from {patches_dir} "
        f"(training with [bold]n_jobs={eff_jobs}[/bold])"
    )

    cfg = TrainConfig(
        mode=mode,  # type: ignore[arg-type]
        hag_max=hag_max,
        include_withheld_as_noise=include_withheld,
        n_splits=n_splits,
        n_jobs=eff_jobs,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping,
        scale_pos_weight=scale_pos_weight,
        balance_surveys=balance_surveys,
        max_pos_per_survey=max_pos_per_survey or None,
        refit_full=refit,
        seed=seed,
    )
    bundle, imp_df = train_noise_classifier(df, config=cfg, out_dir=out_dir, show_progress=True)

    console.print(f"\n[bold green]Saved model bundle to {out_dir / 'model.joblib'}[/bold green]")
    for k, v in bundle.metrics.items():
        console.print(f"  {k}: {v:.4f}" if isinstance(v, float) and v < 100 else f"  {k}: {v:,.1f}")

    fold_csv = out_dir / "fold_metrics.csv"
    if fold_csv.exists():
        import pandas as pd

        fdf = pd.read_csv(fold_csv)
        ftable = Table(title="Per-Fold CV Metrics (StratifiedGroupKFold)")
        for col in ("Fold", "Val Points", "Val Pos", "Best Iter", "PR-AUC", "ROC-AUC"):
            ftable.add_column(col, justify="right")
        for _, r in fdf.iterrows():
            ftable.add_row(
                f"{int(r['fold'])}",
                f"{int(r['n_val']):,}",
                f"{int(r['n_val_pos']):,}",
                f"{int(r['best_iter'])}",
                f"{r['pr_auc']:.4f}" if pd.notna(r["pr_auc"]) else "-",
                f"{r['roc_auc']:.4f}" if pd.notna(r["roc_auc"]) else "-",
            )
        console.print(ftable)

    table = Table(title="Top 15 Features by Gain")
    table.add_column("Feature")
    table.add_column("Gain", justify="right")
    for _, row in imp_df.head(15).iterrows():
        table.add_row(str(row["feature"]), f"{row['gain']:.1f}")
    console.print(table)


if __name__ == "__main__":
    main()
