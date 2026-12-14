#!/usr/bin/env python3
"""List 2024+ COPC point clouds in the Hakai STAC catalog and optionally export metadata."""

from __future__ import annotations

from pathlib import Path

import click
import pandas as pd
from rich.console import Console
from rich.table import Table

from lidar_noise.stac import DEFAULT_COLLECTION, DEFAULT_STAC_URL, list_copc_surveys

console = Console()


@click.command()
@click.option("--stac-url", default=DEFAULT_STAC_URL, show_default=True)
@click.option("--collection", default=DEFAULT_COLLECTION, show_default=True)
@click.option("--since", default="2024-01-01", show_default=True, help="Start date (ISO-8601).")
@click.option("--until", default=None, help="Optional end date (ISO-8601).")
@click.option("--limit", type=int, default=None, help="Max STAC items to inspect.")
@click.option("--out", type=click.Path(path_type=Path), default=None, help="Save table (.parquet or .csv).")
def main(
    stac_url: str,
    collection: str,
    since: str,
    until: str | None,
    limit: int | None,
    out: Path | None,
) -> None:
    surveys = list_copc_surveys(
        stac_url=stac_url,
        collection=collection,
        since=since,
        until=until,
        max_items=limit,
    )
    console.print(f"[bold]Found {len(surveys)} COPC surveys[/bold] in {collection} since {since}")

    if not surveys:
        return

    df = pd.DataFrame([s.to_record() for s in surveys])
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".csv":
            df.to_csv(out, index=False)
        else:
            df.to_parquet(out, index=False)
        console.print(f"Saved catalog table to [green]{out}[/green]")

    table = Table(title=f"COPC Surveys ({collection}, showing up to 25 newest)")
    for col in ("Survey ID", "Date", "CRS", "Size (GB)", "Points (M)", "Riegl Extra Dims"):
        table.add_column(col)

    for s in surveys[:25]:
        size_gb = f"{s.file_size_bytes / 1e9:.2f}" if s.file_size_bytes else "-"
        pts_m = f"{s.point_count / 1e6:.1f}" if s.point_count else "-"
        extra = [d for d in ("Reflectance", "Amplitude", "Deviation", "Pulse width") if d in s.dimensions]
        table.add_row(
            s.survey_id,
            (s.datetime or "")[:10],
            s.crs or "-",
            size_gb,
            pts_m,
            ", ".join(extra) or "-",
        )
    console.print(table)


if __name__ == "__main__":
    main()
