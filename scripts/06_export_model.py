#!/usr/bin/env python3
"""Export a trained NoiseModelBundle (.joblib) to portable LightGBM JSON for the Rust CLI."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import click
import numpy as np
from rich.console import Console

from lidar_noise.model import NoiseModelBundle

console = Console()


def export_bundle_to_json(bundle: NoiseModelBundle, out_path: Path) -> dict:
    """Serialize LightGBM fold boosters + feature schema to a self-contained JSON file."""
    trees_per_fold = []
    for model in bundle.models:
        dump = model.booster_.dump_model()
        trees_per_fold.append(
            {
                "num_features": int(dump["max_feature_idx"]) + 1,
                "tree_info": dump["tree_info"],
            }
        )

    payload = {
        "format_version": 1,
        "feature_columns": list(bundle.feature_columns),
        "recommended_threshold": float(bundle.recommended_threshold),
        "config": asdict(bundle.config),
        "metrics": {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in bundle.metrics.items()},
        "models": trees_per_fold,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f)
    return payload


@click.command()
@click.option("--model", "model_path", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--output", "out_path", type=click.Path(path_type=Path), required=True)
def main(model_path: Path, out_path: Path) -> None:
    bundle = NoiseModelBundle.load(model_path)
    payload = export_bundle_to_json(bundle, out_path)
    size_kb = out_path.stat().st_size / 1024.0
    n_trees = sum(len(m["tree_info"]) for m in payload["models"])
    console.print(
        f"Exported [bold]{len(payload['models'])}[/bold] fold models "
        f"([bold]{n_trees}[/bold] total trees, {size_kb:.1f} KiB) -> [green]{out_path}[/green]"
    )


if __name__ == "__main__":
    main()
