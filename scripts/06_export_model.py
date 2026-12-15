#!/usr/bin/env python3
"""Export a trained NoiseModelBundle (.joblib) to compact LightGBM JSON (.json or .json.gz) for `lns`."""

from __future__ import annotations

import gzip
import json
from dataclasses import asdict
from pathlib import Path

import click
import numpy as np
from rich.console import Console

from lidar_noise.model import NoiseModelBundle

console = Console()


def _flatten_tree(root: dict) -> list[list]:
    """Flatten a LightGBM tree dict into compact inference-only node tuples.

    - Leaf:  [leaf_value]
    - Split: [split_feature, threshold, flags, left_idx, right_idx]
      where flags bit 0 = default_left, bit 1 = missing_type == "Zero".
    """
    nodes: list[list] = []

    def _visit(node: dict) -> int:
        idx = len(nodes)
        if "leaf_value" in node:
            nodes.append([float(node["leaf_value"])])
            return idx

        nodes.append([])  # placeholder
        left = _visit(node["left_child"])
        right = _visit(node["right_child"])
        flags = (1 if node.get("default_left", True) else 0) | (
            2 if node.get("missing_type") == "Zero" else 0
        )
        nodes[idx] = [
            int(node["split_feature"]),
            float(node["threshold"]),
            flags,
            left,
            right,
        ]
        return idx

    _visit(root)
    return nodes


def export_bundle_to_json(
    bundle: NoiseModelBundle,
    out_path: Path,
    export_mode: str = "auto",
    max_folds: int | None = None,
) -> dict:
    """Serialize LightGBM booster(s) + feature schema to compact format v2 JSON (gzip if .gz)."""
    refit = getattr(bundle, "refit_model", None)
    if export_mode == "refit":
        if refit is None:
            raise ValueError(
                "Model bundle has no refit_model; retrain with --refit or use --export-mode ensemble."
            )
        selected = [refit]
    elif export_mode == "auto" and refit is not None:
        selected = [refit]
    else:
        selected = list(bundle.models)
        if max_folds is not None and max_folds > 0:
            selected = selected[:max_folds]

    folds_compact = []
    for model in selected:
        best_iter = getattr(model, "best_iteration_", None)
        num_iter = int(best_iter) if (best_iter is not None and int(best_iter) > 0) else None
        dump = model.booster_.dump_model(num_iteration=num_iter)
        trees = [_flatten_tree(ti["tree_structure"]) for ti in dump["tree_info"]]
        folds_compact.append(trees)

    payload = {
        "format_version": 2,
        "feature_columns": list(bundle.feature_columns),
        "recommended_threshold": float(bundle.recommended_threshold),
        "config": asdict(bundle.config),
        "metrics": {
            k: (None if (isinstance(v, float) and np.isnan(v)) else v)
            for k, v in bundle.metrics.items()
        },
        "folds": folds_compact,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if out_path.suffix.lower() == ".gz":
        with gzip.open(out_path, "wb", compresslevel=9) as f:
            f.write(raw_bytes)
    else:
        out_path.write_bytes(raw_bytes)
    return payload


@click.command()
@click.option("--model", "model_path", type=click.Path(path_type=Path, exists=True), required=True)
@click.option(
    "--output",
    "out_path",
    type=click.Path(path_type=Path),
    required=True,
    help="Output path (.json.gz recommended for smallest size, or plain .json).",
)
@click.option(
    "--export-mode",
    type=click.Choice(["auto", "refit", "ensemble"]),
    default="auto",
    show_default=True,
    help="'auto' exports the single full-data refit model if present (4-5x faster inference), else all CV folds.",
)
@click.option(
    "--max-folds",
    type=int,
    default=None,
    help="Optional cap on number of CV folds exported when using ensemble mode.",
)
def main(model_path: Path, out_path: Path, export_mode: str, max_folds: int | None) -> None:
    bundle = NoiseModelBundle.load(model_path)
    payload = export_bundle_to_json(
        bundle, out_path, export_mode=export_mode, max_folds=max_folds
    )
    size_kb = out_path.stat().st_size / 1024.0
    n_trees = sum(len(trees) for trees in payload["folds"])
    console.print(
        f"Exported [bold]{len(payload['folds'])}[/bold] booster(s) "
        f"([bold]{n_trees}[/bold] total trees, {size_kb:.1f} KiB) -> [green]{out_path}[/green]"
    )


if __name__ == "__main__":
    main()
