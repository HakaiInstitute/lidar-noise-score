"""LightGBM training, survey-grouped cross-validation, and threshold calibration."""

from __future__ import annotations

import inspect
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from lidar_noise.features import FEATURE_COLUMNS

TrainMode = Literal["ground-band", "full"]


@dataclass
class TrainConfig:
    mode: TrainMode = "ground-band"
    hag_max: float = 1.5
    include_withheld_as_noise: bool = False
    n_splits: int = 5
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 100
    n_estimators: int = 1500
    early_stopping_rounds: int = 50
    scale_pos_weight: float = 1.0
    balance_surveys: bool = True
    max_pos_per_survey: int | None = 10_000
    colsample_bytree: float = 0.6
    max_delta_step: float = 1.0
    reg_lambda: float = 5.0
    refit_full: bool = True
    n_jobs: int | None = None
    seed: int = 42


@dataclass
class NoiseModelBundle:
    models: list[lgb.LGBMClassifier]
    feature_columns: list[str]
    config: TrainConfig
    recommended_threshold: float
    metrics: dict[str, float]
    refit_model: lgb.LGBMClassifier | None = None

    def predict_proba(self, X: pd.DataFrame, use_refit: bool = False) -> np.ndarray:
        X_aligned = X.reindex(columns=self.feature_columns)
        if use_refit and self.refit_model is not None:
            return self.refit_model.predict_proba(X_aligned)[:, 1].astype(np.float32)
        preds = np.mean([m.predict_proba(X_aligned)[:, 1] for m in self.models], axis=0)
        return preds.astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> NoiseModelBundle:
        bundle = joblib.load(path)
        if not isinstance(bundle, cls):
            raise TypeError(f"Expected NoiseModelBundle in {path}, got {type(bundle)}")
        return bundle


def load_patches_dataframe(patches_dir: Path, show_progress: bool = False) -> pd.DataFrame:
    files = sorted(patches_dir.glob("*.parquet"))
    files = [f for f in files if f.name != "manifest.parquet"]
    if not files:
        raise FileNotFoundError(f"No feature Parquet shards found in {patches_dir}")
    if not show_progress:
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    dfs = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    ) as progress:
        task = progress.add_task("Loading Parquet shards", total=len(files))
        for f in files:
            dfs.append(pd.read_parquet(f))
            progress.advance(task)
    return pd.concat(dfs, ignore_index=True)


def prepare_labels_and_mask(
    df: pd.DataFrame, config: TrainConfig
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Select training rows and binary noise targets according to Stage 1 / Stage 2 mode."""
    orig_class = df["orig_class"].to_numpy()
    withheld = df["withheld"].to_numpy() if "withheld" in df.columns else np.zeros(len(df), dtype=int)

    if config.mode == "ground-band":
        # Stage 1: only train in the ground/below-ground zone where archive QA was reliable
        is_noise = orig_class == 7
        if config.include_withheld_as_noise:
            is_noise = is_noise | ((withheld > 0) & (df["rough_hag"].to_numpy() <= config.hag_max))
        keep = (df["rough_hag"].to_numpy() <= config.hag_max) | is_noise
    elif config.mode == "full":
        # Stage 2: train across the full vertical column on completely cleaned tiles
        is_noise = np.isin(orig_class, (7, 18))
        if config.include_withheld_as_noise:
            is_noise = is_noise | (withheld > 0)
        keep = np.ones(len(df), dtype=bool)
    else:
        raise ValueError(f"Unsupported mode: {config.mode}")

    sub = df.loc[keep].reset_index(drop=True)
    y = is_noise[keep].astype(np.int32)
    groups = sub["survey_id"].astype(str).to_numpy()

    # Cap extreme positive counts from a single survey (e.g. a 27%-noise fog/water flight)
    # so fold base rates stay calibrated and no single flight dominates OOF metrics.
    if config.max_pos_per_survey and config.max_pos_per_survey > 0:
        rng = np.random.default_rng(config.seed)
        retain = np.ones(len(sub), dtype=bool)
        for sid in np.unique(groups):
            pos_idx = np.flatnonzero((groups == sid) & (y == 1))
            if len(pos_idx) > config.max_pos_per_survey:
                drop_idx = rng.choice(
                    pos_idx, size=len(pos_idx) - config.max_pos_per_survey, replace=False
                )
                retain[drop_idx] = False
        if not np.all(retain):
            sub = sub.loc[retain].reset_index(drop=True)
            y = y[retain]
            groups = groups[retain]

    X = sub.reindex(columns=list(FEATURE_COLUMNS))
    return X, y, groups


def _best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float, float, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    if len(thresholds) == 0:
        return 0.5, 0.0, 0.0, 0.0
    f1s = 2.0 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return (
        float(thresholds[best_idx]),
        float(f1s[best_idx]),
        float(precisions[best_idx]),
        float(recalls[best_idx]),
    )


def _survey_balanced_weights(
    y_tr: np.ndarray, groups_tr: np.ndarray, clip_min: float = 0.05, clip_max: float = 5.0
) -> np.ndarray:
    """Inverse-survey-frequency weights for positive points so one noisy flight can't dominate."""
    w = np.ones(len(y_tr), dtype=np.float32)
    pos_mask = y_tr == 1
    if not np.any(pos_mask):
        return w

    pos_groups = groups_tr[pos_mask]
    uniq, counts = np.unique(pos_groups, return_counts=True)
    if len(uniq) <= 1:
        return w

    med = float(np.median(counts))
    raw_scale = {g: float(np.clip(med / c, clip_min, clip_max)) for g, c in zip(uniq, counts)}
    pos_w = np.array([raw_scale[g] for g in pos_groups], dtype=np.float64)
    # Normalize so total positive weight equals n_pos (keeps base rate & calibration intact)
    pos_w *= float(pos_mask.sum()) / float(pos_w.sum())
    w[pos_mask] = pos_w.astype(np.float32)
    return w


def train_noise_classifier(
    df: pd.DataFrame,
    config: TrainConfig,
    out_dir: Path | None = None,
    show_progress: bool = False,
) -> tuple[NoiseModelBundle, pd.DataFrame]:
    """Train a LightGBM ensemble with survey-grouped cross-validation."""
    X, y, groups = prepare_labels_and_mask(df, config)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Need both positive and negative samples; got pos={n_pos}, neg={n_neg}")

    n_unique_groups = len(np.unique(groups))
    n_pos_groups = len(np.unique(groups[y == 1]))
    n_splits = min(config.n_splits, n_unique_groups)
    if n_splits < 2:
        raise ValueError(
            f"Need at least 2 distinct surveys/tiles for GroupKFold; found {n_unique_groups}."
        )

    sgkf = StratifiedGroupKFold(n_splits=n_splits)

    oof = np.zeros(len(y), dtype=np.float32)
    oof_covered = np.zeros(len(y), dtype=bool)
    models: list[lgb.LGBMClassifier] = []
    fold_reports: list[dict[str, float]] = []
    importances = np.zeros(len(FEATURE_COLUMNS), dtype=np.float64)

    # Cap default threads at 16: with 49 features, LightGBM's n_jobs=-1 ignores
    # OMP_NUM_THREADS and spawns threads for all logical CPUs, causing severe
    # OpenMP/NUMA thrashing on large multi-socket Linux servers.
    effective_n_jobs = config.n_jobs if config.n_jobs is not None else min(os.cpu_count() or 8, 16)

    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "min_child_samples": config.min_child_samples,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": config.colsample_bytree,
        "scale_pos_weight": config.scale_pos_weight,
        "max_delta_step": config.max_delta_step,
        "reg_lambda": config.reg_lambda,
        "force_col_wise": True,
        "n_estimators": config.n_estimators,
        "random_state": config.seed,
        "n_jobs": effective_n_jobs,
        "verbose": -1,
    }

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("{task.fields[status]}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        disable=not show_progress,
    )

    with progress:
        for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups=groups)):
            y_tr, y_va = y[tr_idx], y[va_idx]
            if y_tr.sum() == 0:
                continue

            fold_params = dict(params)
            callbacks: list = []
            fit_kwargs: dict = {}
            if y_va.sum() > 0:
                if "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters:
                    fit_kwargs["eval_X"] = X.iloc[va_idx]
                    fit_kwargs["eval_y"] = y_va
                else:
                    fit_kwargs["eval_set"] = [(X.iloc[va_idx], y_va)]
                callbacks.append(
                    lgb.early_stopping(config.early_stopping_rounds, verbose=False)
                )
            else:
                # Cap trees if a validation fold has zero positives so it cannot overfit unstopped
                fold_params["n_estimators"] = min(config.n_estimators, 300)

            max_trees = int(fold_params["n_estimators"])
            fold_task = progress.add_task(
                f"Fold {fold + 1}/{n_splits} (val_pos={int(y_va.sum()):,})",
                total=max_trees,
                status="",
            )

            def _progress_cb(
                env: lgb.callback.CallbackEnv,
                _task_id=fold_task,
            ) -> None:
                status = ""
                if env.evaluation_result_list:
                    _, metric_name, val, _ = env.evaluation_result_list[0]
                    status = f"[cyan]{metric_name}={val:.4f}[/cyan]"
                progress.update(_task_id, completed=env.iteration + 1, status=status)

            if show_progress:
                callbacks.append(_progress_cb)
            if callbacks:
                fit_kwargs["callbacks"] = callbacks
            if config.balance_surveys:
                fit_kwargs["sample_weight"] = _survey_balanced_weights(y_tr, groups[tr_idx])

            model = lgb.LGBMClassifier(**fold_params)
            model.fit(X.iloc[tr_idx], y_tr, **fit_kwargs)
            va_probs = model.predict_proba(X.iloc[va_idx])[:, 1]
            oof[va_idx] = va_probs
            oof_covered[va_idx] = True
            importances += model.booster_.feature_importance(importance_type="gain")
            models.append(model)

            fold_pr = (
                float(average_precision_score(y_va, va_probs)) if y_va.sum() > 0 else float("nan")
            )
            fold_roc = (
                float(roc_auc_score(y_va, va_probs))
                if (y_va.sum() > 0 and y_va.sum() < len(y_va))
                else float("nan")
            )
            best_iter = int(model.best_iteration_ or max_trees)
            done_status = (
                f"[green]done[/green] best={best_iter} PR={fold_pr:.4f} ROC={fold_roc:.4f}"
                if np.isfinite(fold_pr)
                else f"[green]done[/green] iter={best_iter} (no val pos)"
            )
            progress.update(fold_task, total=best_iter, completed=best_iter, status=done_status)
            fold_reports.append(
                {
                    "fold": float(fold),
                    "n_val": float(len(y_va)),
                    "n_val_pos": float(y_va.sum()),
                    "best_iter": float(best_iter),
                    "pr_auc": fold_pr,
                    "roc_auc": fold_roc,
                }
            )

    if not models:
        raise RuntimeError("No folds were trained—check label distribution across surveys.")

    refit_model: lgb.LGBMClassifier | None = None
    refit_n_estimators: int | None = None
    if config.refit_full:
        best_iters = [int(r["best_iter"]) for r in fold_reports if r.get("best_iter", 0) > 0]
        refit_n_estimators = (
            max(1, round(float(np.median(best_iters))))
            if best_iters
            else min(config.n_estimators, 300)
        )
        refit_params = dict(params)
        refit_params["n_estimators"] = refit_n_estimators
        refit_fit_kwargs: dict = {}
        if config.balance_surveys:
            refit_fit_kwargs["sample_weight"] = _survey_balanced_weights(y, groups)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            disable=not show_progress,
        ) as refit_prog:
            refit_task = refit_prog.add_task(
                f"Refit full ({refit_n_estimators} trees on {len(y):,} pts)",
                total=refit_n_estimators,
            )

            def _refit_cb(env: lgb.callback.CallbackEnv, _tid=refit_task) -> None:
                refit_prog.update(_tid, completed=env.iteration + 1)

            if show_progress:
                refit_fit_kwargs["callbacks"] = [_refit_cb]
            refit_model = lgb.LGBMClassifier(**refit_params)
            refit_model.fit(X, y, **refit_fit_kwargs)

    y_eval = y[oof_covered]
    oof_eval = oof[oof_covered]
    pr_auc = float(average_precision_score(y_eval, oof_eval))
    roc_auc = float(roc_auc_score(y_eval, oof_eval))
    best_thr, best_f1, best_prec, best_rec = _best_f1_threshold(y_eval, oof_eval)

    valid_pr = [r["pr_auc"] for r in fold_reports if np.isfinite(r["pr_auc"])]
    valid_roc = [r["roc_auc"] for r in fold_reports if np.isfinite(r["roc_auc"])]

    metrics = {
        "n_samples": float(len(y)),
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "n_surveys": float(n_unique_groups),
        "n_surveys_with_pos": float(n_pos_groups),
        "n_folds": float(len(models)),
        "mean_fold_pr_auc": float(np.mean(valid_pr)) if valid_pr else float("nan"),
        "mean_fold_roc_auc": float(np.mean(valid_roc)) if valid_roc else float("nan"),
        "oof_pr_auc": pr_auc,
        "oof_roc_auc": roc_auc,
        "best_f1_threshold": best_thr,
        "best_f1": best_f1,
        "best_precision": best_prec,
        "best_recall": best_rec,
        "f1_at_0.5": float(f1_score(y_eval, (oof_eval >= 0.5).astype(int), zero_division=0)),
    }
    if refit_n_estimators is not None:
        metrics["refit_n_estimators"] = float(refit_n_estimators)

    imp_df = (
        pd.DataFrame({"feature": list(FEATURE_COLUMNS), "gain": importances / len(models)})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )

    bundle = NoiseModelBundle(
        models=models,
        feature_columns=list(FEATURE_COLUMNS),
        config=config,
        recommended_threshold=best_thr,
        metrics=metrics,
        refit_model=refit_model,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle.save(out_dir / "model.joblib")
        imp_df.to_csv(out_dir / "feature_importances.csv", index=False)
        pd.DataFrame(fold_reports).to_csv(out_dir / "fold_metrics.csv", index=False)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(
                {"config": asdict(config), "metrics": metrics, "folds": fold_reports}, f, indent=2
            )

    return bundle, imp_df
