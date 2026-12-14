"""LightGBM training, survey-grouped cross-validation, and threshold calibration."""

from __future__ import annotations

import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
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
    max_delta_step: float = 1.0
    reg_lambda: float = 5.0
    seed: int = 42


@dataclass
class NoiseModelBundle:
    models: list[lgb.LGBMClassifier]
    feature_columns: list[str]
    config: TrainConfig
    recommended_threshold: float
    metrics: dict[str, float]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_aligned = X.reindex(columns=self.feature_columns)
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


def load_patches_dataframe(patches_dir: Path) -> pd.DataFrame:
    files = sorted(patches_dir.glob("*.parquet"))
    files = [f for f in files if f.name != "manifest.parquet"]
    if not files:
        raise FileNotFoundError(f"No feature Parquet shards found in {patches_dir}")
    dfs = [pd.read_parquet(f) for f in files]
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


def train_noise_classifier(
    df: pd.DataFrame,
    config: TrainConfig,
    out_dir: Path | None = None,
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

    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "min_child_samples": config.min_child_samples,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "scale_pos_weight": config.scale_pos_weight,
        "max_delta_step": config.max_delta_step,
        "reg_lambda": config.reg_lambda,
        "n_estimators": config.n_estimators,
        "random_state": config.seed,
        "n_jobs": -1,
        "verbose": -1,
    }

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups=groups)):
        y_tr, y_va = y[tr_idx], y[va_idx]
        if y_tr.sum() == 0:
            continue

        fold_params = dict(params)
        fit_kwargs: dict = {}
        if y_va.sum() > 0:
            if "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters:
                fit_kwargs["eval_X"] = X.iloc[va_idx]
                fit_kwargs["eval_y"] = y_va
            else:
                fit_kwargs["eval_set"] = [(X.iloc[va_idx], y_va)]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(config.early_stopping_rounds, verbose=False)
            ]
        else:
            # Cap trees if a validation fold has zero positives so it cannot overfit unstopped
            fold_params["n_estimators"] = min(config.n_estimators, 300)

        model = lgb.LGBMClassifier(**fold_params)
        model.fit(X.iloc[tr_idx], y_tr, **fit_kwargs)
        va_probs = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = va_probs
        oof_covered[va_idx] = True
        importances += model.booster_.feature_importance(importance_type="gain")
        models.append(model)

        fold_pr = float(average_precision_score(y_va, va_probs)) if y_va.sum() > 0 else float("nan")
        fold_roc = (
            float(roc_auc_score(y_va, va_probs))
            if (y_va.sum() > 0 and y_va.sum() < len(y_va))
            else float("nan")
        )
        fold_reports.append(
            {
                "fold": float(fold),
                "n_val": float(len(y_va)),
                "n_val_pos": float(y_va.sum()),
                "best_iter": float(model.best_iteration_ or fold_params["n_estimators"]),
                "pr_auc": fold_pr,
                "roc_auc": fold_roc,
            }
        )

    if not models:
        raise RuntimeError("No folds were trained—check label distribution across surveys.")

    y_eval = y[oof_covered]
    oof_eval = oof[oof_covered]
    pr_auc = float(average_precision_score(y_eval, oof_eval))
    roc_auc = float(roc_auc_score(y_eval, oof_eval))
    best_thr, best_f1, best_prec, best_rec = _best_f1_threshold(y_eval, oof_eval)

    metrics = {
        "n_samples": float(len(y)),
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "n_surveys": float(n_unique_groups),
        "n_surveys_with_pos": float(n_pos_groups),
        "n_folds": float(len(models)),
        "oof_pr_auc": pr_auc,
        "oof_roc_auc": roc_auc,
        "best_f1_threshold": best_thr,
        "best_f1": best_f1,
        "best_precision": best_prec,
        "best_recall": best_rec,
        "f1_at_0.5": float(f1_score(y_eval, (oof_eval >= 0.5).astype(int), zero_division=0)),
    }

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
