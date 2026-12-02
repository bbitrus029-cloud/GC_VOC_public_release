"""Check MiniRocket's eight primary point estimates from the locked public test predictions."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT
from src.evaluation.metrics import (
    compute_count_metrics,
    compute_threshold_dependent_metrics,
    compute_threshold_free_metrics,
)

INDEX = "data/processed/sample_index.csv"
SPLIT = "data/processed/splits/train_test_split.npz"
PREDICTIONS = "outputs/predictions/binary_minirocket_ridge_test_predictions.csv"
THRESHOLD = "outputs/analysis/binary_minirocket_ridge_threshold_mapping.json"
METRICS = "outputs/metrics/binary_minirocket_ridge_test_metrics.csv"


class PrimaryMetricError(ValueError):
    """Aggregate diagnostic suitable for the public command."""


def verify() -> dict:
    manifest = json.loads((PROJECT_ROOT / "RELEASE_MANIFEST.json").read_bytes())
    hashes = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    for name in (INDEX, SPLIT, PREDICTIONS, THRESHOLD, METRICS):
        with (PROJECT_ROOT / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[name]:
                raise PrimaryMetricError("Frozen input authentication failed")

    index = pd.read_csv(PROJECT_ROOT / INDEX, usecols=["sample_id", "label"], dtype={"sample_id": "string"})
    with np.load(PROJECT_ROOT / SPLIT, allow_pickle=False) as archive:
        train, test = archive["train_idx"], archive["test_idx"]
    if (len(index) != 972 or index.isna().any().any() or not index["sample_id"].is_unique
            or train.shape != (777,) or test.shape != (195,) or train.dtype != np.int64 or test.dtype != np.int64
            or not np.array_equal(np.sort(np.concatenate((train, test))), np.arange(len(index)))):
        raise PrimaryMetricError("Invalid locked partition or positional base")
    locked = index.iloc[test].set_index("sample_id")
    predictions = pd.read_csv(PROJECT_ROOT / PREDICTIONS, float_precision="round_trip",
                              usecols=["sample_id", "y_true", "p_raw", "y_pred"], dtype={"sample_id": "string"})
    predictions = predictions.set_index("sample_id")
    if not predictions.index.is_unique or set(predictions.index) != set(locked.index):
        raise PrimaryMetricError("Prediction membership differs from the locked test set")
    predictions = predictions.loc[locked.index]
    y = locked["label"].to_numpy()
    scores = predictions["p_raw"].to_numpy()
    if not np.array_equal(y, predictions["y_true"]) or not np.array_equal(np.unique(y), [0, 1]):
        raise PrimaryMetricError("Invalid test labels")
    if scores.dtype != np.float64 or not ((0 <= scores) & (scores <= 1)).all():
        raise PrimaryMetricError("Invalid test raw scores")
    threshold = json.loads((PROJECT_ROOT / THRESHOLD).read_bytes())["threshold_p_raw"]
    if not 0 <= threshold <= 1 or not np.array_equal(scores >= threshold, predictions["y_pred"]):
        raise PrimaryMetricError("Frozen raw-score decisions differ")

    discrimination = compute_threshold_free_metrics(y, scores)
    counts = compute_count_metrics(y, scores, threshold)
    rates = compute_threshold_dependent_metrics(y, scores, threshold)
    estimates = {key: discrimination[key] for key in ("auc_roc", "auc_pr")}
    estimates.update({key: counts[key] for key in ("tp", "tn", "fp", "fn")})
    estimates.update({key: rates[key] for key in ("sensitivity", "specificity")})
    frozen = pd.read_csv(PROJECT_ROOT / METRICS, float_precision="round_trip")
    stored = frozen.loc[frozen["scope"] == "test"].set_index("metric", verify_integrity=True)["value"]
    for metric, value in estimates.items():
        if value != stored[metric]:
            raise PrimaryMetricError(f"Point estimate differs for {metric}")
    return {"passed": True, "n": len(y), "threshold_p_raw": threshold, **estimates}


if __name__ == "__main__":
    try:
        print(json.dumps(verify(), allow_nan=False))
    except PrimaryMetricError as exc:
        sys.exit(f"Primary metric check failed: {exc}.")
    except Exception as exc:
        sys.exit(f"Primary metric input check failed ({type(exc).__name__}).")
