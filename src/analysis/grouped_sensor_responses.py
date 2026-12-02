"""Participant quartiles of processed Pipeline A responses in the released cohort."""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.config import CLIP_LENGTH_L, GAS_CHANNELS, PROJECT_ROOT

CATEGORIES = ("HC", "BGL", "LGIN", "HGIN", "EGC", "AGC")
CATEGORY_COUNTS = (158, 352, 49, 71, 122, 220)
ENDPOINT_COUNTS = (559, 413)
UNIT = "fractional_change_from_compensated_baseline"
KEY = ["grouping", "group_id", "channel", "response_frame"]
QUANTILES = ["q25", "median", "q75"]
INDEX_COLUMNS = ["sample_id", "label", "disease_category"]
REFERENCE = PROJECT_ROOT / "outputs/analysis/grouped_sensor_responses/group_channel_frame_summary.csv"
FROZEN_SHA256 = "86dd710f0debb7f9479e6c9a3cd56a70b84b3481265583b348da7c4fd7e9a103"


class GroupedResponseError(ValueError):
    """Aggregate diagnostic suitable for the public command."""


def align_categories(ids: np.ndarray, labels: np.ndarray, index: pd.DataFrame) -> np.ndarray:
    """Return validated category codes in tensor order using the retained public IDs."""
    if ids.ndim != 1 or ids.dtype.kind != "U" or labels.shape != ids.shape or labels.dtype.kind not in "iu":
        raise GroupedResponseError("Invalid tensor ID or label schema")
    if list(index.columns) != INDEX_COLUMNS or index.isna().any().any():
        raise GroupedResponseError("Invalid public index schema or missing values")
    if not index["sample_id"].str.fullmatch(r"pub_[0-9a-f]{32}", na=False).all():
        raise GroupedResponseError("Invalid public ID encoding")
    if index["sample_id"].duplicated().any() or len(np.unique(ids)) != len(ids):
        raise GroupedResponseError("Duplicate participant IDs")
    if len(index) != len(ids) or set(index["sample_id"]) != set(ids):
        raise GroupedResponseError("Participant membership differs between sources")

    aligned = index.set_index("sample_id").loc[ids]
    categories = aligned["disease_category"].to_numpy()
    index_labels = aligned["label"].to_numpy()
    if categories.dtype.kind not in "iu" or not np.isin(categories, np.arange(len(CATEGORIES))).all():
        raise GroupedResponseError("Invalid clinical categories")
    if (index_labels.dtype.kind not in "iu" or not np.array_equal(index_labels, categories >= 3)
            or not np.array_equal(index_labels, labels)):
        raise GroupedResponseError("Endpoint labels and clinical categories disagree")
    return categories


def calculate_summary() -> pd.DataFrame:
    """Compute both grouping levels directly over participants, retaining every frame."""
    data = PROJECT_ROOT / "data/processed"
    with np.load(data / "sequences/pipeline_a_raw.npz", allow_pickle=False) as archive:
        x, ids, labels = archive["x"], archive["sample_id"], archive["label"]
        channels, clip = archive["channel_names"], archive["clip_length_L"]
    frames = CLIP_LENGTH_L
    if (x.dtype != np.float64 or x.shape != (sum(CATEGORY_COUNTS), frames, len(GAS_CHANNELS))
            or ids.shape != (len(x),) or not np.isfinite(x).all()):
        raise GroupedResponseError("Signal dimensions, precision or completeness differ")
    if not np.array_equal(channels, GAS_CHANNELS) or clip.shape != () or clip.dtype.kind not in "iu" or clip != frames:
        raise GroupedResponseError("Channel order or clip length differs")
    index = pd.read_csv(data / "sample_index.csv", usecols=INDEX_COLUMNS, dtype={"sample_id": "string"})
    categories = align_categories(ids, labels, index)

    groups = [("endpoint", "comparators", categories < 3), ("endpoint", "high_grade", categories >= 3)]
    groups += [("clinical_category", name, categories == code) for code, name in enumerate(CATEGORIES)]
    counts = tuple(int(mask.sum()) for _, _, mask in groups)
    if counts != ENDPOINT_COUNTS + CATEGORY_COUNTS:
        raise GroupedResponseError("Group denominators differ from the frozen cohort")

    records = []
    for (grouping, group_id, mask), count in zip(groups, counts, strict=True):
        quantiles = np.quantile(x[mask], [0.25, 0.5, 0.75], axis=0, method="linear")
        if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=0) < 0).any():
            raise GroupedResponseError("Invalid participant quartiles")
        records.append(pd.DataFrame({
            "grouping": grouping, "group_id": group_id,
            "channel": np.repeat(GAS_CHANNELS, frames), "response_frame": np.tile(np.arange(frames), len(GAS_CHANNELS)),
            "unit": UNIT, "n_participants": count,
            **{name: quantiles[i].T.reshape(-1) for i, name in enumerate(QUANTILES)},
        }))
    return pd.concat(records, ignore_index=True)


def verify_summary(output: Path | None = None) -> dict:
    """Recalculate, reopen and compare with the authenticated CSV before exposing an optional copy."""
    reference_bytes = REFERENCE.read_bytes()
    if hashlib.sha256(reference_bytes).hexdigest() != FROZEN_SHA256:
        raise GroupedResponseError("Frozen summary authentication failed")
    if output is not None and (output.exists() or output.is_symlink()):
        raise GroupedResponseError("Output must be a new file")
    computed = calculate_summary()
    with TemporaryDirectory(dir=None if output is None else output.parent) as temp:
        generated = Path(temp) / REFERENCE.name
        computed.to_csv(generated, index=False, float_format="%.17g", lineterminator="\n")
        saved = pd.read_csv(generated, float_precision="round_trip")
        reference = pd.read_csv(BytesIO(reference_bytes), float_precision="round_trip")
        if len(saved) != 84480 or saved.duplicated(KEY).any():
            raise GroupedResponseError("Incomplete or repeated aggregate keys")
        for expected in (computed, reference):
            if not saved.equals(expected):
                raise GroupedResponseError("Aggregate schema, row order, denominators or values differ")
            for name in QUANTILES:
                saved_bits = saved[name].to_numpy().view(np.uint64)
                if not np.array_equal(saved_bits, expected[name].to_numpy().view(np.uint64)):
                    raise GroupedResponseError("Full-precision quartiles differ")
        if generated.read_bytes() != reference_bytes:
            raise GroupedResponseError("CSV serialization differs from the frozen bytes")
        if output is not None:
            output.hardlink_to(generated)
    return {"rows": len(saved), "quantile_values": len(saved) * len(QUANTILES), "byte_identical": True,
            "sha256": FROZEN_SHA256}
