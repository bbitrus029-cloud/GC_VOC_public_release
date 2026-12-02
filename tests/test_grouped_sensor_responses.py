"""Public ID reconciliation on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.grouped_sensor_responses import GroupedResponseError, align_categories


def test_public_alignment() -> None:
    ids = np.array([f"pub_{i:032x}" for i in range(4)])
    labels = np.array([0, 1, 1, 0])
    categories = np.array([1, 5, 4, 2])
    index = pd.DataFrame({"sample_id": ids, "label": labels, "disease_category": categories})
    shuffled = index.iloc[[3, 2, 0, 1]]
    np.testing.assert_array_equal(align_categories(ids, labels, shuffled), categories)
    with pytest.raises(GroupedResponseError, match="Duplicate"):
        align_categories(ids, labels, index.iloc[[0, 1, 1, 3]])
    with pytest.raises(GroupedResponseError, match="membership"):
        align_categories(ids, labels, shuffled.iloc[1:])
    with pytest.raises(GroupedResponseError, match="disagree"):
        align_categories(ids, 1 - labels, shuffled)
