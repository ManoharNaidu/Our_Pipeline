"""--numeric: numeric attributes appended to the GNN features, z-scored with train-node statistics only."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "gnn"))  # train_gnn.py is a script
import train_gnn as T  # noqa: E402


def test_append_numeric_uses_train_statistics_only():
    feats = np.zeros((5, 3), dtype=np.float32)
    numeric = np.array([[1.0, 7.0], [3.0, 7.0], [100.0, 7.0], [-50.0, 7.0], [2.0, 7.0]])
    out, info = T.append_numeric(feats, numeric, train_ids=[0, 1])
    assert out.shape == (5, 5) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, :3], 0)
    np.testing.assert_allclose(out[[0, 1], 3], [-1.0, 1.0])        # train mean 2, std 1
    np.testing.assert_allclose(out[2, 3], 98.0)                     # non-train values never enter the statistics
    np.testing.assert_allclose(out[:, 4], 0)                        # constant column: centred, not divided by 0
    assert info["train_mean"] == [2.0, 7.0] and info["train_std"] == [1.0, 0.0]


def test_changing_non_train_rows_leaves_train_rows_unchanged():
    feats = np.ones((4, 2), dtype=np.float32)
    a, _ = T.append_numeric(feats, np.array([[1.0], [2.0], [3.0], [4.0]]), train_ids=[0, 1])
    b, _ = T.append_numeric(feats, np.array([[1.0], [2.0], [300.0], [-4.0]]), train_ids=[0, 1])
    np.testing.assert_array_equal(a[:2], b[:2])
