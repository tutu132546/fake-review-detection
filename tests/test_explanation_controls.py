"""Checks for the missing-truth and label-free neighbor control conventions."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/models/multidata"))
from explanation_controls import direction_metrics, neighbor_directions


class ExplanationControlsTest(unittest.TestCase):
    def test_known_recovery_and_missing_top_dimension(self):
        truth = np.array([[2, -1, 0], [np.nan, 1, 0]], dtype=float)
        directions = np.array([[2, -1, 0], [9, 1, 0]], dtype=float)
        result = direction_metrics(directions, truth)
        np.testing.assert_array_equal(result["top1"], [True, False])
        np.testing.assert_array_equal(result["direction"], [True, False])
        np.testing.assert_allclose(result["cosine"], [1, 1])

    def test_random_batch_matches_each_vector(self):
        truth = np.array([[2, -1, 0], [1, 0, -3]], dtype=float)
        directions = np.random.default_rng(42).normal(size=(4, 2, 3))
        batched = direction_metrics(directions, truth)
        for repeat in range(4):
            single = direction_metrics(directions[repeat], truth)
            for metric in single:
                np.testing.assert_allclose(single[metric], batched[metric][repeat])

    def test_neighbors_use_only_model_normal_pool_and_exclude_target(self):
        features = np.array([[0, 0], [1, 0], [2, 0], [0.1, 0]], dtype=float)
        scores = np.array([1, 1, 1, 9], dtype=float)
        directions, pool_size = neighbor_directions(features, [0], scores, 1.5, 2)
        np.testing.assert_allclose(directions, [[1.5, 0]])
        self.assertEqual(pool_size, 3)

    def test_zero_direction_has_undefined_cosine(self):
        result = direction_metrics(np.array([[0, 0]]), np.array([[1, 0]]))
        self.assertFalse(result["direction"][0])
        self.assertTrue(np.isnan(result["cosine"][0]))


if __name__ == "__main__":
    unittest.main()
