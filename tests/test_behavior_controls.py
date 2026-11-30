"""Regression guards for the event-level control's common action budget."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/models/multidata'))
from behavior_controls import proposed_edits


class BehaviorBudgetTests(unittest.TestCase):
    def setUp(self):
        self.real = pd.DataFrame({
            'user': ['a'] * 3, 'product': ['p', 'q', 'r'], 'star': [3, 3, 4],
            'dt': pd.to_datetime(['2020-01-01', '2020-02-01', '2020-03-01']),
        })
        self.generated = pd.DataFrame({
            'user': ['a', 'a', 'b'], 'product': ['s', 't', 'u'], 'star': [5, 5, 5],
            'dt': pd.to_datetime(['2020-04-01'] * 3),
        })

    def test_category_budget_preserves_history_and_relationships(self):
        history = self.real.copy(deep=True)
        original = self.generated.copy(deep=True)
        rating = np.array([[0, 0, 0, 0, 0, -1, 0]])
        result = proposed_edits(self.real, self.generated, [{'uid': 'a'}], rating)
        pd.testing.assert_frame_equal(history, self.real)
        pd.testing.assert_frame_equal(original, self.generated)
        pd.testing.assert_frame_equal(result[['user', 'product']], original[['user', 'product']])
        self.assertEqual(result.star.tolist(), [3, 3, 5])
        self.assertTrue(result.dt.equals(original.dt))

    def test_count_category_is_a_recorded_zero_effect_attempt(self):
        result = proposed_edits(
            self.real, self.generated, [{'uid': 'a'}], np.array([[-1, 0, 0, 0, 0, 0, 0]])
        )
        pd.testing.assert_frame_equal(result, self.generated)

    def test_invalid_synthetic_event_count_fails(self):
        generated = pd.concat([self.generated.iloc[:2]] * 2, ignore_index=True)
        with self.assertRaises(ValueError):
            proposed_edits(self.real, generated, [{'uid': 'a'}], np.ones((1, 7)))


if __name__ == '__main__':
    unittest.main()
