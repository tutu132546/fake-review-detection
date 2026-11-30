"""划分逻辑的单元测试（不依赖真实数据）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.splits import _allocate, assign_account_splits, split_dataset  # noqa: E402


def make_accounts(n_pos: int, n_neg: int) -> pd.DataFrame:
    ids = [f"p{i:04d}" for i in range(n_pos)] + [f"n{i:04d}" for i in range(n_neg)]
    labels = [1] * n_pos + [0] * n_neg
    return pd.DataFrame({"account_id": ids, "account_label": labels})


def make_reviews(accounts: pd.DataFrame, per_account: int = 3) -> pd.DataFrame:
    rows = []
    for r in accounts.itertuples(index=False):
        for k in range(per_account):
            rows.append(
                {
                    "review_id": f"{r.account_id}-{k}",
                    "user_id": r.account_id,
                    "item_id": f"i{k}",
                    "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=k),
                    "label": 1 if r.account_label == 1 and k == 0 else 0,
                }
            )
    return pd.DataFrame(rows)


class TestAllocation(unittest.TestCase):
    def test_total_preserved(self):
        for n in (3, 7, 10, 101, 1000):
            counts = _allocate(n, (0.6, 0.2, 0.2))
            self.assertEqual(sum(counts), n, n)

    def test_no_empty_split_when_enough(self):
        for n in (3, 4, 5, 11):
            counts = _allocate(n, (0.6, 0.2, 0.2))
            self.assertTrue(all(c >= 1 for c in counts), (n, counts))


class TestAssign(unittest.TestCase):
    def setUp(self):
        self.accounts = make_accounts(150, 450)
        self.out = assign_account_splits(self.accounts, seed=42)

    def test_disjoint_and_complete(self):
        sets = {s: set(self.out.loc[self.out.split == s, "account_id"]) for s in ("train", "val", "test")}
        self.assertEqual(len(sets["train"] & sets["val"]), 0)
        self.assertEqual(len(sets["train"] & sets["test"]), 0)
        self.assertEqual(len(sets["val"] & sets["test"]), 0)
        self.assertEqual(len(sets["train"] | sets["val"] | sets["test"]), len(self.accounts))

    def test_stratified(self):
        for split in ("train", "val", "test"):
            part = self.out[self.out.split == split]
            self.assertAlmostEqual(part.account_label.mean(), 0.25, places=3)

    def test_deterministic(self):
        again = assign_account_splits(self.accounts, seed=42)
        pd.testing.assert_frame_equal(self.out, again)
        other = assign_account_splits(self.accounts, seed=7)
        self.assertFalse(self.out.split.equals(other.split))

    def test_ratio_tolerance(self):
        share = self.out.split.value_counts(normalize=True)
        self.assertAlmostEqual(share["train"], 0.6, places=2)
        self.assertAlmostEqual(share["val"], 0.2, places=2)
        self.assertAlmostEqual(share["test"], 0.2, places=2)


class TestSplitDataset(unittest.TestCase):
    def test_reviews_follow_accounts(self):
        accounts = make_accounts(40, 160)
        reviews = make_reviews(accounts)
        res = split_dataset("toy", reviews, accounts, seed=42)
        merged = reviews.merge(res.reviews, on=["review_id", "user_id"])
        by_user = merged.groupby("user_id")["split"].nunique()
        self.assertTrue((by_user == 1).all())

    def test_too_small_rejected(self):
        accounts = make_accounts(2, 3)
        with self.assertRaises(Exception):
            split_dataset("toy", make_reviews(accounts), accounts)

    def test_missing_account_rejected(self):
        accounts = make_accounts(40, 160)
        reviews = make_reviews(accounts)
        reviews.loc[0, "user_id"] = "not-in-account-table"
        with self.assertRaises(Exception):
            split_dataset("toy", reviews, accounts)


if __name__ == "__main__":
    unittest.main()
