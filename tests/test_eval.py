import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval.evaluate import EvaluationError, evaluate, to_account_level  # noqa: E402
from eval.splits import assign_split, split_digest, summarize  # noqa: E402


def make_accounts(n=1000, pos_rate=0.2, seed=0):
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < pos_rate).astype(int)
    return pd.DataFrame({"account_id": [f"u{i:05d}" for i in range(n)], "account_label": labels})


class SplitTests(unittest.TestCase):
    def test_each_class_gets_thirty_percent(self):
        acc = make_accounts()
        split = assign_split(acc)
        for label, group in split.groupby("account_label"):
            self.assertEqual((group["split"] == "test").sum(), round(0.3 * len(group)))

    def test_independent_of_row_order(self):
        acc = make_accounts()
        a = assign_split(acc)
        b = assign_split(acc.sample(frac=1, random_state=7))
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(split_digest(a), split_digest(b))

    def test_digest_changes_when_labels_change(self):
        acc = make_accounts()
        changed = acc.copy()
        changed.loc[0, "account_label"] = 1 - changed.loc[0, "account_label"]
        self.assertNotEqual(split_digest(assign_split(acc)), split_digest(assign_split(changed)))

    def test_duplicate_accounts_rejected(self):
        acc = pd.concat([make_accounts(10), make_accounts(10)])
        with self.assertRaises(ValueError):
            assign_split(acc)


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.split = assign_split(make_accounts())
        self.manifest = pd.DataFrame([summarize("toy", self.split)])
        self.loader = lambda name: self.split

    def scores(self, method, score, needs_labels=0, digest=None):
        df = pd.DataFrame({"dataset": "toy", "method": method, "account_id": self.split["account_id"],
                           "score": score, "needs_labels": needs_labels})
        if digest is not None:
            df["split_digest"] = digest
        return df

    def run_eval(self, scores, **kw):
        return evaluate(scores, split_loader=self.loader, manifest=self.manifest, bootstrap=200, **kw)

    def test_perfect_and_inverted_scores(self):
        y = self.split["account_label"].to_numpy(float)
        res = self.run_eval(pd.concat([self.scores("perfect", y), self.scores("inverted", -y)]))
        auc = dict(zip(res["method"], res["auc"]))
        self.assertAlmostEqual(auc["perfect"], 1.0)
        self.assertAlmostEqual(auc["inverted"], 0.0)
        self.assertTrue((res["n_evaluated"] == (self.split["split"] == "test").sum()).all())

    def test_only_test_accounts_are_scored(self):
        # 训练集账号的分数被故意设成“作弊”的完美值，测试集上是随机数：结果应接近 0.5
        rng = np.random.default_rng(1)
        y = self.split["account_label"].to_numpy(float)
        score = np.where(self.split["split"] == "train", y, rng.random(len(y)))
        res = self.run_eval(self.scores("leaky", score))
        self.assertLess(abs(res["auc"].iloc[0] - 0.5), 0.1)

    def test_missing_test_accounts_raise(self):
        s = self.scores("partial", np.random.default_rng(2).random(len(self.split)))
        test_ids = self.split.loc[self.split["split"] == "test", "account_id"]
        s = s[~s["account_id"].isin(test_ids.iloc[:5])]
        with self.assertRaises(EvaluationError):
            self.run_eval(s)
        res = self.run_eval(s, allow_missing=True)
        self.assertLess(res["coverage"].iloc[0], 1.0)

    def test_supervised_needs_matching_digest(self):
        y = self.split["account_label"].to_numpy(float)
        with self.assertRaises(EvaluationError):
            self.run_eval(self.scores("sup", y, needs_labels=1))
        with self.assertRaises(EvaluationError):
            self.run_eval(self.scores("sup", y, needs_labels=1, digest="0" * 64))
        res = self.run_eval(self.scores("sup", y, needs_labels=1, digest=self.manifest["digest"].iloc[0]))
        self.assertEqual(res["needs_labels"].iloc[0], 1)

    def test_review_level_needs_aggregation(self):
        s = self.scores("rev", np.random.default_rng(3).random(len(self.split)))
        doubled = pd.concat([s, s.assign(score=s["score"] + 1)])
        with self.assertRaises(EvaluationError):
            to_account_level(doubled, None)
        acc = to_account_level(doubled, "max")
        self.assertEqual(len(acc), len(self.split))
        np.testing.assert_allclose(acc.sort_values("account_id")["score"].to_numpy(),
                                   s.sort_values("account_id")["score"].to_numpy() + 1)


if __name__ == "__main__":
    unittest.main()
