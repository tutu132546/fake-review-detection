"""少标注的有监督行为基线（E 组，回应审稿意见第 2 节）。

同样 7 个行为特征，给模型一部分训练账号的标签，账号排序能改善多少：
  - 标注预算 = 训练账号的 1%、5%、100%（分母是训练账号，不是全部账号）；
  - 每个预算重复抽样 20 次（100% 只有一次），按标签分层抽样，保证每次至少有正例；
  - 每次抽样，逻辑回归与梯度提升树使用完全相同的标注账号，差异只来自模型；
  - 一律在统一划分的同一批测试账号上计算 AUC；
  - 另报"评论数分层 AUC"：只在评论数落在同一区间的正负账号之间比较，按区间人数加权，
    并报告覆盖的测试账号比例，用来判断模型是否学到了活跃度以外的信息。

用法::

    python src/eval/few_label.py --datasets yelpchi fraudsquad_llama3 fraudsquad_qwen2 fraudsquad_qwen_dsr1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
from splits import load_split  # noqa: E402

FEATURES = ["n_reviews", "active_days", "daily_avg_reviews", "max_daily_reviews",
            "burstiness", "rating_deviation", "extreme_ratio"]
BUDGETS = [0.01, 0.05, 1.0]
REPEATS, SEED = 20, 42
BINS = [0, 1, 2, 3, 5, 10, 20, 50, np.inf]


def models():
    return {
        "逻辑回归": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=1000, class_weight="balanced")),
        "梯度提升树": HistGradientBoostingClassifier(random_state=0),
    }


def stratified_auc(y: np.ndarray, s: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """评论数同区间内的 AUC，按区间人数加权；返回 (加权 AUC, 覆盖比例)。"""
    b = pd.cut(n, BINS, right=True)
    tot, acc = 0, 0.0
    for key in b.categories:
        m = np.asarray(b == key)
        if m.sum() and 0 < y[m].sum() < m.sum():
            acc += m.sum() * roc_auc_score(y[m], s[m])
            tot += m.sum()
    return (acc / tot if tot else np.nan), tot / len(y)


def sample(idx_pos: np.ndarray, idx_neg: np.ndarray, frac: float, rng) -> np.ndarray:
    k_pos = max(1, round(len(idx_pos) * frac))
    k_neg = max(1, round(len(idx_neg) * frac))
    return np.concatenate([rng.choice(idx_pos, k_pos, replace=False),
                           rng.choice(idx_neg, k_neg, replace=False)])


def run(ds: str) -> pd.DataFrame:
    d = pd.read_csv(ROOT / f"data/processed/features/feature_table_{ds}.csv", dtype={"user_id": str})
    sp = load_split(ds)
    sp["account_id"] = sp["account_id"].astype(str)
    d = d.merge(sp[["account_id", "split"]], left_on="user_id", right_on="account_id", validate="1:1")
    X, y = d[FEATURES].to_numpy(float), d["account_is_fake"].to_numpy()
    tr, te = np.flatnonzero(d["split"] == "train"), np.flatnonzero(d["split"] == "test")
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    n_te = d["n_reviews"].to_numpy()[te]

    rows = []
    rc = roc_auc_score(y[te], n_te)
    rows.append(dict(dataset=ds, budget="—", model="评论数（参照）", repeat=0, n_labeled=0, n_labeled_pos=0,
                     auc=rc, strat_auc=stratified_auc(y[te], n_te.astype(float), n_te)[0],
                     strat_coverage=stratified_auc(y[te], n_te.astype(float), n_te)[1]))
    rng = np.random.default_rng(SEED)
    for frac in BUDGETS:
        reps = 1 if frac == 1.0 else REPEATS
        for r in range(reps):
            lab = tr if frac == 1.0 else sample(pos, neg, frac, rng)
            for name, m in models().items():
                m.fit(X[lab], y[lab])
                s = m.predict_proba(X[te])[:, 1]
                sa, cov = stratified_auc(y[te], s, n_te)
                rows.append(dict(dataset=ds, budget=f"{frac:.0%}", model=name, repeat=r,
                                 n_labeled=len(lab), n_labeled_pos=int(y[lab].sum()),
                                 auc=roc_auc_score(y[te], s), strat_auc=sa, strat_coverage=cov))
    return pd.DataFrame(rows)


def summarise(raw: pd.DataFrame) -> pd.DataFrame:
    g = raw.groupby(["dataset", "budget", "model"], sort=False)
    return g.agg(n_labeled=("n_labeled", "first"), n_labeled_pos=("n_labeled_pos", "first"),
                 repeats=("auc", "size"), auc_mean=("auc", "mean"),
                 auc_lo=("auc", lambda s: s.quantile(0.025)), auc_hi=("auc", lambda s: s.quantile(0.975)),
                 strat_auc_mean=("strat_auc", "mean"), strat_coverage=("strat_coverage", "mean")).reset_index()


def to_markdown(s: pd.DataFrame) -> str:
    lines = "\n".join(
        f"| {r.dataset} | {r.budget} | {r.model} | {r.n_labeled:,}（{r.n_labeled_pos}） | {r.repeats} | "
        f"{r.auc_mean:.3f}" + (f" [{r.auc_lo:.3f}, {r.auc_hi:.3f}]" if r.repeats > 1 else "") +
        f" | {r.strat_auc_mean:.3f} | {r.strat_coverage:.0%} |"
        for r in s.itertuples())
    return f"""# 少标注的有监督行为基线

> 由 `python src/eval/few_label.py` 生成。7 个行为特征；标注预算的分母是**训练账号**；
> 1% 与 5% 各按标签分层重复抽样 {REPEATS} 次（seed {SEED}），同一次抽样中逻辑回归与梯度提升树使用相同的标注账号。
> AUC 一律在统一划分的测试账号上计算；方括号为 {REPEATS} 次重复的 2.5% 到 97.5% 分位，反映抽哪些账号来标注带来的波动。
> "评论数分层 AUC"只在评论数同区间（{', '.join(str(b) for b in BINS[1:-1])} 为分界）的正负账号之间比较，按人数加权；
> "覆盖"为参与分层比较的测试账号比例（只含单一类别的区间无法比较）。

| 数据集 | 标注预算 | 模型 | 标注账号（正例） | 重复次数 | AUC | 评论数分层 AUC | 覆盖 |
|---|---|---|---|---:|---|---:|---:|
{lines}
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["yelpchi", "fraudsquad_llama3", "fraudsquad_qwen2", "fraudsquad_qwen_dsr1"])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "few_label")
    a = ap.parse_args(argv)
    raw = pd.concat([run(ds) for ds in a.datasets], ignore_index=True)
    s = summarise(raw)
    raw.to_csv(a.out.parent / f"{a.out.name}_runs.csv", index=False)
    s.to_csv(a.out.with_suffix(".csv"), index=False)
    a.out.with_suffix(".md").write_text(to_markdown(s), encoding="utf-8")
    print(s.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
