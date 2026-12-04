"""FraudSquad 接管前后配对分析（E 组，回应审稿意见第 1、3 节）。

回答两个问题：
  1. 生成评论出现之前，数据集的选样规则已经透露了多少信息？
     固定同一批测试账号和同一套"是否被接管"标签，比较按【接管前评论数】与【接管后评论数】排序的 AUC，
     报告两者的配对差值及分层配对 bootstrap 区间。
  2. 生成评论出现之后，有多少被接管账号因此触发了 LOF？
     LOF 只在"接管前世界"（全部账号、只含真实评论）上拟合，标准化参数、burstiness 填充值、
     判定阈值（参考账号分数的 95 分位）全部固定在接管前世界，不使用标签；
     再把每个被接管账号的接管前、接管后特征各打一次分，统计判定是否改变。

接管前 = 只保留 label_source == 'real_baseline' 的评论；接管后 = 全部评论（交付数据本身）。
未被接管账号两种状态完全相同。

用法::

    python src/eval/takeover_paired.py      # 写出 results/takeover_paired.csv 与 .md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "eval"))

from features.build_feature_table import compute_account_features  # noqa: E402
from splits import load_split, read_manifest  # noqa: E402

DATASETS = ["fraudsquad_llama3", "fraudsquad_qwen2", "fraudsquad_qwen_dsr1"]
NAMES = {"fraudsquad_llama3": "FS-Llama3", "fraudsquad_qwen2": "FS-Qwen2", "fraudsquad_qwen_dsr1": "FS-Qwen-DSR1"}
RAW = ["n_reviews", "active_days", "daily_avg_reviews", "max_daily_reviews",
       "burstiness", "rating_deviation", "extreme_ratio"]
LOF_CONFIG = {"n_neighbors": 20, "algorithm": "kd_tree"}  # 与 C 组 detect.py 相同
REPEATS, SEED, QUANTILE = 1000, 42, 0.95


def _features(reviews: pd.DataFrame) -> pd.DataFrame:
    f = compute_account_features(reviews[["user_id", "item_id", "rating", "date"]])
    return f.set_index("user_id")


def _standardise(f: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    """用接管前世界（ref）的均值、标准差和 burstiness 中位数处理 f。"""
    med = ref["burstiness"].median()
    g = f.copy()
    g["burstiness"] = g["burstiness"].fillna(med)
    r = ref.copy()
    r["burstiness"] = r["burstiness"].fillna(med)
    mean, std = r[RAW].mean(), r[RAW].std().replace(0, 1.0)
    z = (g[RAW] - mean) / std
    return np.column_stack([z.to_numpy(), g["burstiness_missing"].to_numpy()])


def _paired_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float, float, float]:
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    sa, sb, sd = (np.empty(REPEATS) for _ in range(3))
    for i in range(REPEATS):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        sa[i], sb[i] = roc_auc_score(y[idx], a[idx]), roc_auc_score(y[idx], b[idx])
        sd[i] = sb[i] - sa[i]
    q = lambda s: np.quantile(s, [0.025, 0.975])  # noqa: E731
    return (*q(sa), *q(sb), *q(sd))


def analyse(ds: str) -> dict:
    rev = pd.read_parquet(ROOT / f"data/processed/unified/{ds}.parquet",
                          columns=["user_id", "item_id", "rating", "date", "label_source"])
    rev["user_id"] = rev["user_id"].astype(str)
    taken = set(rev.loc[rev["label_source"] == "llm_generated", "user_id"])
    pre_rev = rev[rev["label_source"] == "real_baseline"]

    post, pre = _features(rev), _features(pre_rev)
    missing_pre = sorted(set(post.index) - set(pre.index))
    if missing_pre:
        raise SystemExit(f"{ds}: {len(missing_pre)} 个账号在接管前没有真实评论，配对无法成立")

    split = load_split(ds)
    split["account_id"] = split["account_id"].astype(str)
    test = split.loc[split["split"] == "test", "account_id"].to_numpy()
    y = np.array([1 if a in taken else 0 for a in test])
    man = read_manifest().set_index("dataset").loc[ds]
    if (len(test), y.sum()) != (man["n_test"], man["n_test_positive"]):
        raise SystemExit(f"{ds}: 测试集规模与清单不一致")

    a = pre.loc[test, "n_reviews"].to_numpy(float)
    b = post.loc[test, "n_reviews"].to_numpy(float)
    auc_pre, auc_post = roc_auc_score(y, a), roc_auc_score(y, b)
    lo_a, hi_a, lo_b, hi_b, lo_d, hi_d = _paired_ci(y, a, b)

    # LOF：只在接管前世界拟合，阈值也固定在接管前世界
    ref_idx = pre.index
    x_ref = _standardise(pre, pre)
    lof = LocalOutlierFactor(novelty=True, **LOF_CONFIG).fit(x_ref)
    ref_scores = -lof.score_samples(x_ref)
    thr = np.quantile(ref_scores, QUANTILE)
    tk = sorted(taken)
    s_pre = -lof.score_samples(_standardise(pre.loc[tk], pre))
    s_post = -lof.score_samples(_standardise(post.loc[tk], pre))
    f_pre, f_post = s_pre > thr, s_post > thr
    in_test = np.isin(tk, test)

    def flips(mask):
        return dict(n=int(mask.sum()), pre=int(f_pre[mask].sum()), post=int(f_post[mask].sum()),
                    up=int((~f_pre & f_post)[mask].sum()), down=int((f_pre & ~f_post)[mask].sum()))

    return dict(
        dataset=ds, n_test=len(test), positives=int(y.sum()),
        auc_pre=auc_pre, auc_pre_lo=lo_a, auc_pre_hi=hi_a,
        auc_post=auc_post, auc_post_lo=lo_b, auc_post_hi=hi_b,
        diff=auc_post - auc_pre, diff_lo=lo_d, diff_hi=hi_d,
        pos_pre_median=float(np.median(a[y == 1])), neg_median=float(np.median(a[y == 0])),
        n_ref=len(ref_idx), lof_threshold=float(thr),
        **{f"all_{k}": v for k, v in flips(np.ones(len(tk), bool)).items()},
        **{f"test_{k}": v for k, v in flips(in_test).items()},
    )


def to_markdown(df: pd.DataFrame, overlap: str) -> str:
    t1 = "\n".join(
        f"| {NAMES[r.dataset]} | {r.n_test:,}（{r.positives}） | {r.auc_pre:.3f} [{r.auc_pre_lo:.3f}, {r.auc_pre_hi:.3f}] | "
        f"{r.auc_post:.3f} [{r.auc_post_lo:.3f}, {r.auc_post_hi:.3f}] | {r.diff:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] | "
        f"{r.pos_pre_median:.0f} / {r.neg_median:.0f} |"
        for r in df.itertuples())
    t2 = "\n".join(
        f"| {NAMES[r.dataset]} | {r.all_n:,} | {r.all_pre} | {r.all_post} | {r.all_up} | {r.all_down} | "
        f"{r.test_n} | {r.test_pre} | {r.test_post} | {r.test_up} | {r.test_down} |"
        for r in df.itertuples())
    return f"""# FraudSquad 接管前后配对分析

> 由 `python src/eval/takeover_paired.py` 生成。接管前 = 账号只保留真实评论；接管后 = 交付数据（真实评论加生成评论）。
> 未被接管账号两种状态相同。

## 表 A　按评论数排序的 AUC：接管前 vs 接管后

同一批测试账号、同一套"是否被接管"标签。区间为分层配对 bootstrap {REPEATS} 次的 95% 百分位区间（seed {SEED}），
差值 = 接管后 − 接管前，在同一批重抽样上计算。

| 版本 | 测试账号（被接管） | 接管前评论数 AUC | 接管后评论数 AUC | 差值 | 接管前评论数中位数（被接管 / 未被接管） |
|---|---|---|---|---|---|
{t1}

## 表 B　生成评论是否让被接管账号触发 LOF

LOF（k=20）只在接管前世界的全部账号上拟合，标准化参数、burstiness 填充值和阈值（参考账号分数的
{QUANTILE:.0%} 分位）都取自接管前世界，**不使用标签**。对每个被接管账号，用同一个 LOF 分别给接管前、接管后特征打分。

| 版本 | 被接管账号 | 接管前超阈值 | 接管后超阈值 | 正常→异常 | 异常→正常 | 其中测试集账号 | 接管前 | 接管后 | 正常→异常 | 异常→正常 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{t2}

## 三个版本的关联

{overlap}
"""


def main() -> int:
    rows = [analyse(ds) for ds in DATASETS]
    df = pd.DataFrame(rows)
    sets = {}
    for ds in DATASETS:
        r = pd.read_parquet(ROOT / f"data/processed/unified/{ds}.parquet", columns=["user_id", "label_source"])
        sets[ds] = set(r.loc[r["label_source"] == "llm_generated", "user_id"].astype(str))
    union = set().union(*sets.values())
    l, q, d = (sets[k] for k in DATASETS)
    overlap = (f"被接管账号数：Llama3 {len(l):,}、Qwen2 {len(q):,}、Qwen-DSR1 {len(d):,}；"
               f"Llama3 与 Qwen2 共有 {len(l & q):,} 个，Llama3 与 Qwen-DSR1 共有 {len(l & d):,} 个，"
               f"Qwen2 与 Qwen-DSR1 共有 {len(q & d):,} 个；三版合计去重后 {len(union):,} 个。"
               "三版共享同一真实评论底库，因此不是三个独立样本，跨版本合并估计时应按底层账号成组重采样。")
    out = ROOT / "results" / "takeover_paired"
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".md").write_text(to_markdown(df, overlap), encoding="utf-8")
    print(df.to_string())
    print(overlap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
