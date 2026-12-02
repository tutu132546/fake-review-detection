"""统一评估脚本（E 组）：所有方法在同一批测试账号上计算指标。

评估约定
--------
1. 指标只在统一划分的**测试集账号**上计算，见 ``src/eval/splits.py``。
   无监督方法可以在全体账号上拟合（不使用标签），但只取测试集账号的分数参与评估。
2. 有监督方法只能用训练集账号训练，分数文件必须带 ``split_digest`` 列，且与
   ``results/eval_split_manifest.csv`` 中该数据集的摘要一致，否则拒绝评估。
3. 分数越高表示越可疑。评论级分数（如 FraudSquad 原方法）需先聚合到账号级，
   聚合方式通过 ``--agg`` 指定（默认 max：账号内最可疑的一条评论）。
4. 测试集账号必须全部有分数；缺失时报错，除非显式加 ``--allow-missing``（结果表会标注覆盖率）。

分数文件格式（CSV，可一次传入多个）
-----------------------------------
必需列：``dataset, method, account_id, score, needs_labels``
  - ``needs_labels``：1 表示该方法训练时用了标签（有监督），0 表示无监督；
可选列：``split_digest``（有监督方法必需）、``review_id``（评论级分数，需配合 ``--agg``）。

用法::

    python src/eval/evaluate.py --scores results_c.csv results_d.csv --out results/eval_main
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval.splits import SplitError, load_split, read_manifest  # noqa: E402

REQUIRED_COLUMNS = ["dataset", "method", "account_id", "score", "needs_labels"]
AGGREGATIONS = ("max", "mean")
TOP_K = (50, 100)


class EvaluationError(ValueError):
    """分数文件不符合评估约定时抛出。"""


# --------------------------------------------------------------------------
# 输入整理
# --------------------------------------------------------------------------

def read_scores(paths: Sequence[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = pd.read_csv(path, dtype={"account_id": str, "dataset": str, "method": str})
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise EvaluationError(f"{Path(path).name} 缺少列 {missing}；必需列为 {REQUIRED_COLUMNS}")
        df["source_file"] = Path(path).name
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    if out["score"].isna().any() or not np.isfinite(out["score"]).all():
        bad = out.loc[out["score"].isna() | ~np.isfinite(out["score"].fillna(0)), ["dataset", "method"]].drop_duplicates()
        raise EvaluationError(f"分数存在缺失或非有限值：{bad.to_dict('records')[:5]}")
    out["needs_labels"] = pd.to_numeric(out["needs_labels"], errors="raise").astype(int)
    if not set(out["needs_labels"].unique()) <= {0, 1}:
        raise EvaluationError("needs_labels 只能是 0 或 1")
    return out


def to_account_level(scores: pd.DataFrame, agg: Optional[str]) -> pd.DataFrame:
    """评论级分数聚合到账号级；账号级分数原样返回。"""
    keys = ["dataset", "method", "account_id"]
    counts = scores.groupby(keys).size()
    if (counts > 1).any():
        if agg is None:
            example = counts[counts > 1].index[0]
            raise EvaluationError(
                f"同一账号出现多行分数（例如 {example}）。若这是评论级分数，请用 --agg {'|'.join(AGGREGATIONS)} 指定聚合方式"
            )
        if agg not in AGGREGATIONS:
            raise EvaluationError(f"--agg 只支持 {AGGREGATIONS}")
    meta = scores.groupby(["dataset", "method"]).agg(
        needs_labels=("needs_labels", "max"),
        needs_labels_min=("needs_labels", "min"),
    )
    if (meta["needs_labels"] != meta["needs_labels_min"]).any():
        raise EvaluationError("同一方法的 needs_labels 取值不一致")
    account = scores.groupby(keys)["score"].agg(agg or "first").reset_index()
    account = account.merge(meta[["needs_labels"]].reset_index(), on=["dataset", "method"])
    if "split_digest" in scores:
        digests = scores.groupby(["dataset", "method"])["split_digest"].agg(lambda s: s.dropna().unique().tolist())
        account = account.merge(digests.rename("split_digest").reset_index(), on=["dataset", "method"])
    else:
        account["split_digest"] = [[] for _ in range(len(account))]
    return account


def check_supervised_digest(account: pd.DataFrame, manifest: pd.DataFrame) -> None:
    """有监督方法必须声明并匹配同一版划分，防止在测试账号上训练。"""
    expected = dict(zip(manifest["dataset"], manifest["digest"]))
    sup = account[account["needs_labels"] == 1].drop_duplicates(["dataset", "method"])
    for _, row in sup.iterrows():
        declared = row["split_digest"]
        if len(declared) != 1 or declared[0] != expected.get(row["dataset"]):
            raise EvaluationError(
                f"有监督方法 {row['method']}（{row['dataset']}）未声明或声明了不同的 split_digest；"
                "请只用统一划分的训练集账号训练，并在分数文件中写入清单里的 digest"
            )


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------

def precision_at_k(labels: np.ndarray, scores: np.ndarray, ids: np.ndarray, k: int) -> float:
    """按分数降序、account_id 升序打破并列，取前 k 个中的正例比例。"""
    k = min(k, len(labels))
    order = np.lexsort((ids, -scores))[:k]
    return float(labels[order].mean()) if k else float("nan")


def bootstrap_auc_ci(labels: np.ndarray, score_matrix: np.ndarray, repeats: int, seed: int) -> np.ndarray:
    """分层、配对的 bootstrap：每次重抽同一批账号，所有方法共用，返回 (方法数, 2) 的 95% 区间。"""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    samples = np.empty((repeats, score_matrix.shape[1]))
    for b in range(repeats):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        y = labels[idx]
        for j in range(score_matrix.shape[1]):
            samples[b, j] = roc_auc_score(y, score_matrix[idx, j])
    return np.quantile(samples, [0.025, 0.975], axis=0).T


def evaluate(
    scores: pd.DataFrame,
    *,
    agg: Optional[str] = None,
    allow_missing: bool = False,
    bootstrap: int = 1000,
    seed: int = 42,
    split_loader=load_split,
    manifest: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    manifest = read_manifest() if manifest is None else manifest
    account = to_account_level(scores, agg)
    check_supervised_digest(account, manifest)

    rows: List[Dict[str, object]] = []
    for dataset, block in account.groupby("dataset", sort=False):
        split = split_loader(dataset)
        test = split[split["split"] == "test"][["account_id", "account_label"]]
        methods = list(dict.fromkeys(block["method"]))
        wide = test.copy()
        for method in methods:
            m = block[block["method"] == method][["account_id", "score"]].rename(columns={"score": method})
            extra = set(m["account_id"]) - set(split["account_id"])
            if extra:
                raise EvaluationError(f"{method}（{dataset}）有 {len(extra)} 个账号不在该数据集的账号表里")
            wide = wide.merge(m, on="account_id", how="left")
        coverage = wide[methods].notna().mean()
        if (coverage < 1).any() and not allow_missing:
            lacking = coverage[coverage < 1].round(4).to_dict()
            raise EvaluationError(f"{dataset} 的测试集账号没有全部打分（覆盖率 {lacking}）；如确需评估部分账号，请加 --allow-missing")

        complete = wide.dropna(subset=methods)
        labels = complete["account_label"].to_numpy(int)
        ids = complete["account_id"].to_numpy(str)
        matrix = complete[methods].to_numpy(float)
        ci = bootstrap_auc_ci(labels, matrix, bootstrap, seed) if bootstrap else np.full((len(methods), 2), np.nan)
        needs = block.drop_duplicates("method").set_index("method")["needs_labels"]
        for j, method in enumerate(methods):
            s = matrix[:, j]
            row = {
                "dataset": dataset,
                "method": method,
                "needs_labels": int(needs[method]),
                "n_test": int(len(test)),
                "n_evaluated": int(len(labels)),
                "positives": int(labels.sum()),
                "coverage": float(coverage[method]),
                "auc": float(roc_auc_score(labels, s)),
                "auc_lo": float(ci[j, 0]),
                "auc_hi": float(ci[j, 1]),
                "ap": float(average_precision_score(labels, s)),
                "positive_rate": float(labels.mean()),
            }
            for k in TOP_K:
                row[f"p_at_{k}"] = precision_at_k(labels, s, ids, k)
            rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(result: pd.DataFrame, agg: Optional[str], bootstrap: int, manifest: pd.DataFrame) -> str:
    lines = [
        "# 统一评估结果",
        "",
        "- 评估范围：统一划分的测试集账号（划分版本、摘要见 `results/eval_split_manifest.csv`）。",
        f"- 评论级分数的账号聚合方式：{agg or '无（输入即为账号级）'}。",
        f"- AUC 区间：分层、配对 bootstrap {bootstrap} 次，95% 百分位区间，条件于固定分数，不含重新训练的不确定性。",
        "- AP 的随机水平等于正例比例（表中“正例比例”列），P@K 按分数降序、账号 ID 升序打破并列。",
        "",
        "| 数据集 | 方法 | 需要标注 | 测试账号 | 正例 | 覆盖率 | AUC [95% CI] | AP | 正例比例 | P@50 | P@100 |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in result.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['method']} | {'是' if r['needs_labels'] else '否'} | {r['n_test']} | {r['positives']} "
            f"| {r['coverage']:.3f} | {r['auc']:.4f} [{r['auc_lo']:.4f}, {r['auc_hi']:.4f}] | {r['ap']:.4f} "
            f"| {r['positive_rate']:.4f} | {r['p_at_50']:.2f} | {r['p_at_100']:.2f} |"
        )
    lines += ["", "所用划分：", "", "| 数据集 | 摘要（前 16 位） | 测试账号 | 测试正例 |", "|---|---|---:|---:|"]
    for _, m in manifest[manifest["dataset"].isin(result["dataset"])].iterrows():
        lines.append(f"| {m['dataset']} | `{str(m['digest'])[:16]}` | {m['n_test']} | {m['n_test_positive']} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="在统一测试集上评估各方法的账号级分数")
    parser.add_argument("--scores", nargs="+", required=True, type=Path, help="一个或多个分数 CSV")
    parser.add_argument("--out", required=True, type=Path, help="输出路径前缀，生成 .csv 与 .md")
    parser.add_argument("--agg", choices=AGGREGATIONS, help="评论级分数聚合到账号级的方式")
    parser.add_argument("--allow-missing", action="store_true", help="允许部分测试账号无分数（结果表会标注覆盖率）")
    parser.add_argument("--bootstrap", type=int, default=1000, help="bootstrap 次数，0 表示不算区间")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    try:
        scores = read_scores(args.scores)
        manifest = read_manifest()
        result = evaluate(scores, agg=args.agg, allow_missing=args.allow_missing,
                          bootstrap=args.bootstrap, seed=args.seed, manifest=manifest)
    except (EvaluationError, SplitError) as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out.with_suffix(".csv"), index=False, lineterminator="\n")
    args.out.with_suffix(".md").write_text(to_markdown(result, args.agg, args.bootstrap, manifest), encoding="utf-8")
    print(f"已写出 {args.out.with_suffix('.csv')} 与 {args.out.with_suffix('.md')}，共 {len(result)} 行")
    return 0


if __name__ == "__main__":
    sys.exit(main())
