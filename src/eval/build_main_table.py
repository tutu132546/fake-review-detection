"""汇总各组统一评估结果，生成论文第 5 章的总对比表（E 组）。

输入（都由 ``src/eval/evaluate.py`` 在统一划分的测试账号上算出）：
  - ``results/c_dec3/team_evaluation.csv``：C 组 LOF、iForest、DBSCAN 与评论数参照（六个数据集）
  - ``results/eval_graph.csv``：D 组 Louvain 图方法
  - ``results/eval_text.csv``：D 组 TF-IDF 加逻辑回归文本基线（YelpChi 无文本，不适用）
  - ``results/eval_review_count.csv``：B 组评论数参照，用来和 C 组的同名结果互相核对
  - ``results/paper_reported_fraudsquad.csv``：FraudSquad 原论文报告值，仅作参照，不进入统一比较

汇总前做三项核对，任何一项不通过都直接报错，不生成表：
  1. 每行的测试账号数、测试正例数与 ``results/eval_split_manifest.csv`` 一致；
  2. 每行覆盖率为 1（全部测试账号都有分数）；
  3. 两组各自算出的评论数参照 AUC 相差不超过 1e-9。

用法::

    python src/eval/build_main_table.py            # 写出 results/main_comparison.csv 与 .md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

DATASETS = [
    ("yelpchi", "YelpChi"),
    ("yelpnyc", "YelpNYC"),
    ("yelpzip", "YelpZip"),
    ("fraudsquad_llama3", "FS-Llama3"),
    ("fraudsquad_qwen2", "FS-Qwen2"),
    ("fraudsquad_qwen_dsr1", "FS-Qwen-DSR1"),
]

# (结果文件中的方法名, 表中显示名, 类别, 来源组)
METHODS = [
    ("LOF", "LOF", "无监督·行为特征", "C"),
    ("iForest", "iForest", "无监督·行为特征", "C"),
    ("DBSCAN-core-distance", "DBSCAN（核心距离）", "无监督·行为特征", "C"),
    ("Louvain_Graph", "Louvain 图方法", "无监督·图结构", "D"),
    ("TF-IDF_LR", "TF-IDF + 逻辑回归", "有监督·文本", "D"),
    ("review_count", "账号评论数（参照）", "单特征参照", "B/C"),
]

SOURCES = {
    "C": "c_dec3/team_evaluation.csv",
    "graph": "eval_graph.csv",
    "text": "eval_text.csv",
    "B": "eval_review_count.csv",
}


def _load(results: Path) -> pd.DataFrame:
    frames = {k: pd.read_csv(results / v) for k, v in SOURCES.items()}
    for k, df in frames.items():
        df["source_file"] = SOURCES[k]

    # 核对 3：B 组与 C 组的评论数参照必须一致
    b = frames["B"].set_index("dataset")["auc"]
    c = frames["C"].query("method == 'review_count'").set_index("dataset")["auc"]
    common = b.index.intersection(c.index)
    if len(common) != len(DATASETS):
        raise SystemExit(f"评论数参照覆盖的数据集不全：B={sorted(b.index)}，C={sorted(c.index)}")
    diff = (b[common] - c[common]).abs()
    if (diff > 1e-9).any():
        raise SystemExit(f"B、C 两组的评论数参照 AUC 不一致：\n{diff[diff > 1e-9]}")

    # 评论数参照只保留一份（用 B 组文件）
    frames["C"] = frames["C"].query("method != 'review_count'")
    long = pd.concat(frames.values(), ignore_index=True)

    # 核对 1、2：测试集规模与清单一致，覆盖率为 1
    man = pd.read_csv(results / "eval_split_manifest.csv").set_index("dataset")
    for _, r in long.iterrows():
        m = man.loc[r["dataset"]]
        if (r["n_test"], r["positives"]) != (m["n_test"], m["n_test_positive"]):
            raise SystemExit(
                f"{r['dataset']} / {r['method']}：测试集 {r['n_test']}（正例 {r['positives']}）"
                f"与清单 {m['n_test']}（正例 {m['n_test_positive']}）不一致"
            )
        if abs(r["coverage"] - 1.0) > 1e-12:
            raise SystemExit(f"{r['dataset']} / {r['method']}：覆盖率 {r['coverage']} 不为 1")

    known = {m[0] for m in METHODS}
    extra = set(long["method"]) - known
    if extra:
        raise SystemExit(f"出现未登记的方法：{sorted(extra)}，请先在 METHODS 中登记")
    if long.duplicated(["dataset", "method"]).any():
        raise SystemExit("同一数据集、同一方法出现多行结果")
    return long


def _fmt_auc(r) -> str:
    return f"{r['auc']:.3f} [{r['auc_lo']:.3f}, {r['auc_hi']:.3f}]"


def _wide(long: pd.DataFrame, cell) -> str:
    head = "| 方法 | 类别 | " + " | ".join(d[1] for d in DATASETS) + " |"
    sep = "|---|---|" + "---:|" * len(DATASETS)
    lines = [head, sep]
    idx = long.set_index(["method", "dataset"])
    for key, name, cat, _ in METHODS:
        cells = []
        for ds, _ in DATASETS:
            cells.append(cell(idx.loc[(key, ds)]) if (key, ds) in idx.index else "不适用")
        lines.append(f"| {name} | {cat} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _best_unsup(long: pd.DataFrame) -> dict:
    unsup = long[long["method"].isin(["LOF", "iForest", "DBSCAN-core-distance", "Louvain_Graph"])]
    return unsup.loc[unsup.groupby("dataset")["auc"].idxmax()].set_index("dataset")["auc"].to_dict()


def build(results: Path) -> tuple[pd.DataFrame, str]:
    long = _load(results)
    order = {m[0]: i for i, m in enumerate(METHODS)}
    dorder = {d[0]: i for i, d in enumerate(DATASETS)}
    long = long.assign(_m=long["method"].map(order), _d=long["dataset"].map(dorder))
    long = long.sort_values(["_m", "_d"]).drop(columns=["_m", "_d"]).reset_index(drop=True)

    man = pd.read_csv(results / "eval_split_manifest.csv").set_index("dataset")
    paper = pd.read_csv(results / "paper_reported_fraudsquad.csv").set_index("dataset")
    best = _best_unsup(long)
    rc = long.query("method == 'review_count'").set_index("dataset")["auc"]

    split_rows = "\n".join(
        f"| {name} | {int(man.loc[ds, 'n_test']):,} | {int(man.loc[ds, 'n_test_positive']):,} | "
        f"{man.loc[ds, 'n_test_positive'] / man.loc[ds, 'n_test']:.3f} | `{man.loc[ds, 'digest'][:16]}` |"
        for ds, name in DATASETS
    )
    paper_rows = "\n".join(
        f"| {name} | {paper.loc[ds, 'auc_pct'] / 100:.4f} | {paper.loc[ds, 'precision_pct'] / 100:.4f} | "
        f"{paper.loc[ds, 'recall_pct'] / 100:.4f} |"
        for ds, name in DATASETS if ds in paper.index
    )
    gap_rows = "\n".join(
        f"| {name} | {best[ds]:.3f} | {rc[ds]:.3f} | {best[ds] - rc[ds]:+.3f} | {1 - rc[ds]:.3f} |"
        for ds, name in DATASETS
    )

    md = f"""# 总对比表（第 5 章）

> 由 `python src/eval/build_main_table.py` 生成，不要手改。数据来源：
> C 组 `results/c_dec3/team_evaluation.csv`，D 组 `results/eval_graph.csv`、`results/eval_text.csv`，
> B 组 `results/eval_review_count.csv`（与 C 组同名结果逐位核对一致，表中只列一次）。

## 评估口径

- 所有数字都在**同一批测试账号**上计算（账号级、按标签分层、30% 测试，划分见下表）。
- 无监督方法在全体账号上拟合、不用标签，只取测试账号的分数计分；有监督的文本基线只用训练账号训练。
- 评论级分数按账号取最大值聚合；全部方法测试账号覆盖率均为 100%。
- AUC 区间：固定分数下分层配对 bootstrap 1,000 次的 95% 百分位区间，不含重新训练的不确定性。
- YelpChi 只有元数据、没有评论文本，文本基线标"不适用"。

| 数据集 | 测试账号 | 测试正例 | 正例比例 | 划分摘要（前 16 位） |
|---|---:|---:|---:|---|
{split_rows}

## 表 5-1　AUC [95% 区间]

{_wide(long, _fmt_auc)}

## 表 5-2　平均精度 AP（随机水平等于正例比例）

{_wide(long, lambda r: f"{r['ap']:.3f}")}

## 表 5-3　P@100（分数最高的 100 个测试账号中真水军的比例）

{_wide(long, lambda r: f"{r['p_at_100']:.2f}")}

## 表 5-4　无监督方法与"账号评论数"参照的差距

最好的无监督方法指 LOF、iForest、DBSCAN、Louvain 图方法中 AUC 最高的一个。
"反向评论数"即把评论数取负作为分数（评论越少越可疑），AUC 等于 1 减去评论数参照。

| 数据集 | 最好的无监督方法 AUC | 评论数参照 AUC | 差值 | 反向评论数 AUC |
|---|---:|---:|---:|---:|
{gap_rows}

## 参照：FraudSquad 原论文报告值（未复现，不可直接比较）

原文（arXiv 2510.01801，表 4）把每条**评论**当作图节点做有监督分类，训练、验证、测试为 1%、9%、90%；
本项目是**账号级**统一划分。两者的评估单位、划分和标注比例都不同，下列数字只说明原方法在其自身口径下的水平。
复现原代码时遇到 DGL 等依赖版本冲突，未能在本地运行。

| 数据集 | AUC | 精确率 | 召回率 |
|---|---:|---:|---:|
{paper_rows}

## 读表要点

1. **FraudSquad 上，"只看评论数"就有 0.81 左右的 AUC**，高于全部四种无监督方法（0.55 到 0.67）。
   原因是数据集构造：被接管账号按活跃度抽取，且每个账号额外多出约 2 条评论。
   因此在 FraudSquad 上报告任何方法时都必须同时给出这个参照。
2. **三套 Yelp 上，四种无监督方法的 AUC 都在 0.41 到 0.50 之间，没有一种明显超过随机水平**；
   评论数参照只有 0.38 到 0.39。Yelp 过滤器标出的水军多是评论很少的账号，把评论数反过来用，
   AUC 约 0.61 到 0.62，比任何一种无监督方法都高。这提示这些检测器给出的"异常"在很大程度上与活跃度相关，
   而活跃度在 Yelp 上与标签方向相反（AP 方面，LOF 等在部分数据集上略高于正例比例，排序整体仍接近随机）。
3. **文本基线在 FraudSquad 上几乎满分（AUC 0.9999 到 1.0000，表中四舍五入显示为 1.000），在 YelpNYC、YelpZip 上只有 0.63、0.65**：
   大模型生成的评论在用词上很容易被区分，真人写的水军评论则不然。
4. 图方法（Louvain）在 FraudSquad 上约 0.62，在 Yelp 上约 0.45 到 0.47，与行为特征方法处在同一水平，
   没有带来额外的区分能力。
"""
    return long, md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=RESULTS / "main_comparison")
    args = ap.parse_args(argv)
    long, md = build(args.results)
    cols = ["dataset", "method", "needs_labels", "n_test", "positives", "coverage",
            "auc", "auc_lo", "auc_hi", "ap", "positive_rate", "p_at_50", "p_at_100", "source_file"]
    long[cols].to_csv(args.out.with_suffix(".csv"), index=False)
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(f"已写出 {args.out.with_suffix('.csv')} 与 {args.out.with_suffix('.md')}，共 {len(long)} 行")
    return 0


if __name__ == "__main__":
    sys.exit(main())
