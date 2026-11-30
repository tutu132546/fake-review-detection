"""统一的账号级训练/测试划分（E 组：评估与统筹）。

划分规则（所有方法共用，写入论文实验设置）：
  - 划分单位为账号，标签使用统一数据层的 ``account_label``（见 ``data.schema.ACCOUNT_LABEL_BASIS``）；
  - 按标签分层，每一类各取 30% 作为测试集，其余为训练集；
  - 某账号进入哪一侧只由 ``sha256("v1:42:" + account_id)`` 的排序决定，
    与行的顺序、运行环境和库版本无关，因此任何人在任何机器上重算都得到同一份划分；
  - 每个数据集独立划分。FraudSquad 三个版本共享同一批真实账号，同一账号在三个版本里的
    排序键相同，但各版本正例不同，分层配额分别计算。

划分文件写入被忽略的 ``data/processed/splits/``；仓库只提交 ``results/eval_split_manifest.csv``，
其中记录每个数据集的规模和划分摘要（digest），评估脚本据此确认大家用的是同一版划分。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.paths import PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR  # noqa: E402

SPLIT_VERSION = "v1"
SEED = 42
TEST_FRACTION = 0.30

#: 进入主对比表的数据集（论文口径）。合并视图与自建注入集不参与主表。
PAPER_DATASETS = (
    "yelpchi",
    "yelpnyc",
    "yelpzip",
    "fraudsquad_llama3",
    "fraudsquad_qwen2",
    "fraudsquad_qwen_dsr1",
)

SPLITS_DIR = PROCESSED_DIR / "splits"
MANIFEST_PATH = RESULTS_DIR / "eval_split_manifest.csv"
MANIFEST_COLUMNS = [
    "dataset", "split_version", "seed", "test_fraction",
    "n_accounts", "n_positive", "n_train", "n_test", "n_test_positive", "digest",
]


class SplitError(ValueError):
    """划分不存在、与清单不一致或输入不合规时抛出。"""


def _rank_key(account_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_VERSION}:{SEED}:{account_id}".encode("utf-8")).hexdigest()


def assign_split(accounts: pd.DataFrame, test_fraction: float = TEST_FRACTION) -> pd.DataFrame:
    """给每个账号分配 train/test。

    输入至少包含 ``account_id`` 与 ``account_label``（0/1）。返回按 account_id 排序的
    ``account_id, account_label, split`` 三列。每个标签类别内按排序键取前
    ``round(test_fraction * n)`` 个作为测试集。
    """
    missing = {"account_id", "account_label"} - set(accounts.columns)
    if missing:
        raise SplitError(f"账号表缺少列 {sorted(missing)}")
    df = accounts[["account_id", "account_label"]].copy()
    df["account_id"] = df["account_id"].astype(str)
    df["account_label"] = pd.to_numeric(df["account_label"], errors="raise").astype(int)
    if df["account_id"].duplicated().any():
        raise SplitError("账号表中 account_id 重复，无法按账号划分")
    if not set(df["account_label"].unique()) <= {0, 1}:
        raise SplitError("account_label 只能是 0 或 1")

    df["_key"] = df["account_id"].map(_rank_key)
    df["split"] = "train"
    for _, group in df.groupby("account_label"):
        ordered = group.sort_values(["_key", "account_id"])
        n_test = int(round(test_fraction * len(ordered)))
        df.loc[ordered.index[:n_test], "split"] = "test"
    return df.drop(columns="_key").sort_values("account_id").reset_index(drop=True)


def split_digest(split: pd.DataFrame) -> str:
    """划分摘要：按 account_id 排序后逐行拼接 id、标签、划分再取 sha256。"""
    ordered = split.sort_values("account_id")
    payload = "\n".join(
        f"{a}\t{int(l)}\t{s}" for a, l, s in zip(ordered["account_id"], ordered["account_label"], ordered["split"])
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def summarize(dataset: str, split: pd.DataFrame) -> Dict[str, object]:
    test = split["split"] == "test"
    return {
        "dataset": dataset,
        "split_version": SPLIT_VERSION,
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "n_accounts": int(len(split)),
        "n_positive": int(split["account_label"].sum()),
        "n_train": int((~test).sum()),
        "n_test": int(test.sum()),
        "n_test_positive": int(split.loc[test, "account_label"].sum()),
        "digest": split_digest(split),
    }


def read_manifest(path: Path = MANIFEST_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.read_csv(path, dtype={"dataset": str, "digest": str})


def _write_manifest(rows: Iterable[Dict[str, object]], path: Path = MANIFEST_PATH) -> pd.DataFrame:
    old = read_manifest(path)
    new = pd.DataFrame(list(rows), columns=MANIFEST_COLUMNS)
    kept = old[~old["dataset"].isin(new["dataset"])]
    merged = pd.concat([kept, new], ignore_index=True) if len(kept) else new
    order = {name: i for i, name in enumerate(PAPER_DATASETS)}
    merged = merged.sort_values("dataset", key=lambda s: s.map(lambda n: order.get(n, len(order)))).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False, lineterminator="\n")
    return merged


def make_split(dataset: str) -> Dict[str, object]:
    """读取统一数据层的账号表，生成并保存划分，返回清单行。"""
    from data import load_accounts  # 延迟导入：单测只用 assign_split，不需要真实数据

    split = assign_split(load_accounts(dataset))
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLITS_DIR / f"{dataset}.csv", index=False, lineterminator="\n")
    return summarize(dataset, split)


def load_split(dataset: str, *, verify: bool = True) -> pd.DataFrame:
    """读取某数据集的划分；``verify=True`` 时核对它与仓库清单中的摘要一致。"""
    path = SPLITS_DIR / f"{dataset}.csv"
    if not path.exists():
        raise SplitError(f"{dataset} 的划分不存在，请先运行 python src/eval/splits.py --dataset {dataset}")
    split = pd.read_csv(path, dtype={"account_id": str})
    if verify:
        manifest = read_manifest()
        row = manifest[manifest["dataset"] == dataset]
        if row.empty:
            raise SplitError(f"{dataset} 不在 {MANIFEST_PATH.relative_to(PROJECT_ROOT)} 中，划分尚未登记")
        if split_digest(split) != row["digest"].iloc[0]:
            raise SplitError(
                f"{dataset} 的本地划分与仓库清单不一致：可能账号表版本不同。"
                "请先同步 main、重建统一数据，再重新生成划分。"
            )
    return split


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="生成统一的账号级训练/测试划分")
    parser.add_argument("--dataset", nargs="*", help=f"默认为全部论文口径数据集：{', '.join(PAPER_DATASETS)}")
    parser.add_argument("--check", action="store_true", help="只核对本地划分与仓库清单是否一致，不写文件")
    args = parser.parse_args(argv)
    names = args.dataset or list(PAPER_DATASETS)

    if args.check:
        failed = 0
        for name in names:
            try:
                load_split(name)
                print(f"[一致] {name}")
            except SplitError as exc:
                failed += 1
                print(f"[不一致或缺失] {name}：{exc}")
        return 1 if failed else 0

    rows = []
    for name in names:
        try:
            rows.append(make_split(name))
            r = rows[-1]
            print(f"[完成] {name}：{r['n_accounts']} 个账号，测试集 {r['n_test']}（正例 {r['n_test_positive']}）")
        except FileNotFoundError as exc:
            print(f"[跳过] {name}：账号表不存在（{exc.__class__.__name__}），请先运行 build 与 accounts")
    if rows:
        _write_manifest(rows)
        print(f"清单已更新：{MANIFEST_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
