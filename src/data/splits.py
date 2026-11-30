"""账号级不相交的 train / val / test 划分。

为什么按账号划分、而不是按评论随机划分
----------------------------------------
虚假评论检测里最容易被高估的一步，是让同一个账号的评论同时出现在训练集和测试集。
水军的"身份"信息大量藏在账号自身的统计量里（历史评分、发评节奏、商家重合度），
一旦同号跨集，模型只需认出"这是那个号"就能答对，指标会显著虚高。
本项目把"评估要公平"作为亮点之一，因此主协议采用 **按账号分组划分**：
一个账号的全部评论只会出现在一个集合里。

代价要写明：测试集是"没见过的账号"，比按评论随机划分更难，指标不能与文献里
随机划分的结果直接横比；这一点会写进划分清单和论文第 3 章。

划分口径
--------
* 单位：账号（`user_id`）。同一账号的全部评论跟随该账号进入同一集合。
* 比例：60% / 20% / 20%（按账号数，不是按评论数）。
* 分层：按账号标签 `account_label` 分层，保证三集的水军账号比例一致。
* 随机源：固定种子（默认 42），按标签分层后各自洗牌；同一份数据重跑结果逐字节一致。
* 结果：账号级 + 评论级两份映射，另有内容摘要（digest）供队友核对。

注意：按账号分层只能保证**账号数**比例，评论数比例会因"水军账号平均发评更多"而偏移。
偏移量在清单里如实列出，不做二次校正——按评论数强行配平会破坏分层与可解释性。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .schema import SchemaError

SPLIT_NAMES: Tuple[str, str, str] = ("train", "val", "test")
DEFAULT_RATIOS: Tuple[float, float, float] = (0.6, 0.2, 0.2)
DEFAULT_SEED = 42


@dataclass(frozen=True)
class SplitResult:
    """一次划分的产物与自检结果。"""

    dataset: str
    seed: int
    ratios: Tuple[float, float, float]
    accounts: pd.DataFrame          # dataset, account_id, account_label, split
    reviews: pd.DataFrame           # dataset, review_id, user_id, split
    stats: Dict[str, object]
    checks: Dict[str, object]
    account_digest: str
    review_digest: str


def _allocate(n: int, ratios: Sequence[float]) -> List[int]:
    """把 n 个账号按比例分成三份，用最大余数法保证总数不丢不重。

    当 n >= 3 时强制每份至少 1 个账号，避免小数据集出现空集导致后续评估报错。
    """
    if n <= 0:
        return [0, 0, 0]
    raw = [n * r for r in ratios]
    base = [int(np.floor(x)) for x in raw]
    remainder = n - sum(base)
    order = sorted(range(3), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:remainder]:
        base[i] += 1

    if n >= 3:
        for i in range(3):
            if base[i] == 0:
                # 从当前最大的一份挪一个过来；最大份至少 2 个才挪得动
                donor = max(range(3), key=lambda j: base[j])
                if base[donor] > 1:
                    base[donor] -= 1
                    base[i] += 1
    return base


def assign_account_splits(
    accounts: pd.DataFrame,
    *,
    ratios: Sequence[float] = DEFAULT_RATIOS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """按账号标签分层，把账号分到 train / val / test。

    输入需含 `account_id` 与 `account_label`；输出为
    `account_id / account_label / split`，行序按 (account_label, account_id) 固定。
    """
    if len(ratios) != 3:
        raise ValueError(f"ratios 必须是三个数，当前 {ratios}")
    if any(r <= 0 for r in ratios):
        raise ValueError(f"ratios 必须为正，当前 {ratios}")
    total = float(sum(ratios))
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"ratios 之和必须为 1，当前 {total}")
    for col in ("account_id", "account_label"):
        if col not in accounts.columns:
            raise SchemaError(f"账号表缺少列 {col}")

    df = accounts[["account_id", "account_label"]].copy()
    df["account_id"] = df["account_id"].astype(str)
    df["account_label"] = df["account_label"].astype("int8")
    if df["account_id"].duplicated().any():
        raise SchemaError("账号表存在重复 account_id，无法划分")
    df["split"] = ""

    for label in (0, 1):
        subset = df[df["account_label"] == label].sort_values("account_id", kind="mergesort")
        n = len(subset)
        if n == 0:
            continue
        counts = _allocate(n, ratios)
        rng = np.random.RandomState(seed + label * 100003)
        order = rng.permutation(n)
        idx = subset.index.to_numpy()
        cursor = 0
        for name, k in zip(SPLIT_NAMES, counts):
            chosen = idx[order[cursor:cursor + k]]
            df.loc[chosen, "split"] = name
            cursor += k

    if (df["split"] == "").any():
        raise SchemaError(f"有 {int((df['split'] == '').sum())} 个账号未分到任何集合")
    return df.sort_values(["account_label", "account_id"], kind="mergesort").reset_index(drop=True)


def apply_review_splits(reviews: pd.DataFrame, account_splits: pd.DataFrame) -> pd.DataFrame:
    """把账号级划分广播到评论级；每个评论严格继承其作者的集合。"""
    need = {"review_id", "user_id"}
    missing = need - set(reviews.columns)
    if missing:
        raise SchemaError(f"评论表缺少列 {sorted(missing)}")
    mapping = account_splits.set_index("account_id")["split"]
    out = reviews[["review_id", "user_id"]].copy()
    out["split"] = out["user_id"].astype(str).map(mapping)
    unassigned = int(out["split"].isna().sum())
    if unassigned:
        raise SchemaError(
            f"有 {unassigned} 条评论的作者不在账号表里——账号表与评论表不同源，拒绝生成划分"
        )
    return out


def _digest(rows: Iterable[Tuple[str, str, str]]) -> str:
    """对 (id, split) 排序后取内容摘要。

    用内容摘要而不是文件哈希：parquet 的字节会随 pyarrow 版本变化，
    但只要划分结果相同，摘要就相同，队友可以用它核对"我们拿到的是同一份划分"。
    """
    h = hashlib.sha256()
    for key, split in sorted(rows):
        h.update(f"{key}\t{split}\n".encode("utf-8"))
    return h.hexdigest()


def split_dataset(
    dataset: str,
    reviews: pd.DataFrame,
    accounts: pd.DataFrame,
    *,
    ratios: Sequence[float] = DEFAULT_RATIOS,
    seed: int = DEFAULT_SEED,
    min_accounts: int = 10,
) -> SplitResult:
    """对单个数据集执行划分并做完整性自检。

    `reviews` 只需含 `review_id / user_id / item_id / date / label`；
    `accounts` 只需含 `account_id / account_label`。
    """
    if len(accounts) < min_accounts:
        raise SchemaError(f"{dataset} 只有 {len(accounts)} 个账号，少于 {min_accounts}，不做划分")

    account_splits = assign_account_splits(accounts, ratios=ratios, seed=seed)
    review_splits = apply_review_splits(reviews, account_splits)

    merged = reviews[["review_id", "user_id", "item_id", "date", "label"]].merge(
        review_splits, on=["review_id", "user_id"], how="left", validate="one_to_one"
    )
    if merged["split"].isna().any():
        raise SchemaError(f"{dataset} 有评论未分到集合")

    checks = _check(merged, account_splits, dataset)
    stats = _stats(merged, account_splits)

    account_rows = [(r.account_id, r.split) for r in account_splits.itertuples(index=False)]
    review_rows = [(r.review_id, r.split) for r in review_splits.itertuples(index=False)]

    out_accounts = account_splits.copy()
    out_accounts.insert(0, "dataset", dataset)
    out_reviews = review_splits.copy()
    out_reviews.insert(0, "dataset", dataset)

    return SplitResult(
        dataset=dataset,
        seed=seed,
        ratios=tuple(float(r) for r in ratios),
        accounts=out_accounts,
        reviews=out_reviews,
        stats=stats,
        checks=checks,
        account_digest=_digest(account_rows),
        review_digest=_digest(review_rows),
    )


def _check(merged: pd.DataFrame, account_splits: pd.DataFrame, dataset: str) -> Dict[str, object]:
    """划分的硬约束：评论全覆盖、账号不跨集、三集非空、比例偏差可接受。"""
    account_sets = {
        name: set(account_splits.loc[account_splits["split"] == name, "account_id"])
        for name in SPLIT_NAMES
    }
    overlaps = {
        f"{a}&{b}": len(account_sets[a] & account_sets[b])
        for i, a in enumerate(SPLIT_NAMES)
        for b in SPLIT_NAMES[i + 1:]
    }
    row_counts = merged["split"].value_counts().to_dict()
    total = len(merged)

    problems: List[str] = []
    if total != len(merged["review_id"].unique()):
        problems.append("review_id 在划分后出现重复")
    if int(merged["split"].isna().sum()) != 0:
        problems.append("存在未分配评论")
    if any(v != 0 for v in overlaps.values()):
        problems.append(f"账号跨集：{overlaps}")
    if any(row_counts.get(n, 0) == 0 for n in SPLIT_NAMES):
        problems.append(f"存在空集合：{row_counts}")
    if problems:
        raise SchemaError(f"{dataset} 划分自检失败：" + "；".join(problems))

    acc_total = len(account_splits)
    acc_share = {
        n: round(len(account_sets[n]) / acc_total, 6) for n in SPLIT_NAMES
    }
    return {
        "reviews_total": int(total),
        "reviews_per_split": {n: int(row_counts.get(n, 0)) for n in SPLIT_NAMES},
        "accounts_total": int(acc_total),
        "accounts_per_split": {n: len(account_sets[n]) for n in SPLIT_NAMES},
        "account_share": acc_share,
        "account_overlap": overlaps,
        "review_id_duplicated": int(merged["review_id"].duplicated().sum()),
        "unassigned": int(merged["split"].isna().sum()),
        "ok": True,
    }


def _stats(merged: pd.DataFrame, account_splits: pd.DataFrame) -> Dict[str, object]:
    """每个集合的规模、标签分布、时间跨度与商家覆盖，写进清单和论文表格。"""
    rows: Dict[str, dict] = {}
    total_rows = len(merged)
    total_acc = len(account_splits)
    for name in SPLIT_NAMES:
        part = merged[merged["split"] == name]
        acc_part = account_splits[account_splits["split"] == name]
        fake = int((part["label"] == 1).sum())
        rows[name] = {
            "accounts": int(len(acc_part)),
            "accounts_share": round(len(acc_part) / max(total_acc, 1), 6),
            "positive_accounts": int((acc_part["account_label"] == 1).sum()),
            "positive_account_ratio": round(
                float((acc_part["account_label"] == 1).mean()) if len(acc_part) else 0.0, 6
            ),
            "reviews": int(len(part)),
            "reviews_share": round(len(part) / max(total_rows, 1), 6),
            "fake_reviews": fake,
            "fake_ratio": round(fake / max(len(part), 1), 6),
            "items": int(part["item_id"].nunique()),
            "date_min": str(pd.to_datetime(part["date"]).min().date()) if len(part) else "",
            "date_max": str(pd.to_datetime(part["date"]).max().date()) if len(part) else "",
        }
    overlap_items = len(
        set(merged.loc[merged["split"] == "train", "item_id"])
        & set(merged.loc[merged["split"] == "test", "item_id"])
    )
    all_items = merged["item_id"].nunique()
    return {
        "by_split": rows,
        "train_test_item_overlap": int(overlap_items),
        "train_test_item_overlap_ratio": round(overlap_items / max(all_items, 1), 6),
    }


# --------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------

def save_splits(result: SplitResult, out_dir: Path) -> Dict[str, str]:
    """写出 `{dataset}_accounts.parquet` 与 `{dataset}_reviews.parquet`，返回相对路径。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    acc_path = out_dir / f"{result.dataset}_accounts.parquet"
    rev_path = out_dir / f"{result.dataset}_reviews.parquet"
    result.accounts.to_parquet(acc_path, index=False, compression="zstd")
    result.reviews.to_parquet(rev_path, index=False, compression="zstd")
    return {"accounts": str(acc_path), "reviews": str(rev_path)}


def load_split(dataset: str, level: str = "review", split_dir: Optional[Path] = None) -> pd.DataFrame:
    """读取划分映射。`level` 取 `review` 或 `account`。"""
    from .paths import SPLITS_DIR

    if level not in ("review", "account"):
        raise ValueError(f"level 只能是 'review' 或 'account'，当前 {level!r}")
    base = split_dir or SPLITS_DIR
    path = base / f"{dataset}_{'reviews' if level == 'review' else 'accounts'}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"划分文件不存在：{path}\n请先运行 `python src/build_unified_data.py split --dataset {dataset}`"
        )
    return pd.read_parquet(path)


def load_manifest(split_dir: Optional[Path] = None) -> dict:
    from .paths import SPLITS_DIR

    path = (split_dir or SPLITS_DIR) / "split_manifest.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
