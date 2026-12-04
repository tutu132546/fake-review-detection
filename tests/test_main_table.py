"""总对比表汇总脚本的核对逻辑（只用仓库里已有的结果文件，不需要原始数据）。"""

import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "eval"))

import build_main_table as bmt  # noqa: E402

FILES = list(bmt.SOURCES.values()) + ["eval_split_manifest.csv", "paper_reported_fraudsquad.csv"]


def _copy_results(tmp_path: Path) -> Path:
    for f in FILES:
        dst = tmp_path / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "results" / f, dst)
    return tmp_path


def test_builds_full_table(tmp_path):
    long, md = bmt.build(_copy_results(tmp_path))
    # 6 个数据集 × 6 种方法（含评论数参照），文本基线缺 YelpChi
    assert len(long) == 6 * 6 - 1
    assert "表 5-1" in md and "不适用" in md
    assert not long.duplicated(["dataset", "method"]).any()


def test_rejects_review_count_mismatch(tmp_path):
    res = _copy_results(tmp_path)
    p = res / "eval_review_count.csv"
    df = pd.read_csv(p)
    df.loc[0, "auc"] += 0.01
    df.to_csv(p, index=False)
    with pytest.raises(SystemExit, match="评论数参照"):
        bmt.build(res)


def test_rejects_wrong_test_size(tmp_path):
    res = _copy_results(tmp_path)
    p = res / "eval_graph.csv"
    df = pd.read_csv(p)
    df.loc[0, "n_test"] -= 1
    df.to_csv(p, index=False)
    with pytest.raises(SystemExit, match="与清单"):
        bmt.build(res)
