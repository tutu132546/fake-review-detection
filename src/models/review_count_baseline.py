# -*- coding: utf-8 -*-
"""账号「评论数」参照基线：只输出统一格式的分数文件，指标一律交给 src/eval 计算。

为什么必须报这个基线（论文亮点三）：
  账号级特征里最容易"白捡"的就是评论数——注入式数据集里水军账号被加了评论，
  光看 n_reviews 排序就能拿到不低的 AUC。若不先报这个数，任何多特征模型的增益
  都无法证明"来自特征建模"而不是"来自样本被注入过"。

口径（严格遵循 docs/evaluation_protocol.md）：
  - 划分：**不自己划**。测试账号一律取自 src/eval/splits.py 生成的统一划分
    （`data/processed/splits/<dataset>.csv`），并校验其结果与
    `results/eval_split_manifest.csv` 中的 digest 一致；
  - 分数：`score = n_reviews`（直接用评论数，与 C 组/E 组对齐，便于逐位复核）。
    该方向下 FraudSquad（注入抬高评论数）AUC≈0.81，Yelp 三套 AUC<0.5 表示
    "水军评论更少"，检测器取反后等价于 1-AUC，写进正文时必须注明方向；
  - 该基线不使用标签训练，`needs_labels = 0`，因此不需要 split_digest 列。

用法：
  python src/models/review_count_baseline.py
  python src/eval/evaluate.py --scores results/scores_review_count.csv --out results/eval_review_count
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from config import RESULTS_DIR
from eval.splits import PAPER_DATASETS, SplitError, load_split
from features.dataset_config import get_spec

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

METHOD = 'review_count'
SCORES_PATH = RESULTS_DIR / 'scores_review_count.csv'
REQUIRED_COLUMNS = ['dataset', 'method', 'account_id', 'score', 'needs_labels']


def score_table(dataset_id: str) -> pd.DataFrame:
    spec = get_spec(dataset_id)
    if not spec.output_path.exists():
        raise FileNotFoundError(f"{dataset_id} 特征表不存在：{spec.output_path}；"
                                f"先跑 python src/features/build_all.py")
    df = pd.read_csv(spec.output_path, encoding='utf-8-sig', usecols=['user_id', 'n_reviews'])
    split = load_split(dataset_id)          # verify=True：digest 与仓库清单不一致会直接抛错
    known = set(split['account_id'])
    missing = known - set(df['user_id'].astype(str))
    if missing:
        raise SplitError(f"{dataset_id} 有 {len(missing)} 个划分账号不在特征表里，"
                         f"说明特征表与统一划分不同源，先重建特征表")
    logging.info(f"[{dataset_id}] 账号 {len(df)}，测试账号 {int((split['split'] == 'test').sum())}")
    return pd.DataFrame({
        'dataset': dataset_id,
        'method': METHOD,
        'account_id': df['user_id'].astype(str),
        'score': df['n_reviews'].astype(float),    # 与 C 组/E 组口径一致：score = 评论数
        'needs_labels': 0,
    })


def main() -> int:
    frames = [score_table(ds) for ds in PAPER_DATASETS]
    scores = pd.concat(frames, ignore_index=True)
    assert list(scores.columns) == REQUIRED_COLUMNS
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(SCORES_PATH, index=False, lineterminator='\n')
    logging.info(f'已写出 {SCORES_PATH}（{len(scores)} 行，method={METHOD}）')
    print(scores.groupby('dataset').size().to_string())
    print(f'\n下一步：python src/eval/evaluate.py --scores {SCORES_PATH} --out results/eval_review_count')
    return 0


if __name__ == '__main__':
    sys.exit(main())
