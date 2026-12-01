# -*- coding: utf-8 -*-
"""杨蔚艳 12.2 交付：6 个数据集上的「评论数参照基线」+ 单特征区分度附表。

为什么必须报这个基线（论文亮点三）：
  账号级特征里最容易"白捡"的就是评论数——注入式数据集里水军账号被加了评论，
  光看 n_reviews 排序就能拿到不低的 AUC。若不先报这个数，任何多特征模型的增益
  都无法证明"来自特征建模"而不是"来自样本被注入过"。

评估口径（与组长问题一一致）：
  1. 基线不需要训练：score = n_reviews（排序等价于 n_reviews_z），不做拟合；
  2. 主口径：按账号、按标签分层 70/30 划分，种子 42，只在 30% 测试账号上算 AUC；
     该划分规则与团队统一划分文件一致，划分文件入库后可直接替换本脚本的 split；
  3. 参考口径：全量账号 AUC（与现有无监督结果同口径，保留以便对比）；
  4. 方向：AUC<0.5 表示"水军评论更少"，检测器取反后等价于 1-AUC，
     因此同时给出 auc_effective = max(auc, 1-auc)。

用法：
  python src/models/review_count_baseline.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from config import PROCESSED_DIR, RESULTS_DIR
from features.dataset_config import FEATURE_LIST, get_spec

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

SEED = 42
TEST_SIZE = 0.30
N_BOOTSTRAP = 200
#: 论文表格顺序：真实平台三套在前，构造数据集三份在后
ORDER = ['yelpchi', 'yelpnyc', 'yelpzip',
         'fraudsquad_llama3', 'fraudsquad_qwen2', 'fraudsquad_qwen_dsr1']
READ_COLS = ['user_id', 'account_is_fake', 'is_injected', 'n_reviews'] + \
            [f'{c}_z' for c in FEATURE_LIST] + ['burstiness_missing']


def load_table(dataset_id: str) -> pd.DataFrame:
    spec = get_spec(dataset_id)
    if not spec.output_path.exists():
        raise FileNotFoundError(f"{dataset_id} 特征表不存在：{spec.output_path}；"
                                f"先跑 python src/features/build_all.py")
    df = pd.read_csv(spec.output_path, encoding='utf-8-sig', usecols=READ_COLS)
    return df[df['account_is_fake'].isin([0, 1])].reset_index(drop=True)


def stratified_split(df: pd.DataFrame):
    """按账号、按标签分层 70/30，种子 42（与团队统一划分同一规则）。"""
    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE, random_state=SEED,
        stratify=df['account_is_fake'].to_numpy())
    return df.iloc[idx_train], df.iloc[idx_test]


def bootstrap_auc(y: np.ndarray, score: np.ndarray, n_rep: int = N_BOOTSTRAP) -> tuple:
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_rep):
        pick = rng.integers(0, len(y), len(y))
        if len(np.unique(y[pick])) < 2:
            continue
        vals.append(roc_auc_score(y[pick], score[pick]))
    if not vals:
        return float('nan'), float('nan')
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def review_count_row(dataset_id: str, df: pd.DataFrame) -> dict:
    y_all = df['account_is_fake'].to_numpy()
    score_all = df['n_reviews'].astype(float).to_numpy()
    auc_all = float(roc_auc_score(y_all, score_all))

    _, test = stratified_split(df)
    y_te = test['account_is_fake'].to_numpy()
    s_te = test['n_reviews'].astype(float).to_numpy()
    auc_te = float(roc_auc_score(y_te, s_te))
    lo, hi = bootstrap_auc(y_te, s_te)

    # 排除自注入行后的同口径 AUC：YelpChi 的 300 个注入账号评论数被抬高，会污染基线读数
    native = test[test['is_injected'] == 0]
    if native['account_is_fake'].nunique() == 2:
        auc_te_native = float(roc_auc_score(native['account_is_fake'],
                                            native['n_reviews'].astype(float)))
    else:
        auc_te_native = float('nan')

    fake = df[df['account_is_fake'] == 1]
    real = df[df['account_is_fake'] == 0]
    return {
        'dataset': dataset_id,
        'accounts': int(len(df)),
        'fake_accounts': int(len(fake)),
        'fake_rate': round(float(len(fake) / len(df)), 6),
        'mean_n_reviews_fake': round(float(fake['n_reviews'].mean()), 4),
        'mean_n_reviews_real': round(float(real['n_reviews'].mean()), 4),
        'auc_all': round(auc_all, 4),
        'auc_test': round(auc_te, 4),
        'auc_test_excl_injected': round(auc_te_native, 4),
        'auc_test_ci_low': round(lo, 4),
        'auc_test_ci_high': round(hi, 4),
        'auc_effective': round(max(auc_te, 1 - auc_te), 4),
        'direction': 'fewer_reviews_for_fake' if auc_te < 0.5 else 'more_reviews_for_fake',
    }


def discrimination_rows(dataset_id: str, df: pd.DataFrame) -> list:
    """单特征 ROC-AUC（供第 4 章）：7 个 z 特征 + burstiness_missing，全量口径。"""
    y = df['account_is_fake'].to_numpy()
    out = []
    for col in [f'{c}_z' for c in FEATURE_LIST] + ['burstiness_missing']:
        s = df[col].astype(float).to_numpy()
        out.append({'dataset': dataset_id, 'feature': col,
                    'auc': round(float(roc_auc_score(y, s)), 4)})
    return out


def _md(baseline: pd.DataFrame, disc: pd.DataFrame) -> str:
    lines = [
        '# 评论数参照基线（6 个数据集）',
        '',
        '> 生成：`python src/models/review_count_baseline.py`；'
        f'划分 = 按账号按标签分层 70/30，种子 {SEED}；AUC 主口径 = 30% 测试账号。',
        '> 基线不做拟合：score = `n_reviews`（与 `n_reviews_z` 排序等价）。',
        '',
        '## 1. 主表',
        '',
        '| 数据集 | 账号 | 假账号 | 假账号占比 | 均值评论数(假/真) | AUC(全量) | AUC(测试) | 排除注入行 AUC(测试) | 95% CI | 方向 | 取反后 AUC |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|',
    ]
    for r in baseline.itertuples():
        excl = '—' if r.auc_test_excl_injected != r.auc_test_excl_injected else \
            f'{r.auc_test_excl_injected:.3f}'
        lines.append(
            f'| {r.dataset} | {r.accounts:,} | {r.fake_accounts:,} | {r.fake_rate:.2%} | '
            f'{r.mean_n_reviews_fake:.2f} / {r.mean_n_reviews_real:.2f} | {r.auc_all:.3f} | '
            f'{r.auc_test:.3f} | {excl} | [{r.auc_test_ci_low:.3f}, {r.auc_test_ci_high:.3f}] | '
            f'{r.direction} | {r.auc_effective:.3f} |')
    lines += [
        '',
        '## 2. 单特征区分度（全量账号；|AUC-0.5| 越大越有单点区分力）',
        '',
        '| 数据集 | ' + ' | '.join(f'{c}_z' for c in FEATURE_LIST) + ' | burstiness_missing |',
        '|---|' + '---:|' * (len(FEATURE_LIST) + 1),
    ]
    for ds, g in disc.groupby('dataset', sort=False):
        vals = {row.feature: row.auc for row in g.itertuples()}
        cells = [f"{vals.get(f'{c}_z', float('nan')):.3f}" for c in FEATURE_LIST]
        cells.append(f"{vals.get('burstiness_missing', float('nan')):.3f}")
        lines.append(f'| {ds} | ' + ' | '.join(cells) + ' |')
    lines += [
        '',
        '## 3. 读法',
        '',
        '- **FraudSquad 系列**：假账号是"被接管的真实账号 + 2 条生成评论"，评论数与活跃天数同时被抬高，'
        '所以 `n_reviews`/`active_days` 单列就有 0.81~0.82，属于**注入副作用**而非水军行为信号；'
        '任何模型在该数据集上的提升必须与其对比，不能当作"特征有效"的证据。',
        '- **YelpNYC / YelpZip**：水军账号平均评论数**更少**（AUC<0.5），取反后约 0.55~0.61，'
        '说明真实平台的过滤标签与"评论少"弱相关，但远不足以单独判别。',
        '- **YelpChi**：8,039 个假账号中只有 300 个是本项目注入的（评论数被抬到约 17.7），'
        '因此全量口径的 0.414 与"排除注入行"口径的 0.391 之间就是注入造成的抬升；'
        '论文里引用原生口径，注入口径只用于与实验 3 对照。',
        '',
        '## 4. 复现',
        '',
        '```powershell',
        'python src/features/build_all.py                    # 先重建 6 张特征表',
        'python src/models/review_count_baseline.py          # 再算基线',
        '```',
    ]
    return '\n'.join(lines) + '\n'


def main():
    rows, disc = [], []
    for ds in ORDER:
        logging.info(f'[{ds}] 读取特征表 ...')
        df = load_table(ds)
        rows.append(review_count_row(ds, df))
        disc.extend(discrimination_rows(ds, df))

    baseline = pd.DataFrame(rows)
    disc_df = pd.DataFrame(disc)
    baseline.to_csv(RESULTS_DIR / 'review_count_baseline.csv', index=False, encoding='utf-8-sig')
    (RESULTS_DIR / 'review_count_baseline.md').write_text(
        _md(baseline, disc_df), encoding='utf-8')
    payload = {'seed': SEED, 'test_size': TEST_SIZE, 'n_bootstrap': N_BOOTSTRAP,
               'baseline': rows, 'single_feature_auc': disc}
    (RESULTS_DIR / 'review_count_baseline.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    logging.info('已写出 results/review_count_baseline.{md,csv,json}')
    print(baseline.to_string(index=False))


if __name__ == '__main__':
    main()
