# 特征表 QA：yelpnyc

- 数据版本：feature_version=1.0.0，built_at=2026-12-01T14:11:30+08:00，commit=31e54b4c62eef04889afec63369a9e6ee705b2b1
- 行数：160225；账号数：160225；标签分布：{'0': 131729, '1': 28496}；人群分布：{'native': 160225}
- 拟合人群：all_accounts；scaler：data/processed/features/scaler_yelpnyc.json
- 文本可用：1（评估时据此屏蔽文本方法）
- 标签编码检查：passed

## 缺失率

| 项 | 比例 |
|---|---:|
| n_reviews | 0.00% |
| active_days | 0.00% |
| daily_avg_reviews | 0.00% |
| max_daily_reviews | 0.00% |
| burstiness | 82.83% |
| rating_deviation | 0.00% |
| extreme_ratio | 0.00% |
| review_rating | 0.00% |

## 自检结果

| 检查 | 结果 |
|---|---|
| schema_violations | 0 |
| constraint_violations | 0 |
| nan_feature_cells | 0 |
| daily_avg_max_abs_diff | 0.0 |
| z_mean_max_abs | 0.0 |
| z_std_max_dev | 0.0 |
| degenerate_features | [] |
| rows | 160225 |

## 已知问题

- 无

## 数据来源（sha256 可追溯）

- `C:\Users\31039\Desktop\work\挖掘机\fake-review-detection\data\processed\unified\yelpnyc.parquet`（rows=359052, sha256=caf99a9c48dbc650a1316bb894b36529e2f84c7c870eee3cbe94775e57bb6e42）
