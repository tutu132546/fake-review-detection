# 特征表 QA：yelpchi

- 数据版本：feature_version=1.0.0，built_at=2026-12-02T15:54:37+08:00，commit=02119e40f07f035d58ef53819291624959704a94
- 行数：38063；账号数：38063；标签分布：{'0': 30324, '1': 7739}；人群分布：{'native': 38063}
- 拟合人群：all_accounts；scaler：data/processed/features/scaler_yelpchi.json
- 文本可用：0（评估时据此屏蔽文本方法）
- 标签编码检查：passed

## 缺失率

| 项 | 比例 |
|---|---:|
| n_reviews | 0.00% |
| active_days | 0.00% |
| daily_avg_reviews | 0.00% |
| max_daily_reviews | 0.00% |
| burstiness | 86.48% |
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
| rows | 38063 |

## 已知问题

- 无

## 数据来源（sha256 可追溯）

- `C:\Users\31039\Desktop\work\挖掘机\fake-review-detection\data\processed\unified\yelpchi.parquet`（rows=67395, sha256=1fd3013e100de266476beaf48779c84f193aa815a2a38ae19cdc0039198462ef）
