# 第 4 章 数据基础与账号级特征工程

> 本章对应任务：杨蔚艳（#12 数据集特征补齐 + 6 数据集评论数参照基线）。
> 所有数字均由仓库内脚本可复现，且指标一律由统一评估脚本计算：
> `python src/features/build_all.py` → `python src/models/review_count_baseline.py`
> → `python src/eval/evaluate.py --scores results/scores_review_count.csv --out results/eval_review_count`。
> 口径约定见 `docs/feature_contract.md` 与 `docs/evaluation_protocol.md`。

## 4.1 数据集与可用性

本项目共使用 6 个账号级数据集：3 个真实平台过滤标签数据集（YelpChi、YelpNYC、YelpZip），
3 个构造数据集（FraudSquad 的三份大模型生成集，共用同一真实基线）。FraudSquad 另有合并视图
`fraudsquad_amazon`（94,242 条），仅用于整体描述，**不单独进入 6 数据集对比表**，以免与三份生成集重复计数。

**表 4-1 数据集规模与标签**（统一层 manifest，`data/processed/unified/manifest.json`）

| 数据集 | 评论数 | 账号数 | 商户数 | 假评比例（评论级） | 假账号数（账号级） | 文本 | burstiness 缺失率 |
|---|---:|---:|---:|---:|---:|---|---:|
| YelpChi | 67,395 | 38,063 | 201 | 13.23% | 7,739（20.33%） | 无 | 86.48% |
| YelpNYC | 359,052 | 160,225 | 923 | 10.27% | 28,496（17.79%） | 有 | 82.83% |
| YelpZip | 608,458 | 260,239 | 5,044 | 13.22% | 62,214（23.91%） | 有 | 82.21% |
| FraudSquad-Llama3 | 89,247 | 8,092 | 7,617 | 2.79% | 1,250（15.45%） | 有 | 2.14% |
| FraudSquad-Qwen2 | 89,253 | 8,092 | 7,617 | 2.80% | 1,250（15.45%） | 有 | 2.14% |
| FraudSquad-Qwen-DSR1 | 89,258 | 8,092 | 7,617 | 2.80% | 1,250（15.45%） | 有 | 2.20% |

四点说明：

1. **YelpChi 主表用原生版**（`data/processed/unified/yelpchi.parquet`，7,739 个假账号），
   与 `results/eval_split_manifest.csv` 的账号数与正例数逐位一致。本项目自建的 300 个注入账号
   （+2,791 条注入评论）**不进入主表**，单独构建为 `yelpchi_injected`（8,039 假账号/300 注入），
   只供实验 3 做"注入前后"对照——那 300 个账号原本是真实正常账号，注入后不能当作平台的假账号标签。
2. **评论级与账号级比例不可混用。** 三份生成集的评论级假评率只有约 2.8%，但账号级假账号占 15.45%——
   因为每个被接管的真实账号只被追加约 2 条生成评论。论文中凡引用"假评比例"必须注明层级。
3. **YelpNYC 的 10.27% 低于另两套（13.23% / 13.22%），不是抄错**：这是官方页各自公布的数值，
   本项目实测 10.2729% 与之吻合；账号级 17.79% 亦与官方公布的 17.79% 一致。
4. **YelpChi 无文本**（`text_available=0`），任何文本方法在该数据集上必须屏蔽，不得用其他数据集文本替代。
   文本版需向作者邮件申请，属已知缺口。

## 4.2 账号级行为特征定义

7 个行为特征全部由**评论级字段（`user_id, item_id, rating, date`）**计算，计算函数在入口处断言
输入不含 `label / label_source / is_injected / cohort / dataset` 等评估列，从代码层面禁止标签泄漏。

| 特征 | 定义 | 说明 |
|---|---|---|
| `n_reviews` | 账号评论总数 | 活跃度总量 |
| `active_days` | 首末评论的**自然日**跨度（含首末两天，单条为 1） | 用自然日归一后再相减，避免秒级时间戳的"地板跨度"破坏恒等式 |
| `daily_avg_reviews` | `n_reviews / active_days` | 日均强度，**不是**逐日均值的平均 |
| `max_daily_reviews` | 同一自然日的最大评论数 | 单日爆发 |
| `burstiness` | 相邻评论间隔的变异系数 `std(gaps) / mean(gaps)` | 评论数 < 3 或全部同日 → 缺失；单位秒、结果无量纲 |
| `rating_deviation` | 账号各条评分相对**该商品全量均分**的偏差的平均 | 商品均分用全量评论（含假评污染），manifest 已登记 |
| `extreme_ratio` | 账号评论中 1 星或 5 星的占比 | 极端评分倾向 |
| `burstiness_missing` | `burstiness` 是否缺失的 0/1 标记 | **是缺失标记，不是特征值**；模型输入必含 |

恒等式自检：`n_reviews ≤ active_days × max_daily_reviews`，7 张表 0 违例（含注入版）；
`daily_avg_reviews` 与 `n_reviews / active_days` 的最大绝对差为 0。

## 4.3 预处理：逐数据集标准化与缺失处理

**（1）逐数据集独立标准化。** 每个数据集单独 `fit` 均值/方差，禁止跨数据集联合 `fit`——
不同平台的评论频率与本项目构造的注入样本不可共用尺度。拟合人群为"全体账号减去本项目注入行"
（主表 YelpChi 无注入行，即全体 38,063 个账号），因此 scaler 不吸收注入样本的分布偏移。
标准化后拟合人群上 `|mean| ≤ 1e-6`、`|std−1| ≤ 1e-6`，6 张主表全部通过。

**（2）burstiness 缺失与填充。** 真实平台数据中 82%~86% 的账号评论数不足 3 条，`burstiness`
天然无法计算。处理方式是：先保留 `burstiness_missing=1`，再用**该数据集拟合人群的观测中位数**
填充原值，使下游模型不必处理 NaN。必须强调：填充值本身没有行为含义，真正携带信息的是缺失标记；
故 4.4 节单独报告 `burstiness_missing` 的区分度。若后续实验只使用 7 个连续特征，等于默认
"缺 burstiness 的账号 burstiness 取中位数"，这一假设需在局限性中声明。

**（3）列约定。** 7 张表列名与顺序完全一致（22 列：8 标识/标签列 + 7 原始 + 7 个 `_z`），
模型输入白名单固定为 7 个 `_z` + `burstiness_missing` 共 8 列，新增特征必须改
`dataset_config.FEATURE_LIST` 并重跑全部数据集，不允许在建模脚本里临时拼列。

## 4.4 特征质量：单特征区分度

**表 4-2 单特征 ROC-AUC（全量账号，`account_is_fake` 为正类）**

| 数据集 | n_reviews | active_days | daily_avg | max_daily | burstiness | rating_dev | extreme_ratio | burstiness_missing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YelpChi | 0.387 | 0.392 | 0.597 | 0.471 | 0.503 | 0.500 | 0.572 | 0.568 |
| YelpNYC | 0.392 | 0.390 | 0.604 | 0.466 | 0.502 | 0.493 | 0.541 | 0.573 |
| YelpZip | 0.386 | 0.382 | 0.613 | 0.463 | 0.497 | 0.501 | 0.565 | 0.579 |
| FraudSquad-Llama3 | 0.806 | 0.817 | 0.386 | 0.580 | 0.692 | 0.611 | 0.518 | 0.487 |
| FraudSquad-Qwen2 | 0.806 | 0.819 | 0.383 | 0.580 | 0.695 | 0.611 | 0.518 | 0.487 |
| FraudSquad-Qwen-DSR1 | 0.811 | 0.824 | 0.378 | 0.580 | 0.700 | 0.613 | 0.522 | 0.487 |

读法：真实平台三套的最强单特征是 `daily_avg_reviews`（0.60~0.61），且水军方向是"评论更少、
日更更稀"，其余特征接近 0.5；构造数据集上 `n_reviews / active_days` 达 0.81~0.82，但这是
"每个被接管账号 +2 条评论"的构造副作用，不能作为水军行为证据。两类数据集的单特征强弱方向
相反，这是本课题必须统一评估口径的直接原因。

## 4.5 评论数参照基线（6 个数据集）

只用 `n_reviews` 一列作为分数（`score = n_reviews`，不做任何拟合），在**统一划分的测试账号**上
由 `src/eval/evaluate.py` 计算。之所以必须报告这个"笨基线"：它是判断多特征模型增益是否
真实的最低门槛。

**表 4-3 评论数参照基线**（`results/eval_review_count.md`；划分版本与摘要见 `results/eval_split_manifest.csv`）

| 数据集 | 测试账号 | 正例 | AUC [95% CI] | AP | P@50 | P@100 | 方向 |
|---|---:|---:|---|---:|---:|---:|---|
| YelpChi | 11,419 | 2,322 | 0.3818 [0.3745, 0.3893] | 0.1878 | 0.00 | 0.01 | 假账号更少 |
| YelpNYC | 48,068 | 8,549 | 0.3891 [0.3848, 0.3939] | 0.1605 | 0.00 | 0.03 | 假账号更少 |
| YelpZip | 78,072 | 18,664 | 0.3851 [0.3820, 0.3882] | 0.2147 | 0.06 | 0.03 | 假账号更少 |
| FraudSquad-Llama3 | 2,428 | 375 | 0.8056 [0.7850, 0.8252] | 0.4325 | 0.80 | 0.64 | 假账号更多 |
| FraudSquad-Qwen2 | 2,428 | 375 | 0.8053 [0.7842, 0.8248] | 0.4323 | 0.80 | 0.64 | 假账号更多 |
| FraudSquad-Qwen-DSR1 | 2,428 | 375 | 0.8143 [0.7952, 0.8329] | 0.4236 | 0.74 | 0.59 | 假账号更多 |

三条结论：

1. **FraudSquad 上"只看评论数"的 AUC 已达 0.81**（Qwen-DSR1 为 0.8143，与 C 组、E 组各自独立
   计算的结果逐位一致）。该数据集上任何检测器的 AUC 若不超过 0.81，都不能声称有效；超过部分
   也必须先扣除这个活跃度混淆。
2. **真实平台三套的 AUC 均 < 0.5 且稳定**（0.3818~0.3891，CI 宽度 ≤ 0.015），取反后约 0.61~0.62。
   这说明"评论少"与过滤标签弱相关，但远不足以单独判别，多特征建模仍有必要；正文引用时要注明
   方向，不能把 0.38 写成"低于随机"。
3. **YelpChi 主表不再含注入账号**：表 4-3 的 YelpChi 是原生 7,739 个假账号口径，与统一划分清单
   完全对齐；注入版 `yelpchi_injected` 的对照数字只在实验 3 中出现，不进入本章主表。

## 4.6 局限

1. **FraudSquad 标签方向未与官方数值核对**（manifest `known_issues=['label_direction_unverified']`）。
   其账号级标签由构造过程决定（被接管账号=1），不是平台过滤结果，与 Yelp 三套的标签语义不同，
   跨数据集比较只能比"同口径 AUC"，不能比绝对水平。
2. **burstiness 在真实平台数据上大面积为缺失**（82%~86%），该特征的实际贡献集中在评论数 ≥ 3 的少数账号；
   论文需同时报告"评论数 ≥ 3 子集"的结论，避免用小样本支撑强结论。
3. **YelpChi 无文本**，文本方法在该数据集上缺失，跨数据集文本对比只能做两套（NYC / Zip）。
4. **构造数据集的评论数优势来自注入本身**，这是本课题"亮点三"要暴露的问题，不是需要修掉的缺陷；
   但所有涉及 FraudSquad 的模型结论都必须与表 4-3 对照后才允许写入正文。
5. **评论数基线只覆盖一个方向**：本文按 `score = n_reviews` 报告，Yelp 三套的 AUC<0.5 表示反向相关，
   取反后的 0.61~0.62 只是同一分数的等价读法，不是另一个模型。

## 4.7 复现

```powershell
python src/build_unified_data.py accounts        # 账号级表（统一划分的输入）
python src/eval/splits.py --check                # 核对划分与仓库清单一致（6/6 一致）
python src/features/build_all.py                 # 重建 7 张特征表 + scaler + manifest + QA
python src/models/review_count_baseline.py       # 输出 results/scores_review_count.csv
python src/eval/evaluate.py --scores results/scores_review_count.csv --out results/eval_review_count
python -m unittest discover tests -v             # 全部用例应通过
```

产物：`data/processed/features/feature_table_<dataset>.csv`（22 列，gitignore）、
`results/feature_manifests/feature_table_<dataset>.json`（已跟踪，含输入 sha256）、
`results/feature_qa_<dataset>.md`、`results/scores_review_count.csv`、
`results/eval_review_count.{csv,md}`。
