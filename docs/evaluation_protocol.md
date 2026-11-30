# 统一评估协议（总对比表）

负责人：刘庭佳（E 组）。代码：`src/eval/splits.py`、`src/eval/evaluate.py`；单元测试：`tests/test_eval.py`。

## 1. 为什么需要统一划分

总对比表同时包含无监督方法（LOF、iForest、DBSCAN、图方法）和有监督方法（FraudSquad、文本基线）。有监督方法必须使用部分带标签的账号训练，如果各方法在不同账号上计算指标，结果不可比较。因此所有方法统一在同一批测试账号上评估。

## 2. 划分规则

| 项目 | 规定 |
|---|---|
| 划分单位 | 账号（统一数据层的账号表，`python src/build_unified_data.py accounts` 产出） |
| 标签 | `account_label`：Yelp 三个数据集为"至少一条评论被平台过滤"，FraudSquad 为"被大模型接管的账号" |
| 比例 | 按标签分层，每一类各取 30% 为测试集，其余为训练集 |
| 随机性 | 由 `sha256("v1:42:" + account_id)` 排序决定，与行顺序、机器和库版本无关 |
| 范围 | YelpChi、YelpNYC、YelpZip、FraudSquad-Llama3、FraudSquad-Qwen2、FraudSquad-Qwen-DSR1 六张表；合并视图 `fraudsquad_amazon` 与自建注入集不进入主表 |
| 登记 | 每张表的规模与划分摘要记录在 `results/eval_split_manifest.csv`，评估时自动核对 |

划分文件本身写入被忽略的 `data/processed/splits/`，不进入仓库；任何人重新生成都会得到同一份划分，并由摘要校验。

## 3. 各类方法怎么用

- **无监督方法**：可以继续在全体账号上拟合（不使用标签），只需把全部账号或至少全部测试账号的分数交给评估脚本。现有的全体账号结果无需重新拟合，只需重新计算指标。
- **有监督方法**：只能用训练集账号训练、调参；分数文件必须带 `split_digest` 列，取值为清单中该数据集的 `digest`，否则评估脚本拒绝计算。
- **评论级方法**（如 FraudSquad 原方法按评论打分）：在分数文件中保留每条评论一行，运行时用 `--agg max`（账号内最可疑的一条）聚合到账号级；如需其他聚合方式，请在结果中注明。
- **参照基线**：总表必须同时报告不依赖模型的简单基线（见第 5 节），用于判断检测结果是否只是反映了账号活跃度。

## 4. 操作步骤

```bash
# 1) 构建统一数据与账号表（数据组已完成，各人本地需要先执行一次）
python src/build_unified_data.py build
python src/build_unified_data.py accounts

# 2) 生成划分，并核对与仓库清单一致
python src/eval/splits.py
python src/eval/splits.py --check

# 3) 评估（可同时传入多个分数文件）
python src/eval/evaluate.py --scores my_scores.csv --out results/eval_main
```

分数文件为 CSV，必需列：`dataset, method, account_id, score, needs_labels`；分数越高表示越可疑。

输出 `results/eval_main.csv` 与 `results/eval_main.md`，指标包括：测试集 AUC 及分层配对 bootstrap 95% 区间、平均精确率 AP（随机水平等于正例比例）、P@50、P@100、覆盖率。测试账号没有全部打分时脚本报错，除非显式使用 `--allow-missing`。

## 5. 参照基线的初步结果（重要）

用"账号评论数"作为唯一分数，在测试集上的结果如下（2026-11-30，本地重建 YelpChi 与 FraudSquad 三份后计算）：

| 数据集 | 评论数越多越可疑 | 评论数越少越可疑 |
|---|---:|---:|
| YelpChi | 0.382 | 0.618 |
| FraudSquad-Llama3 | 0.806 | 0.194 |
| FraudSquad-Qwen2 | 0.805 | 0.195 |
| FraudSquad-Qwen-DSR1 | 0.814 | 0.186 |

解读：

1. FraudSquad 上，仅凭评论数即可达到约 0.81 的 AUC，高于 C 组三种无监督检测器在全体账号上的 0.57 到 0.67。原因在于其构造方式：被接管账号按活跃度抽取，且每个账号额外增加 2 条评论。因此，在 FraudSquad 上报告任何方法的结果时，都必须同时报告该参照基线，并说明方法是否超过了它。
2. YelpChi 上方向相反，评论越少越像被平台过滤的账号（AUC 0.618），与 10 月发现的"代理标签与账号活跃度相关"一致。
3. 两类数据的标签与活跃度的关系方向相反，说明"异常程度"与"是否为水军"的对应关系取决于数据的构造方式，这一点应在论文讨论部分说明。

## 6. 尚待完成

- YelpNYC 与 YelpZip 的划分需由持有原始数据的同学运行 `python src/eval/splits.py --dataset yelpnyc yelpzip`，并把清单中新增的两行一并提交。
- 文本基线、FraudSquad 原方法、图方法的分数文件由各负责人按第 4 节格式提供。
