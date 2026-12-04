# C 组检测与解释复现

12月3日补充：YelpChi 已按固定 main 源码生成完整原生特征并重拟合。最新六表 24 行统一评估、可直接输入 evaluate.py 的压缩 YelpChi 分数及版本说明见 `results/c_dec3/`。其余五表输入哈希已匹配 main 清单。以下涉及人群缺口、未集成 #12 的描述属于此前阶段记录，以 12月3日说明为准。

11 月 30 日更新：结果见 `results/c_nov12/11月30日审核补充.md`，论文草稿见 `paper/5.1_检测与解释检验.md`。原18行全体账号结果保留；统一测试集结果单独列出，不能混用。实验3后续由刘庭佳负责，本目录保留既有实验及随机编辑对照供交接。

## 默认输入与历史复跑

在仓库根目录运行。Python 3.13.7，numpy 2.2.6、pandas 2.3.3、scipy 1.16.2、scikit-learn 1.7.2。

默认从 `data/processed/features/feature_table_<dataset>.csv` 读取，调用 B 组的 `features.build_feature_table.read_feature_table()`；对应 scaler 也来自该目录。须先合并 #12 并生成特征。当前 PR 不包含 B 的数据流水线，尚未完成新版仓库输入的端到端验证。`C_FEATURE_DIR` 可覆盖目录。

```powershell
# 使用仓库数据时不要设置 C_FEATURE_ZIP
Remove-Item Env:C_FEATURE_ZIP -ErrorAction SilentlyContinue
$env:C_RUN_DIR='data/processed/c_nov30_scores'
python src/models/multidata/detect.py
```

detect 默认处理六张表，不重新拟合已交付 scaler，使用七个 `_z` 列及 `burstiness_missing`。逐账号分数写入 `<C_RUN_DIR>/<dataset>/scores.csv`，伴随输入哈希、分数哈希、参数和环境清单。LOF k=20；iForest 200棵树、子样本256、seed42；DBSCAN eps=0.5、min_samples=5，连续分数为距最近核心样本的距离。DBSCAN 主参数已由队长确认；没有按标签调参。YelpChi 原实验排除 self_injected，其他表保留全体账号。

**本次已执行的数值复跑使用冻结的旧交接文件**，并非合并后的 #12 数据。精确复跑需显式启用旧输入：

```powershell
$env:C_FEATURE_ZIP='D:/path/features.zip' # B 组 8c26c202 交接版，五张表
$env:C_NYC_DIR='D:/path/features-new'    # CSV、JSON、scaler 三件套
$env:C_RUN_DIR='data/processed/c_nov30_scores'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python src/models/multidata/detect.py
```

原18行 AUC、区间、P@50、并列数等全部复现一致，见 `replay_verification.json`。NYC 按交接清单校验；输入哈希见输出清单。

## 统一测试集评估：调用 E 的原版代码

E 协议版本为 `feat/e-eval-split` 提交 `fba351d137c6625bc5a7ba742000fe5d4c3b7511`。准备该版本的独立 checkout，包含 `src/eval/`、`src/data/paths.py` 和 `results/eval_split_manifest.csv`。不要把 E 的代码另复制到本 PR。

```powershell
python src/models/multidata/evaluate_team.py --scores-root data/processed/c_nov30_scores --evaluation-root ../e-eval-checkout --output data/processed/c_team_eval
```

适配器读取已有分数，补充同份特征表的 `n_reviews` 参照分数，导出 `dataset,method,account_id,score,needs_labels` 五列，所有方法 `needs_labels=0`。特征哈希不符会报错。划分由 E 原版 `assign_split()` 生成：标签内按账号哈希排序、seed42、测试比例30%，不能用 sklearn 随机划分替代。只有摘要与 E 登记清单完全相同才写入独立 checkout 的划分目录并调用原版 `evaluate.py`，已有不同划分不会覆盖。

输出 `team_evaluation.csv/md`、`split_status.csv`、`evaluation_provenance.json`。AUC 区间为 E 默认1000次分层配对 bootstrap。同表拟合、仅测试账号计分，属于传导式无监督评估，未宣称新账号泛化性能。12月1日 FraudSquad 三版及NYC/Zip均与新版清单匹配；YelpChi仍有人群缺口。未匹配分数仍导出，但不计入已验证统一结果。这里只重新评估分数，不重拟合检测器。

## DCFO 与解释对照

作者源码来自 https://github.com/tommasoamico/DCFO ，单独下载，不在此分发。`prepare_adapter.py` 在本地提取数值模块并修正导入、记录指纹。FraudSquad 原文件固定为 https://github.com/RafaelLiuZH/FraudSquad 提交 `cb72bd86baef829db4cfd063702d9c882405ea49` 的 `data/Amazon/`，需要真实评论 zip 与三份生成 CSV，脚本按 Git blob 校验。

```powershell
$env:DCFO_AUTHOR_DIR='D:/path/DCFO-main'
$env:C_AMAZON_DIR='D:/path/FraudSquad/data/Amazon'
$env:DCFO_ADAPTER_DIR=(Join-Path (Get-Location) 'data/processed/c_author_adapter')
$env:C_RUN_DIR='data/processed/c_explanations'
python src/models/multidata/prepare_adapter.py
python src/models/multidata/explain.py
python src/models/multidata/check_outputs.py
python src/models/multidata/validate.py
python src/models/multidata/explanation_controls.py --output data/processed/c_controls --repeats 1000 --seed 42
```

解释范围为评论数至少3且爆发性可计算的账号，使用七维标准化特征；混合拟合 LOF，以未接管账号分数95%分位为门槛。每版从被接管、超阈值账号选 Top-20；3个子进程，每个45秒墙钟限制。替换反事实点后独立重算 LOF，保留失败/超时。此阈值使用注入身份作参考，属于受控解释实验，区别于不使用标签拟合的检测排名。

本次对照复用原 `targets.json`、`cases/` 和 `fidelity.csv`，主表比较同一批53个有效案例，另报全60个目标的方向对照。严格复跑需保留原缓存；重新求解可能因机器速度改变超时集合，不能直接套用原分母。随机解释是7维各向同性单位向量；正常邻居中心是 LOF 判正常池中最近20点均值，另有最近1点敏感性分析。两种方向均不读取真实变化来生成解释；这里只比较方向，不等同于已通过阈值的反事实。

```powershell
# 可选：给实验3负责人的随机编辑补充，使用同一 C_RUN_DIR 案例缓存
python src/models/multidata/behavior_controls.py --output data/processed/c_behavior_controls --repeats 30 --seed 42
python -m unittest discover -s tests -v
```

每账号一次类别修改尝试、最多两条既有模拟事件；两分支共用操作映射、方向检查和撤销规则。尝试预算相同不代表实际修改条数相同，结果分别报告。原始评论、事件、解释缓存及第三方源码保留本地。为避免私下传中间产物，12月3日另外提交压缩的 YelpChi 五列账号分数，供团队统一评估；不包含评论文字或原始 metadata。
