# 12月3日 YelpChi 完整账号重跑

## 输入与版本

- 原始文件由 E 组提供，仅保存本地；大小 1,776,502 字节，67,395 行，SHA256 见 run_provenance.json。
- 主线源码固定在 4ea35443c5fa414d714102fd17b9d0f6167e9aa0；C 检测脚本来自 73549e5，未改模型参数。
- Git fetch 连接失败，因此使用该 main 提交的 GitHub 源码归档加 C 脚本运行；这是源码集成验证，不代表本地已合并 main。
- 特征生成使用独立环境 pandas 3.0.5、numpy 2.5.1、scikit-learn 1.9.1、pyarrow 26.0.1，Python 3.13.7。
- 旧 pandas 2.3.3/numpy 2.2.6 生成的特征未通过登记哈希校验，未用于最终检测。最终特征必须逐字节匹配登记值 4784e43b4bc64e1bdc42210b75bfe8d683a612dfafe98fcc9ae749eb13e9124b。
- 检测沿用旧环境 pandas 2.3.3、numpy 2.2.6、scikit-learn 1.7.2、scipy 1.16.2；具体参数、版本见 scores_manifest.json。

## 人群与评估

38,063 个原生账号，7,739 个正例；没有自注入账号。不再沿用排除 300 个账号后的旧模型，而是在完整人群上重拟合 LOF、iForest、DBSCAN。
正式测试集 11,419 个账号，其中 2,322 个正例。划分摘要与 main 登记清单一致；全部方法覆盖率 100%。全体账号拟合、测试账号评估，属于传导式无监督评价。标签未参与模型拟合。
统一评价使用 main 原版 evaluate.py（与前次 E 版本内容一致），固定分数的 1,000 次分层配对 bootstrap；不包含重训练不确定性。

## 产物

- team_evaluation.csv：六张表、四种方法共 24 行。前五张表的 20 行沿用 results/c_dec1，输入哈希均已匹配 main 清单（other_feature_hashes.json）；只有 YelpChi 重新拟合。
- yelpchi_evaluation.csv/md：正式测试集的四行结果。
- yelpchi_all_accounts.csv：全体账号上的历史对照范围，不能混入总表。
- yelpchi_scores.csv.gz：三检测器及评论数基线的五列账号分数，38,063 × 4 行；evaluate.py 的 pandas 读取支持 gzip，可直接传入 --scores。无评论文字和原始 metadata。
- split_status.csv 和 evaluation_provenance.json：此次 YelpChi 的划分、源码与输入摘要；其他五表的来源保留在 results/c_dec1。

## 复跑（仓库根目录，先整合 main 和 C 分支）

原始文件获取与校验按 PR #17 的 docs/data/provenance.md §2.1.1。以下 feature-python 表示上述独立特征环境，detector-python 表示旧检测环境，不是两个实际命令名称。

```text
feature-python src/build_unified_data.py build --dataset yelpchi --no-combined
feature-python src/build_unified_data.py accounts --dataset yelpchi
feature-python src/eval/splits.py --dataset yelpchi
feature-python src/eval/splits.py --check --dataset yelpchi
feature-python src/features/build_feature_table.py --dataset yelpchi
```

确认原始文件、最终特征表 SHA256 及登记划分摘要一致后，在 PowerShell 设置（不要启用旧 C_FEATURE_ZIP）：

```powershell
$env:C_RUN_DIR='data/processed/c_dec3_scores'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
# 以下 python 必须来自旧检测环境
python src/models/multidata/detect.py yelpchi
python src/models/multidata/evaluate_team.py --scores-root data/processed/c_dec3_scores --evaluation-root . --output data/processed/c_dec3_eval
# 队长已有正式划分时，可直接评估提交的分数
python src/eval/evaluate.py --scores results/c_dec3/yelpchi_scores.csv.gz --out data/processed/c_dec3_check
```

## 测试

C 的 22 项测试通过；固定 main 加 C 源码的测试 95 项通过、12 项跳过（在旧检测环境）。结果以真实校验与运行记录为准，跳过项不计为通过。
实验3仍由统筹负责，本次没有改变 DCFO 解释实验的案例、阈值或结论。

## 数值复核补充

旧、新特征环境的数值差异仅出现在 burstiness_z（最大绝对差 8.88e-16）；最终使用匹配登记哈希的版本。LOF 提示重复特征影响邻域结果，警告保留在 scores_manifest.json；没有据此挑选 k 或翻转分数。

压缩分数直接交给 evaluate.py 的读取验证已通过；点估计与主结果逐项完全一致。合并表的旧 20 行未变。
