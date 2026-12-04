# FraudSquad 文本信号诊断

> 由 `python src/eval/text_signal.py` 生成。设置同 D 组文本基线（统一划分，词表、IDF 与模型只用训练账号的评论拟合）。
> 本页 AUC 为**评论级**，用于诊断，与总对比表的账号级结果不同。

## 表 1　文本信号有多集中

| 版本 | TF-IDF 全部词 | 清洗格式后 | 去掉权重最高 50 个词后 | 只看评论长度 | 只看是否含感叹号 | 词数中位数（生成 / 真实） |
|---|---:|---:|---|---:|---:|---:|
| fraudsquad_llama3 | 0.9998 | 0.9998 | 0.9991（去掉 47 个词） | 0.573 | 0.840 | 56 / 47 |
| fraudsquad_qwen2 | 0.9998 | 0.9997 | 0.9989（去掉 51 个词） | 0.557 | 0.814 | 53 / 47 |
| fraudsquad_qwen_dsr1 | 0.9999 | 0.9999 | 0.9994（去掉 45 个词） | 0.586 | 0.824 | 59 / 47 |

"清洗格式"指去掉网页标签、统一引号与撇号、删去非 ASCII 字符。清洗后 AUC 几乎不变，说明区分信号主要来自用词，
而不是抓取与生成造成的格式差异。

## 表 1b　格式差异（含该格式的评论比例：生成 / 真实）

| 版本 | 网页标签 | 弯撇号 ’ | 直撇号 ' | 非 ASCII 字符 | 结尾无标点 |
|---|---:|---:|---:|---:|---:|
| fraudsquad_llama3 | 0.0% / 22.0% | 0.0% / 21.2% | 87.3% / 33.1% | 1.8% / 23.9% | 0.3% / 21.9% |
| fraudsquad_qwen2 | 0.0% / 22.0% | 35.4% / 21.2% | 69.0% / 33.1% | 49.9% / 23.9% | 0.0% / 21.9% |
| fraudsquad_qwen_dsr1 | 0.0% / 22.0% | 87.2% / 21.2% | 3.9% / 33.1% | 88.8% / 23.9% | 0.0% / 21.9% |

## 表 2　数据检查

| 版本 | 生成评论 / 全部评论 | 空文本占比 | 与真实评论逐字相同的生成评论 | 生成评论内部逐字重复 |
|---|---|---:|---:|---:|
| fraudsquad_llama3 | 2,489 / 89,247 | 0.18% | 0 | 0 |
| fraudsquad_qwen2 | 2,495 / 89,253 | 0.18% | 0 | 0 |
| fraudsquad_qwen_dsr1 | 2,500 / 89,258 | 0.18% | 0 | 0 |

三个版本之间生成评论逐字相同的条数：fraudsquad_llama3 ∩ fraudsquad_qwen2 0；fraudsquad_llama3 ∩ fraudsquad_qwen_dsr1 0；fraudsquad_qwen2 ∩ fraudsquad_qwen_dsr1 0。

## 表 3　权重最高的词

| 版本 | 偏向生成评论 | 偏向真实评论 |
|---|---|---|
| fraudsquad_llama3 | ve, and the, the, my, me, thrilled, and, skeptical, no more, been, lifesaver, was skeptical, plus, game changer, new | br, very, this is, good, br br, great, well, it is, will, would, because, nice, of the, you, works |
| fraudsquad_qwen2 | without, absolutely, plus, an, its, ensures, the, my, ve, during, game changer, truly, making, incredibly, changer | br, very, great, good, br br, this is, would, nice, this, it is, will, so, be, of the, use |
| fraudsquad_qwen_dsr1 | and the, fantastic, and, the, my, ve, is, lifesaver, for any, plus, game changer, changer, they re, re, way to | br, very, good, as, it is, not, you, really, br br, but, we, this is, nice, cute, be |
