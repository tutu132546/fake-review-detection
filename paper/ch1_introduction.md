# 第 1 章 引言

## 1.1 研究背景

在线评论是消费者判断商品与服务质量的重要依据，也因此成为刷单与"水军"操纵的对象。水军通过批量发布虚假好评或恶意差评影响商品排序与购买决策，损害消费者与诚信商家的利益。近年来，大语言模型使得批量生成流畅、多样的评论文本变得十分容易：已有研究报告，人类区分大模型生成的商品评论与真实评论的准确率仅略高于随机水平[1]。

水军检测通常利用三类线索：评论写了什么（文本），账号做了什么（行为，如发评频率、集中程度、评分偏离），以及账号之间有什么联系（关系图）。早期工作分别利用各类线索，SpEagle 等方法将三者融合[2]；近期的 FraudSquad 用大模型文本嵌入加图 Transformer，在少量标注下对大模型生成的评论取得了很高的识别率[3]。

与此同时，两个问题在实践中越来越重要。其一，平台需要向运营人员或被处置的用户说明"为什么判定该账号可疑"，可解释性因此受到关注；反事实解释给出"最少改动哪些行为，账号就不再被判为异常"，是常用的解释形式之一，DCFO 将其用于局部离群因子（LOF）检测器[4]。其二，评估时使用的标签与数据构造方式会影响结论：Yelp 数据集的标签来自平台过滤器而非人工核实[5]，FraudSquad 的被接管账号按活跃度选取[3]，若不加检查，检测器可能只是学到了与标签偶然相关的捷径。

## 1.2 研究问题

本文研究**可解释的无监督水军检测**，关注以下三个问题：

1. **常用无监督检测方法能否识别水军账号？** 在统一的账号级划分与评估口径下，比较 LOF、iForest、DBSCAN、Louvain 社区发现等无监督方法，并与"仅按账号评论数排序"的简单参照、文本分类基线以及有监督行为基线对照。
2. **反事实解释是否指向账号实际发生的变化？** 利用 FraudSquad 数据中被接管账号"接管前"与"接管后"两种状态，得到每个账号行为特征的已知变化，检验 DCFO 解释与之是否一致，并设置随机解释与近邻解释两类对照。
3. **水军依据解释调整行为后能否规避检测？** 按解释修改生成评论，检验 LOF 是否不再报警，以及规避效果是否迁移到 iForest 与 DBSCAN，并设置等预算的随机修改对照。

## 1.3 问题的形式化表述

为使三个研究问题与本文方法有统一、可检验的含义，本节给出形式化定义。记号在后文各章沿用。

**数据与划分。** 设一张评估表的账号集合为 $U$，账号 $u$ 的标签为 $y_u\in\{0,1\}$（1 表示水军账号），评论数为 $n_u$，7 维账号级行为特征为 $\mathbf{x}_u\in\mathbb{R}^7$（定义见第 4 章）。账号按标签分层后，依哈希值 $h(u)=\mathrm{SHA256}(\texttt{"v1:42:"}\Vert u)$ 排序划分为互不相交的训练集与测试集：

$$U=U_{\mathrm{tr}}\cup U_{\mathrm{te}},\qquad U_{\mathrm{tr}}\cap U_{\mathrm{te}}=\varnothing,\qquad |U_{\mathrm{te}}^{y}|\approx 0.3\,|U^{y}|,\ y\in\{0,1\}.$$

**检测器与评价。** 检测器是打分函数 $f:U\to\mathbb{R}$，分数越高越可疑。记 $U_{\mathrm{te}}^{+}$、$U_{\mathrm{te}}^{-}$ 为测试集中的正例与负例，检测效果用 AUC 衡量：

$$\mathrm{AUC}(f)=\frac{1}{|U_{\mathrm{te}}^{+}||U_{\mathrm{te}}^{-}|}\sum_{u\in U_{\mathrm{te}}^{+}}\sum_{v\in U_{\mathrm{te}}^{-}}\Big(\mathbb{1}[f(u)>f(v)]+\tfrac12\,\mathbb{1}[f(u)=f(v)]\Big).$$

**问题 1：检测是否有效。** 以"仅按评论数排序"的打分 $f_n(u)=n_u$ 为参照。本文称检测器 $f$ 学到了活跃度以外的信息，当且仅当

$$\mathrm{Valid}(f)\iff \mathrm{AUC}(f)>\mathrm{AUC}(f_n)\ \wedge\ \mathrm{AUC}_{\mathrm{strat}}(f)>0.5,$$

其中 $\mathrm{AUC}_{\mathrm{strat}}$ 为在评论数相近的分层内分别计算、再按人数加权的 AUC。对 FraudSquad 的被接管账号，记接管前评论数为 $n_u^{\mathrm{pre}}$；若 $\mathrm{AUC}(f_{n^{\mathrm{pre}}})\gg 0.5$，则说明标签与活跃度的关联在追加生成评论之前就已存在，即选样规则留下了捷径。

**问题 2：解释是否指向已知变化。** 被接管账号接管前后的特征分别为 $\mathbf{x}_u^{\mathrm{pre}}$ 与 $\mathbf{x}_u^{\mathrm{post}}$，已知恢复方向为

$$\boldsymbol{\delta}_u=(\mathbf{x}_u^{\mathrm{pre}}-\mathbf{x}_u^{\mathrm{post}})\oslash\boldsymbol{\sigma},$$

$\boldsymbol{\sigma}$ 为各特征的固定标准差。DCFO 对 LOF 报警账号给出反事实点 $\mathbf{x}_u'$，建议改动为 $\mathbf{e}_u=\mathbf{x}_u'-\mathbf{x}_u^{\mathrm{post}}$。Top-1 一致定义为

$$\mathrm{Top1}(u)\iff \arg\max_j |e_{u,j}| = \arg\max_j |\delta_{u,j}|.$$

解释被认为优于对照，当且仅当其一致率高于随机解释 $\mathbf{e}_u^{\mathrm{rand}}$ 在 1,000 次重复下的波动范围（2.5% 到 97.5% 分位）。

**问题 3：能否依据解释规避。** 设按解释在预算 $B$ 内修改生成评论后的特征为 $\tilde{\mathbf{x}}_u$，检测器 $d$ 的固定阈值为 $\tau_d$。账号 $u$ 对检测器 $d$ 规避成功记为

$$E_d(u)\iff f_d(\mathbf{x}_u^{\mathrm{post}})\ge\tau_d\ \wedge\ f_d(\tilde{\mathbf{x}}_u)<\tau_d,\qquad d\in\{\mathrm{LOF},\mathrm{iForest},\mathrm{DBSCAN}\}.$$

规避的迁移性即 $E_{\mathrm{LOF}}(u)\Rightarrow E_{d}(u)$（$d\neq\mathrm{LOF}$）是否成立。

**三路证据融合。** 对每个账号分别计算行为路分数 $\mathbf{s}_u^{b}$（LOF、iForest 与 DBSCAN 距最近核心样本的距离，均同 5.1 节）、群组路分数 $\mathbf{s}_u^{g}$（用户—商品共评图上的统计量）与文本路分数 $s_u^{t}$（仅在有文本的数据上），拼接为 $\mathbf{s}_u=[\mathbf{s}_u^{b};\mathbf{s}_u^{g};s_u^{t}]$。融合器 $F$ 只用训练账号的标签学习：

$$\hat F=\arg\min_{F\in\mathcal{F}}\sum_{u\in U_{\mathrm{tr}}}\ell\big(y_u,F(\mathbf{s}_u)\big),\qquad f_{\mathrm{fuse}}(u)=\hat F(\mathbf{s}_u),$$

$\ell$ 为对数损失，$\mathcal{F}$ 取逻辑回归或梯度提升树。融合的设计依据是各路失效条件不同，水军可以规避其中一路，但难以同时规避各路：

$$\exists r:\ E_r(u)\ \not\Rightarrow\ \forall r:\ E_r(u),\qquad r\in\{b,g,t\}.$$

第 5.3 节的规避实验为这一前提提供了行为路内部的证据，第 5.4 节报告融合的检测效果。

## 1.4 主要工作与发现

本文在统一、可复核的条件下检验现有的检测与解释方法，并在此基础上实现三路证据融合检测。主要工作与发现如下。

1. **构建统一评估。** 在 YelpChi、YelpNYC、YelpZip 与 FraudSquad 四个公开数据来源形成的六张评估表上（FraudSquad 按三个生成版本分别评估），采用按标签分层、30% 测试的账号级固定划分；所有方法只在测试账号上计分，并报告 AUC 的 bootstrap 区间、AP 与 P@100。每个结果至少由两名成员独立计算并逐位核对。
2. **发现并量化"活跃度捷径"。** 在 FraudSquad 上，仅按评论数排序即可得到约 0.81 的 AUC，高于全部无监督方法（0.55 到 0.67）；其中接管前的评论数已有 0.68 到 0.70 的 AUC，说明数据集的选样规则本身留下了明显信号。在三个 Yelp 数据集上，评论数的作用方向相反，无监督方法的 AUC 为 0.41 到 0.50。
3. **检验反事实解释。** 在 53 个账号—版本案例上，DCFO 给出的改动最大的特征与已知变化最大的特征的一致率，均落在随机解释的波动范围内；进一步检查发现，被选为解释目标的账号多数在接管前就已被 LOF 报警。
4. **检验依据解释的规避。** 在预设的编辑方式与预算下，每个版本只有 1 到 3 个案例能执行解释给出的建议，规避收益无法精确估计，已观察到的规避基本不迁移到其他检测器。
5. **补充有监督与文本对照。** 只用 5% 训练账号标签的行为特征模型即可在 FraudSquad 上稳定超过评论数参照；TF-IDF 文本基线在 FraudSquad 上接近满分，在清洗格式差异后仍然如此，而在采用平台过滤标签的 YelpNYC 与 YelpZip 数据上为 0.63 到 0.65。
6. **三路证据融合。** 在训练账号上学习合并行为、群组与文本三路分数。在 YelpChi 上各单路方法均低于 0.5，行为与群组融合后达到 0.690；在 FraudSquad 上，三路融合在三个版本上均略高于最佳单路。

## 1.5 论文结构

第 2 章介绍相关工作，并说明本文与最接近工作的区别；第 3 章介绍数据集、预处理与账号级划分；第 4 章介绍账号级行为特征；第 5 章报告实验结果，依次为检测与解释检验（5.1）、多数据集总对比与补充分析（5.2）依据解释的规避实验（5.3）以及三路证据融合（5.4）；第 6 章总结全文并讨论局限。

## 参考文献

[1] Meng W, Harvey J, Goulding J, et al. Large Language Models as 'Hidden Persuaders': Fake Product Reviews are Indistinguishable to Humans and Machines[R]. arXiv:2506.13313, 2025.

[2] Rayana S, Akoglu L. Collective Opinion Spam Detection: Bridging Review Networks and Metadata[C]//Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2015: 985–994.

[3] Liu X, Xu R, Jia X, et al. Detecting LLM-Generated Spam Reviews by Integrating Language Model Embeddings and Graph Neural Network[R]. arXiv:2510.01801, 2025.

[4] Amico T, Matthews P, Krieger L, et al. DCFO: Density-Based Counterfactuals for Outliers[C]//Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 2026: 37–48.

[5] Mukherjee A, Venkataraman V, Liu B, et al. What Yelp Fake Review Filter Might Be Doing?[C]//Proceedings of the International AAAI Conference on Web and Social Media. 2013, 7(1): 409–418.
