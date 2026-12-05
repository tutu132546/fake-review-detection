# 第 3 章 数据集与预处理

## 3.1 数据需求与数据集选择

本文要回答的问题决定了数据必须满足四个条件。第一，标签必须**独立于待检验的方法**：如果用检测器自己的输出当标签，任何"解释是否指对"的检验都会变成循环论证。第二，开展文本、行为与图方法的共同对比，需要评论文本、评分、时间与用户—商家关系；对于缺少文本的 YelpChi，只比较可用元数据支持的方法，并在总表标注文本方法不适用。第三，数据要覆盖**不同的虚假评论生成机制**：平台过滤器识别的传统水军、大模型生成的虚假评论，以及本文为检验解释方法而人工注入的行为事件。第四，规模要足够大，使账号级指标（本文的主要评估粒度）不被少量账号的随机波动主导。

据此，本文使用四个来源、六张论文口径的评论级数据表，外加一份自建注入表，全部整理为同一套字段，见表 3-1。

**表 3-1 本文使用的数据集**

| 数据集 | 评论数 | 用户数 | 商户/商品数 | 文本 | 标签来源 | 用途 |
|---|---:|---:|---:|---|---|---|
| YelpChi | 67,395 | 38,063 | 201 | 无 | Yelp 平台过滤器 | 图方法、无监督方法主基准 |
| YelpNYC | 359,052 | 160,225 | 923 | 有 | Yelp 平台过滤器 | 中等规模；文本与行为方法 |
| YelpZip | 608,458¹ | 260,239¹ | 5,044 | 有 | Yelp 平台过滤器 | 大规模；文本与图方法 |
| FraudSquad-Llama3 | 89,247 | 8,092 | 7,617 | 有 | 构造即真值 | 大模型水军检测 |
| FraudSquad-Qwen2 | 89,253 | 8,092 | 7,617 | 有 | 构造即真值 | 同上，换生成模型 |
| FraudSquad-Qwen-DSR1 | 89,258 | 8,092 | 7,617 | 有 | 构造即真值 | 同上，换生成模型 |
| YelpChi + 300 注入账号 | 70,186 | 38,063 | 201 | 无 | 注入脚本 | 前期试运行与补充验证，不用于本文5.1、5.3的正式结果 |

¹ YelpZip 官方公布 608,598 条、260,277 名用户；本项目使用的流通版本含 140 行导出残缺记录（无评分、无标签），可用记录为 608,458 条、260,239 名用户，差额来源见 3.6 节。

需要强调，FraudSquad 在原文中是**三个分别构建的生成版本**，而不是一份合并数据：每个数据集由同一份真实评论基线与单一模型生成的假评论构成。若把三个模型合并，同一被接管账号会累积 4 至 6 条假评论，与原文"每账号约 2 条"的设定不符，也无法与原文数字对齐。因此本文保留三张单模型表，另设一张仅供总览的合并视图，且合并视图不进入任何对比实验。

## 3.2 三个 Yelp 数据集

三个 Yelp 数据集均来自 Rayana 与 Akoglu 的集体意见 spam 检测研究[1]，其中 YelpChi 的标签最早由 Mukherjee 等人分析[2]。它们的共同点是标签来自 **Yelp 平台的评论过滤器**：被过滤器隐藏的评论记为虚假，保留的记为真实。这一点必须在论文中写明——它不是人工逐条标注的"金标准"，而是平台算法的判定，因而存在两类系统性偏差：过滤器可能漏掉隐蔽的水军（假阴性），也可能误伤真实用户（假阳性）。本文所有基于 Yelp 的结论都应理解为"与平台过滤器判定一致的程度"，而不是"与客观事实一致的程度"。

**YelpChi** 覆盖芝加哥地区的酒店与餐厅，共 67,395 条评论、38,063 名用户、201 家商户，被过滤评论占 13.23%，写过被过滤评论的用户占 20.33%。本文持有的是学界广泛流转的元数据版本（`user / product / rating / label / date` 五列），**不含评论文本**。这是本文唯一的数据缺口：文本类方法无法在 YelpChi 上运行。我们已排查公开渠道（包括科学数据银行的一份重发布镜像），其中与 YelpChi 相关的文件只有 CARE-GNN[4] 整理的 45,954×32 特征矩阵，不含任何文本，且比官方全量少 21,441 条，不能冒充完整版。因此本文的处理是：图方法与元数据方法在 YelpChi 上运行，文本方法在其余三套带文本的数据上验证，并在结果表中明确标注，不用空文本或伪造文本绕过。

还需注意一个容易混淆的口径：图异常检测文献中广泛使用的 "YelpChi" 往往是 CARE-GNN 的 45,954 节点子集（正例 14.53%），而非官方 67,395 条全量。两者节点数、边数、正例率都不同，指标不可直接横比。本文在涉及图方法对比时会注明所用版本。

**YelpNYC** 是纽约市的餐厅评论，共 359,052 条、160,225 名用户、923 家商户，被过滤评论占 10.27%，spammer 账号占 17.79%。它的假评比例明显低于另两套（13.23% 与 13.22%），这不是抄写错误，而是官方页面各自公布的数值；本文实测 10.2729% 与 17.7850%，两个比例同时吻合。数据由作者发布包中的 `metadata` 与 `reviewContent` 两个文件按 `(user, product, date)` 对齐合并而成，逐行验键的错位数为 0。

**YelpZip** 覆盖纽约市及周边郊区，官方公布 608,598 条、260,277 名用户、5,044 家商户，13.22% 被过滤、23.91% 的用户是 spammer。本项目使用的镜像文件行数与官方完全一致，但其中 140 行是导出时丢失评分与标签的残缺记录（分隔符由逗号变为制表符，并被前一条未闭合引号的记录吞入正文）。读取器在解析阶段把残缺行从正文中剥离并计入审计，最终可用 608,458 条；用户数差额 38 也由此解释（260,239 + 38 = 260,277）。这一缺口不是解析丢行：另一独立镜像给出的文件与本项目文件逐字节相同（sha256 一致），说明残缺来自流通的导出文件本身。

三套数据的评论时间都集中在 2004—2015 年，YelpNYC 与 YelpZip 在 2014 年的评论量分别占各自总量的 29.4% 与 29.7%，假评率分别为 9.87% 与 12.66%。这意味着若采用纯时间切分，测试集会几乎全部落在 2014 年之后，且正例率随年份漂移；本文因此没有采用时间切分，理由见 3.5 节。

## 3.3 FraudSquad：大模型生成的水军评论

FraudSquad[3] 是 2025 年公开的 LLM 虚假评论检测数据集与实现。它的构造方式与 Yelp 系列有本质区别：先取 Amazon Reviews 2023 的 5-core 子集作为真实基线（86,758 条评论、8,092 个账号、7,617 个商品），再"接管"其中 1,250 个既有账号，让大模型以这些账号的口吻各写约 2 条五星假评论，混入其历史真实评论之中。三个生成模型分别是 Llama3-8B、Qwen-72B 与 Qwen-DeepSeek-R1，对应生成 2,489、2,495、2,500 条假评论。

这一构造带来两个必须写明的性质。其一，**生成评论的身份由构造记录确定**，不依赖平台过滤器；但这不意味着真实评论基线已经逐条人工核验，也不等于识别了现实中的欺诈意图。此外，生成评论的风格受提示词与模型能力限制，分布比真实水军更"整齐"。其二，**被接管账号同时保留真实评论**，所以账号级实验的正例是"被接管的账号"而非"该账号的全部评论"；评论级实验只能用生成评论作正例，不能把账号的历史真实评论也标成假的。

三张单模型表的账号集合关系并不相同：Llama3 与 Qwen2 的被接管账号完全一致（各 1,250 个，集合相等），而 Qwen-DSR1 是另一批账号（1,250 个，与前两者交集仅 309，三者并集 2,191）。因此前者之间可以做同账号配对比较，Qwen-DSR1 与前两版仍共享真实评论和部分被接管账号，不能视为独立样本；跨版本比较应考虑账号关联，也不能把差异全部归因于生成模型。

FraudSquad 还有一个必须控制的捷径：生成评论全部为 5 星，而真实基线中 5 星评论占 69.6%。评分特征可能反映生成规则留下的信号，需结合构造过程解释。本文已统一报告评论数参照；当前总表未包含单独的评分参照，不能将其写为已完成的控制实验。

## 3.4 统一表示与预处理

四个来源的原始格式互不相同：YelpChi 是空格分隔的五列文本，YelpNYC 是两个需要按键对齐的文件，YelpZip 是带引号与内嵌换行的 CSV，FraudSquad 是三个 CSV 加一份真实基线。若让每个方法各自解析，标签方向、字段含义、缺失处理都会出现分歧，最终无法判断方法差异来自模型还是来自数据。本文因此先构建统一的评论级表示，所有下游方法只读这一层。

统一表固定 12 列：`dataset / review_id / global_user_id / user_id / item_id / rating / date / label / label_source / is_injected / text_available / text`。其中 `label=1` **恒表示虚假评论**，`label=0` 表示真实评论；`global_user_id` 形如 `yelpzip:12345`，跨数据集拼接时不会撞号；`text_available=0` 表示该数据集本身没有文本字段，而不是文本缺失。

标签方向的统一是预处理中最容易出错的一步。Yelp 原始文件用 `1=推荐、-1=过滤`，但流通版本中也出现过 `{0,1}` 编码，且 `1` 在不同版本里既可能表示虚假也可能表示真实。本文的原则是**不猜方向**：`{-1,1}` 可以安全地按官方约定翻转；遇到 `{0,1}` 一律报错，要求调用方显式声明编码方案（`binary_1_fake` 或 `binary_0_fake`）。这样虽然多一步配置，但避免了整张表标签反向而下游毫无察觉的风险。

文本对齐同样做了三层校验。以 YelpNYC 为例：先检查两个文件行数相等（359,052 = 359,052）；再逐行比较 `(user, item, date)` 三元组，实测错位 0 行；若前两层不通过，则退回键连接并要求匹配率不低于 99.5%，否则拒绝生成数据。审计结果写入构建清单，任何一次重建都能复查。

在此基础上，本文从评论级表聚合出账号级表，共 14 列，包括评论数、假评论数、假评率、涉及商家数、首末评论时间、活跃跨度与账号标签。账号标签的口径按数据集区分：Yelp 系列为"至少有一条评论被平台过滤"，FraudSquad 为"至少写过一条该模型生成的评论"，注入集为"被注入脚本写入过评论"。三种口径不能混用，因此账号表保留 `label_basis` 列，下游若改用更严格的阈值（例如假评率超过 50%），应直接用 `n_fake_reviews / fake_ratio` 重算，而不是复用现成标签。

## 3.5 训练集与测试集的划分

虚假评论检测的评估普遍存在一个隐蔽的泄漏：同一个账号的评论被随机分到训练集和测试集。水军的"身份"信息大量藏在账号自身的统计量里（历史评分、发评节奏、商家重合度），模型只要认出"这是那个号"就能答对，指标随之虚高。本文把"评估要公平"作为研究亮点之一，因此在划分上采用更严格的口径：**以账号为单位分组划分，同一账号的全部评论只进入一个集合**。

具体协议如下：按账号标签分层，每一类账号各取 30% 进入测试集、其余 70% 进入训练集，比例为**账号数比例**；账号进入哪一侧不由行序或随机数生成器决定，而由 `sha256("v1:42:" + account_id)` 的排序决定，因此结果与机器、库版本、读取顺序无关，任何人重算都得到同一份划分。每个数据集独立划分；三份 FraudSquad 表共享同一批真实账号，但正例集合不同，分层配额分别计算。有监督模型只用训练账号训练；无监督模型在全体账号的无标签特征上拟合，属于传导式评估。所有方法仅在固定测试账号上计算指标，并复用同一份映射，保证"同一数据集、同一划分、同一指标"。每张表的规模与划分摘要（digest）登记在 `results/eval_split_manifest.csv`，评估脚本在计算指标前会自动核对摘要，防止有人用了另一版划分。

**表 3-2 YelpNYC 与 YelpZip 的划分结果**

| 数据集 | 集合 | 账号数 | 账号占比 | 评论数 | 评论占比 | 假评论数 | 假评率 | 商家数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YelpNYC | 训练 | 112,157 | 70.00% | 251,170 | 69.95% | 26,029 | 10.36% | 923 |
| YelpNYC | 测试 | 48,068 | 30.00% | 107,882 | 30.05% | 10,856 | 10.06% | 923 |
| YelpZip | 训练 | 182,167 | 70.00% | 427,647 | 70.28% | 56,309 | 13.17% | 4,904 |
| YelpZip | 测试 | 78,072 | 30.00% | 180,811 | 29.72% | 24,130 | 13.35% | 4,532 |

划分后做了四项硬校验，结果均为通过：训练集与测试集的账号交集为 0；未分配评论数为 0；`review_id` 重复数为 0；测试集正例比例与全集一致（YelpNYC 17.7852% 对 17.7852%，YelpZip 23.9061% 对 23.9065%）。假评率在两侧的差异不超过 0.30 个百分点（YelpNYC 10.36% 对 10.06%，YelpZip 13.17% 对 13.35%），说明分层有效。两张表的划分摘要分别为 `a6807764…`（YelpNYC）与 `bb6ca4a3…`（YelpZip），完整值见清单。

有两点偏差必须如实说明，而不是通过二次校正掩盖。第一，**评论占比会偏离 70/30**：不同账号的评论数不等，按账号分层后评论数比例可能自然偏移（YelpZip 测试集为 29.72%，YelpNYC 为 30.05%）。若按评论数强行配平，就会破坏分层，因此本文保留自然偏移并在表中列出。第二，**商家会跨集**：账号不相交不等于商家不相交，YelpNYC 的 923 家商户全部同时出现在训练集与测试集，YelpZip 有 4,392 家（占 87.1%）跨集。这符合现实场景（新账号评论老店），但不能据此声称"商家冷启动"已被处理；真正要考察商家冷启动时，需要另做按商家分组的划分，本文不把它混入主协议。

选择账号分组而非时间切分，还有一个数据层面的原因：YelpNYC 与 YelpZip 的评论高度集中在 2014 年（分别占 29.4% 与 29.7%），若以时间切分，测试集几乎只剩 2014 年之后的数据；而 YelpNYC 的假评率在 2007 年为 4.85%、2011 年为 11.60%，随年份明显漂移，时间切分会把"时间漂移"与"方法差异"混在一起。账号分组划分虽然更难，但把变量控制在一个维度上。

需要提醒下游：对于有监督模型，测试账号不参与模型训练；对于无监督模型，测试账号的无标签特征参与拟合。两者均在同一批测试账号上评价，但不能将无监督结果解释为对未见账号的归纳泛化性能，也不能与文献中按评论随机划分的结果直接横比。凡引用文献数字，本文都会注明其划分方式；凡本文自己的对比，一律在同一份账号划分上进行。

## 3.6 数据质量核验

数据集"下对了"不能靠文件大小或标题判断。本文对三套 Yelp 数据做了双指标对账：官方页面为每套数据公布两个比例——被过滤评论占全部评论的比例，以及写过被过滤评论的用户占全部用户的比例。这两个比例来自不同的统计口径，可辅助检查规模与标签编码；比例吻合不能单独排除评论文本与标签错位，仍需进行记录级对齐核验。

**表 3-3 三套 Yelp 数据的官方值与实测值**

| 数据集 | 评论数（官方/实测） | 用户数（官方/实测） | 过滤评论占比（官方/实测） | spammer 占比（官方/实测） |
|---|---|---|---|---|
| YelpChi | 67,395 / 67,395 | 38,063 / 38,063 | 13.23% / 13.2339% | 20.33% / 20.3321% |
| YelpNYC | 359,052 / 359,052 | 160,225 / 160,225 | 10.27% / 10.2729% | 17.79% / 17.7850% |
| YelpZip | 608,598 / 608,458 | 260,277 / 260,239 | 13.22% / 13.2201% | 23.91% / 23.9065% |

YelpChi 与 YelpNYC 五项全部精确吻合；YelpZip 的评论数与用户数各差 140 与 38，但两个比例仍精确吻合，且差额能被 140 行残缺记录完整解释（608,458 + 140 = 608,598；260,239 + 38 = 260,277）。这说明差额不是解析错误，而是源文件本身的导出缺陷。

表中的"官方值"均取自数据集作者发布页（shebuti.com 上 YelpCHI、YelpNYC、YelpZip 三个页面）的原文表述，可直接复核：YelpChi 为 "67,395 reviews … 201 hotels and restaurants by 38,063 reviewers"，YelpNYC 为 "359,052 reviews … 923 restaurants by 160,225 reviewers"，YelpZip 为 "608,598 reviews … 5,044 restaurants by **260,277** reviewers"。YelpZip 的用户数在二手资料中时而被转写成 260,227，与实测的 260,239 + 38 无法对上，本文以发布页原文为准。

除数量核对外，本文还从原始文件随机抽取 300 条记录，逐条比对评分、标签与日期，未发现不一致；YelpNYC 的 359,052 条记录均带文本字段，其中 359,049 条为非空正文，另 3 条原文为占位符 `-`，按缺失处理。正文长度中位数 470 字符、均值 637 字符，无内嵌换行与制表符溢出。

另有一项容易被忽略的跨数据集问题：三个 Yelp 数据集的用户 ID 与商家 ID 都是**数据集内重新编号的稠密整数**（如 0, 1, 2, …），不同数据集之间相同的 ID 数值不代表同一个用户或商家。本文实测 YelpNYC 与 YelpZip 按 `(user, item, date)` 连接，匹配数为 0；两套数据的 ID 表面重合（923 家商户全部同号）只是编号从 0 开始的巧合。因此本文从不跨数据集按键连接，也不把 YelpNYC 与 YelpZip 当作可配对的样本；需要跨数据集比较时，只比较同一方法在两套数据上的指标，不做样本级合并。

## 3.7 2025—2026 年文献中的使用情况

为说明所选数据集的代表性，本文检索了 2025 年 1 月至 2026 年 11 月公开发表的论文，逐篇核对全文后，保留确实在上述数据集上做实验的工作，结果见表 3-4。检索使用 OpenAlex 的全文本检索接口，分别以 YelpChi、YelpNYC、YelpZip、FraudSquad 为关键词，去重后得到 228 条记录；随后排除仅在参考文献或相关工作里提及数据集、以及把 "FraudSquad" 当作方法名而非数据集名的论文（例如 JARVIS[16] 只把 FraudSquad 作为对比方法），最终保留 13 篇。

**表 3-4 2025—2026 年使用本文数据集的部分论文**

| 论文 | 出处与年份 | YelpChi | YelpNYC | YelpZip | FraudSquad | 任务 |
|---|---|:---:|:---:|:---:|:---:|---|
| Huo 等[5] | Electronics, 2025 | ✓ | ✓ | ✓ | | 可解释水军团伙检测 |
| Chikwendu 等[6] | Symmetry, 2025 | ✓ | | | | 异质图欺诈检测 |
| Fan 等[7] | Information, 2025 | ✓ | | | | 多视图图异常检测 |
| Zhang 等[8] | IJCAI, 2025 | ✓ | | | | 无监督图异常检测 |
| Zheng 等[9] | WWW, 2025 | ✓ | | | | 聚类感知图异常检测 |
| Cao 等[10] | KDD, 2025 | | ✓ | | | 图数据利用与异常检测 |
| Kumar 与 Lalithamani[11] | ICDSINC, 2025 | | ✓ | ✓ | | 情感分析与假评检测 |
| Maurya 与 Singh[12] | KAIS, 2025 | | | ✓ | | 团伙检测（异质图 VAE） |
| Wang 等[13] | Electronics, 2026 | ✓ | ✓ | ✓ | | 多层级特征融合 |
| Chen 等[14]† | Applied Sciences, 2026 | ✓ | | | | 知识增强可解释检测 |
| Yang 等[15] | KAIS, 2026 | | | ✓ | | LLM 增强的成对马尔可夫随机场 |
| Jain 与 Jain[17] | ATISR, 2026 | ✓ | ✓ | | | 时序—图混合模型 |
| Liu 等[3] | arXiv, 2025 | | | | ✓ | LLM 生成评论检测（数据集原文） |

† 该文即 KE-MLLM，其对 YelpChi 的表述为"67,395 条评论、38,063 名用户、14,082 家餐厅"。评论数与用户数与官方值一致，商家数则与官方的 201 家相差两个数量级，数据口径与标准版不同（也可能只是该文的笔误，因其未说明另行清洗）。本文引用其方法结论，但不采用其商家数；YelpChi 的规模与结构一律以表 3-1、表 3-3 的官方值为准。

从这张表可以读出三点，且都能反过来解释本文的设计。第一，**YelpChi 是图异常检测事实上的公共基准**，2025—2026 年的图方法几乎都会用它；但它通常以 CARE-GNN 的 45,954 节点子集出现，而不是官方 67,395 条全量。本文因此在报告图方法结果时注明版本，避免"看起来比别人低"其实只是数据口径不同。第二，**YelpNYC 与 YelpZip 的使用明显少于 YelpChi**，多用于需要更大规模或需要文本的工作；本文把这两套纳入并完成统一划分，正好补上这一块。第三，**FraudSquad 作为数据集被复用的次数仍然很少**，检索范围内只有原文本身；同名方法 "FraudSquad" 反而被多篇工作当作基线引用，容易造成混淆。本文明确区分两者：数据集指三份带生成评论的表，方法指原文的嵌入加图网络框架。

还需说明，这张表只代表**本文检索范围内**的情况，不构成"最早使用""唯一使用"之类的主张。检索截至 2026 年 11 月 30 日，未收录非英文论文与未公开的工业数据；表格的作用是给读者一个可比照的坐标系，而不是穷举。

## 3.8 局限性

本章的数据工作有四点局限，均已在正文或表中标注，不做隐藏。

第一，**YelpChi 没有评论文本**。这使文本类方法无法在该数据集上验证，本文的文本结果全部来自 YelpNYC、YelpZip 与 FraudSquad。我们已确认公开渠道没有可得的带文本版本，唯一途径是向作者申请；在拿到之前，论文按"YelpChi 仅使用元数据与图结构"表述，不把缺失说成"不需要文本"。

第二，**Yelp 标签是平台过滤器结果，不是人工标注**。它反映的是平台判定，存在漏判与误判；本文的所有 Yelp 指标都应读作"与平台判定的一致程度"。这也是本文同时使用构造真值的 FraudSquad 的原因：两类标签的偏差方向不同，可以互相补充。

第三，**YelpZip 有 140 行不可用记录**，导致 38 个账号无法进入账号级实验（占 0.015%）。比例较小，但不能据此排除缺失机制对结果的影响；报告指标时应明确使用的是去除这些不可用记录后的版本。

第四，**不同划分与拟合方式限制结果的可比性**。账号分组避免同一账号的评论同时用于有监督训练和测试；无监督方法则使用全体账号的无标签特征拟合。本文未进行账号划分与评论随机划分的受控对照，不能将指标偏低直接归因于划分方式，也不把当前无监督结果作为未见账号泛化能力的证据。

## 3.9 本章小结

本章完成了三件事。其一，确定了四个来源、六张论文口径表加一份注入表的数据基础，并逐套核对了官方规模与两个独立比例，确保"拿到的是对的数据"。其二，把四种互不兼容的原始格式统一为 12 列评论级表示与 14 列账号级表示，标签方向、文本对齐、残缺行处理都有可复查的审计记录。其三，按账号分层完成了 YelpNYC 与 YelpZip 的 70/30 划分，训练集与测试集账号交集为 0、未分配为 0，并如实记录了评论占比偏移与商家跨集两项偏差。这套数据与划分将作为第 4 章特征构建、第 5 章方法对比的共同基础；后续所有方法在同一份映射上评估，避免"各自划分、各说各好"。

## 参考文献

[1] Rayana S, Akoglu L. Collective Opinion Spam Detection: Bridging Review Networks and Metadata[C]//Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2015: 985–994.

[2] Mukherjee A, Venkataraman V, Liu B, et al. What Yelp Fake Review Filter Might Be Doing?[C]//Proceedings of the International AAAI Conference on Web and Social Media. 2013, 7(1): 409–418.

[3] Liu X, Xu R, Jia X, et al. Detecting LLM-Generated Spam Reviews by Integrating Language Model Embeddings and Graph Neural Network[R]. arXiv:2510.01801, 2025.

[4] Dou Y, Liu Z, Sun L, et al. Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters[C]//Proceedings of the 29th ACM International Conference on Information & Knowledge Management. 2020: 315–324.

[5] Huo C, Luo Y, Chao J, et al. Interpretable Review Spammer Group Detection Model Based on Knowledge Distillation and Counterfactual Generation[J]. Electronics, 2025, 14(6): 1086.

[6] Chikwendu I A, Zhang X, Ukwuoma C C, et al. Spectrum-Constrained and Skip-Enhanced Graph Fraud Detection: Addressing Heterophily in Fraud Detection with Spectral and Spatial Modeling[J]. Symmetry, 2025, 17(4): 476.

[7] Fan Y, Cui C, Wang Z, et al. Graph Anomaly Detection Algorithm Based on Multi-View Heterogeneity Resistant Network[J]. Information, 2025, 16(11): 985.

[8] Zhang X, Peng H, He Z, et al. GCTAM: Global and Contextual Truncated Affinity Combined Maximization Model for Unsupervised Graph Anomaly Detection[C]//Proceedings of the 34th International Joint Conference on Artificial Intelligence. 2025: 405.

[9] Zheng L, Birge J R, Wu H, et al. Cluster Aware Graph Anomaly Detection[C]//Proceedings of the ACM Web Conference 2025. 2025.

[10] Cao Y, Xu J, Zhao C, et al. How to Use Graph Data in the Wild to Help Graph Anomaly Detection?[C]//Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 2025.

[11] Kumar S N, Lalithamani N. Temporal Sentiment Analysis and Explainability in Yelp Reviews: Mitigating Fake Review Impact[C]//International Conference on Data Science and Intelligent Network Computing. 2025.

[12] Maurya S K, Singh D. Deceptive Reviewer Group Detection Using Self-Adversarial Variational Autoencoder: A Heterogeneous Graph-Based Approach[J]. Knowledge and Information Systems, 2025.

[13] Wang J, Huang G, Wang Y, et al. MMFFM: Fake-Review Detection Based on Multi-Level and Multi-Dimensional Feature Fusion[J]. Electronics, 2026, 15(18): 4175.

[14] Chen J, Liu J, Liang Y, et al. KE-MLLM: A Knowledge-Enhanced Multi-Sensor Learning Framework for Explainable Fake Review Detection[J]. Applied Sciences, 2026, 16(6): 2909.

[15] Yang Y, Yu J W, Ren G. Large Language Model-Enhanced Pairwise Markov Random Field for Detecting Collusive Review Spammers[J]. Knowledge and Information Systems, 2026.

[16] Lu N, Li L, Hu Y, et al. JARVIS: An Evidence-Grounded Retrieval System for Interpretable Deceptive Reviews Adjudication[C]//Proceedings of the 49th International ACM SIGIR Conference. 2026. arXiv:2602.12941.

[17] Jain R, Jain A K. Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection[C]//Advances in Intelligent Systems Research. 2026.

[18] Liu Y, Liu Y, Zhou K, et al. Detecting Collusive Spamming Activities in Community Question Answering[C]//Proceedings of the 26th International Conference on World Wide Web. 2017: 1073–1081.
