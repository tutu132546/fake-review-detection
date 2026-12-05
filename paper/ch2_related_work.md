# 第 2 章 相关工作

本章按本文的三个研究问题梳理相关工作。文献检索于 2026 年 10 月与 11 月各进行一次，范围为 arXiv 与 OpenAlex 收录论文的标题和摘要；知网等中文数据库未能覆盖。文中"未检索到"仅指上述范围。

## 2.1 水军检测：文本、行为与关系

早期工作分别利用不同线索。Ott 等基于评论文本估计在线点评社区中欺骗性评论的比例[1]；Mukherjee 等从账号行为出发，用发评集中程度、评分偏离等"行为足迹"识别水军[2]，并发现 Yelp 过滤器的判定更多依赖行为而非文本[3]。SpEagle 把评论文本、账号行为与用户—商品关系图统一在一个框架内[4]，此后多信号融合成为常见做法；CARE-GNN 等图神经网络方法进一步处理水军在图中的伪装[5]。

大模型出现后，研究转向机器生成的水军评论。FraudSquad 用三个开源大模型生成亚马逊评论，模拟水军接管已有账号、每个账号追加约 2 条五星评论，并以语言模型文本嵌入加门控图 Transformer 进行评论级分类，只用 1% 的标注即取得很高的识别率[6]。TH-GNN 针对推荐系统中由大模型驱动的托攻击，结合异质时序图与文本表示[7]。Pandi 等结合图神经网络与大模型文本表示，在 YelpChi 等数据集上做有监督检测[8]。上述近期方法均为有监督的深度模型，其对比方法中没有 LOF、iForest 等经典无监督方法。

无监督方法方面，LOF 以局部密度衡量离群程度[9]，iForest 以随机划分中被孤立所需的步数衡量异常[10]，DBSCAN 以密度可达性聚类并识别噪声点[11]，Louvain 算法用于在大规模网络中发现社区[12]。这些方法不需要标注，在水军检测中常作为基线或模块使用。

## 2.2 反事实解释及其检验

反事实解释回答"最少改动哪些输入，模型的判定就会改变"。DCFO 为 LOF 生成反事实解释，在 50 个通用数据集上以接近度、有效性和多样性等几何指标评价[13]。在水军检测中，Huo 等用反事实生成解释有监督的水军群体检测，解释对象是关系图中的关键结构，并以删除关键结构前后预测概率的变化评价解释[14]。

解释是否"正确"需要已知原因作参照。Antwarg 等提出用已知的异常成因（真值）检验异常解释，实验数据为数字电路[15]。本文的设定与之相近，但场景为评论水军：利用 FraudSquad 被接管账号接管前后的状态差，得到账号行为的已知变化，检验 DCFO 的解释是否与之一致。在我们检索到的范围内，尚未看到把这一检验用于评论水军检测的工作。

## 2.3 解释被利用的风险

解释可能被攻击者用来规避检测。Cullen 与 Carrington 在工业与网络入侵数据上研究可解释异常检测的对抗威胁，发现更易理解的解释也更容易被利用[16]；ATEX-CF 把对抗攻击与反事实解释结合，用于图神经网络[17]；Artelt 等研究数据投毒对反事实解释的操纵[18]。这些工作说明"解释可被利用"在通用场景中已有讨论。本文在评论水军场景下，比较依据同一份解释修改行为后对 LOF、iForest、DBSCAN 三种无监督检测器的规避效果，并设置等预算的随机修改对照；在我们检索到的范围内，尚未看到这一设定的工作。

## 2.4 评估中的数据问题

评论水军数据的标签往往不是人工核实的真相。Yelp 数据集的标签来自平台过滤器[3]；用合成注入构造评测数据的做法早已有之，Sun 等即通过合成刷评来评价防御方法[19]。Ranjan 与 Dwivedi 指出，大模型假评论检测中的数据泄漏会抬高结果，并构建了无泄漏的划分[20]。本文关注另一类问题：账号活跃度与标签的关联。在 FraudSquad 上，被接管账号按活跃度选取[6]，评论数本身即可区分正负账号；在 Yelp 上，被过滤的账号多为评论很少的账号，方向正好相反。在我们检索到的范围内，尚未看到对这一现象在多个数据集上进行定量比较的工作。

## 2.5 本章小结

多信号融合、大模型水军检测、评论场景的反事实解释以及"解释可被利用"均已有相关工作，本文不在这些方面主张新颖性。本文的不同之处在于：在统一的账号级评估下检验经典无监督方法；用已知的行为变化检验反事实解释；在评论水军场景下比较依据解释的规避在多种检测器之间的迁移；并以评论数参照量化活跃度捷径。

## 参考文献

[1] Ott M, Cardie C, Hancock J T. Estimating the Prevalence of Deception in Online Review Communities[C]//Proceedings of the 21st International Conference on World Wide Web. 2012: 201–210.

[2] Mukherjee A, Kumar A, Liu B, et al. Spotting Opinion Spammers Using Behavioral Footprints[C]//Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2013: 632–640.

[3] Mukherjee A, Venkataraman V, Liu B, et al. What Yelp Fake Review Filter Might Be Doing?[C]//Proceedings of the International AAAI Conference on Web and Social Media. 2013, 7(1): 409–418.

[4] Rayana S, Akoglu L. Collective Opinion Spam Detection: Bridging Review Networks and Metadata[C]//Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2015: 985–994.

[5] Dou Y, Liu Z, Sun L, et al. Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters[C]//Proceedings of the 29th ACM International Conference on Information & Knowledge Management. 2020: 315–324.

[6] Liu X, Xu R, Jia X, et al. Detecting LLM-Generated Spam Reviews by Integrating Language Model Embeddings and Graph Neural Network[R]. arXiv:2510.01801, 2025.

[7] Swarup S, Shrivastava D P, Thakur R. TH-GNN: Heterogeneous Temporal Graph Neural Networks for LLM-Agent Shilling Attack Detection[R]. arXiv:2608.20376, 2026.

[8] Pandi C, Kumar C V, Sumithabhashini P, et al. Hybrid GNN–LLM Model for Fake Review and Misinformation Detection[J]. Scientific Reports, 2026. DOI: 10.1038/s41598-026-79709-2.

[9] Breunig M M, Kriegel H P, Ng R T, et al. LOF: Identifying Density-Based Local Outliers[C]//Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data. 2000: 93–104.

[10] Liu F T, Ting K M, Zhou Z H. Isolation Forest[C]//Proceedings of the 8th IEEE International Conference on Data Mining. 2008: 413–422.

[11] Ester M, Kriegel H P, Sander J, et al. A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise[C]//Proceedings of the 2nd International Conference on Knowledge Discovery and Data Mining. 1996: 226–231.

[12] Blondel V D, Guillaume J L, Lambiotte R, et al. Fast Unfolding of Communities in Large Networks[J]. Journal of Statistical Mechanics: Theory and Experiment, 2008, 2008(10): P10008.

[13] Amico T, Matthews P, Krieger L, et al. DCFO: Density-Based Counterfactuals for Outliers[C]//Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 2026: 37–48.

[14] Huo C, Luo Y, Chao J, et al. Interpretable Review Spammer Group Detection Model Based on Knowledge Distillation and Counterfactual Generation[J]. Electronics, 2025, 14(6): 1086.

[15] Antwarg L, Galed C, Rokach L, et al. Evaluating Anomaly Explanations Using Ground Truth[J]. AI, 2024, 5(4): 2375–2392.

[16] Cullen M, Carrington J. Explainable Anomaly Detection Under Scrutiny: Performance, Interpretability, and Adversarial Threats[R]. SSRN, 2026. DOI: 10.2139/ssrn.6979658.

[17] Zhang Y, Yang S B, Khan A, et al. ATEX-CF: Attack-Informed Counterfactual Explanations for Graph Neural Networks[C]//International Conference on Learning Representations. 2026. arXiv:2602.06240.

[18] Artelt A, Sharma S, Lécué F, et al. The Effect of Data Poisoning on Counterfactual Explanations[J]. Information Fusion, 2026, 132: 104237.

[19] Sun H, Morales A, Yan X. Synthetic Review Spamming and Defense[C]//Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2013: 1088–1096.

[20] Ranjan H, Dwivedi S. Detecting LLM-Generated Fake Reviews: A Leakage-Free Multi-Model Framework[J]. International Journal of Engineering and Information Management, 2025, 1(4): 59–80.
