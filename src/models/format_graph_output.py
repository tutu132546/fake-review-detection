import pandas as pd
import os
import glob

# 确保结果目录存在
os.makedirs('results/final_submission', exist_ok=True)
all_data = []

# 遍历之前跑出来的 5 个图分数表
for file in glob.glob('results/graph_scores/*_graph_scores.csv'):
    ds_name = os.path.basename(file).replace('_graph_scores.csv', '')
    df = pd.read_csv(file)
    
    # 按照格式组装
    formatted_df = pd.DataFrame({
        'dataset': ds_name,
        'method': 'Louvain_Graph',  # 方法名
        'account_id': df['user_id'].astype(str), # 账号ID
        'score': df['graph_score'], # 分数越高越可疑
        'needs_labels': 0 # 图算法是无监督的
    })
    all_data.append(formatted_df)

# 合并成一个总表
if all_data:
    final_graph_df = pd.concat(all_data, ignore_index=True)
    final_graph_df.to_csv('results/final_submission/graph_baselines.csv', index=False)
    print("✅ 图算法格式转换完成，已保存至 results/final_submission/graph_baselines.csv")