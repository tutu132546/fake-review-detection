import networkx as nx
import community as community_louvain
from networkx.algorithms import bipartite
import pandas as pd
import os
import sys

# 确保能 import 到 src/data
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.data.load import available_datasets, load_dataset

def run_graph_for_dataset(ds_name):
    print(f"\n========== 正在处理数据集: {ds_name} ==========")
    try:
        df = load_dataset(ds_name, columns=['user_id', 'item_id', 'label', 'date', 'review_id'], with_text=False)
    except Exception as e:
        print(f"读取 {ds_name} 失败: {e}")
        return None

    # 1. 构建二部图
    B = nx.Graph()
    B.add_edges_from(zip(df['user_id'], df['item_id']))
    
    # 2. 过滤超级节点 (阈值500)
    MAX_ITEM_DEGREE = 500
    items = set(df['item_id'])
    super_nodes = [node for node in items if B.degree(node) > MAX_ITEM_DEGREE]
    B.remove_nodes_from(super_nodes)
    
    users = [u for u in df['user_id'].unique() if B.has_node(u)]
    
    if len(users) == 0 or B.number_of_edges() == 0:
        print("过滤后无有效边，跳过。")
        return None
        
    G_user = bipartite.weighted_projected_graph(B, users)
    edges_to_remove = [(u, v) for u, v, d in G_user.edges(data=True) if d['weight'] < 2]
    G_user.remove_edges_from(edges_to_remove)
    
    if G_user.number_of_edges() == 0:
        print("无强关联边，跳过。")
        return None

    partition = community_louvain.best_partition(G_user, random_state=42)
    result_df = pd.DataFrame(list(partition.items()), columns=['user_id', 'group_id'])
    
    # 3. 打分
    group_sizes = result_df['group_id'].value_counts().to_dict()
    user_degrees = dict(G_user.degree())
    result_df['degree'] = result_df['user_id'].map(user_degrees).fillna(0)
    result_df['group_size'] = result_df['group_id'].map(group_sizes).fillna(1)
    result_df['graph_score'] = result_df['degree'] / result_df['group_size']
    
    max_score = result_df['graph_score'].max()
    if max_score > 0:
        result_df['graph_score'] = result_df['graph_score'] / max_score
        
    result_df = result_df.drop(columns=['degree', 'group_size'])
    result_df = result_df.sort_values(by='graph_score', ascending=False)
    
    # 4. 保存结果
    os.makedirs('results/graph_scores', exist_ok=True)
    save_path = f'results/graph_scores/{ds_name}_graph_scores.csv'
    result_df.to_csv(save_path, index=False)
    print(f"✅ {ds_name} 跑完，结果保存至: {save_path}")
    return result_df

if __name__ == "__main__":
    # 自动获取已生成的数据集
    datasets = available_datasets()
    print(f"发现以下数据集: {datasets}")
    
    for ds in datasets:
        # 跳过合并视图，因为它包含了三个模型的数据，会重复计算
        if ds == 'fraudsquad_amazon': 
            continue
        run_graph_for_dataset(ds)