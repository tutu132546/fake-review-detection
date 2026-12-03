import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.data.load import load_dataset
from src.eval.splits import load_split, read_manifest

def run_tfidf(ds_name):
    print(f"\n========== 正在跑 TF-IDF 基线: {ds_name} ==========")
    
    try:
        # 必须带上 date 和 review_id，否则 load_dataset 内部排序会报错
        df = load_dataset(ds_name, columns=['user_id', 'label', 'text', 'date', 'review_id'], with_text=True)
    except Exception as e:
        print(f"读取失败: {e}")
        return
        
    df['user_id'] = df['user_id'].astype(str)
    df['text'] = df['text'].fillna('')
    
    # 读取统一划分
    try:
        split = load_split(ds_name)
    except Exception as e:
        print(f"获取划分失败（请确认是否已运行 splits.py）: {e}")
        return
        
    # 合并划分名单
    df = df.merge(split[['account_id', 'split']], left_on='user_id', right_on='account_id')
    
    tr = df[df.split == 'train']
    te = df[df.split == 'test']
    
    if len(tr) == 0 or len(te) == 0:
        print("训练集或测试集为空，跳过。")
        return

    # 模型参数
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(max_iter=1000, class_weight='balanced')
    
    print(f"正在训练模型 (训练集大小: {len(tr)}, 测试集大小: {len(te)})...")
    clf.fit(vec.fit_transform(tr.text), tr.label)
    score = clf.predict_proba(vec.transform(te.text))[:, 1]
    
    # 获取摘要
    digest = read_manifest().set_index('dataset').loc[ds_name, 'digest']
    
    out = pd.DataFrame({
        'dataset': ds_name, 
        'method': 'TF-IDF_LR', 
        'account_id': te.user_id.values,
        'score': score, 
        'needs_labels': 1, 
        'split_digest': digest
    })
    
    # 保存结果
    os.makedirs('results/final_submission', exist_ok=True)
    file_path = 'results/final_submission/text_baselines.csv'
    # 每次运行开头会先删掉旧文件（见 __main__），这里按数据集依次追加
    file_mode = 'a' if os.path.exists(file_path) else 'w'
    header = (file_mode == 'w')
    
    out.to_csv(file_path, mode=file_mode, header=header, index=False)
    print(f"✅ {ds_name} 跑完，追加至: {file_path}")

if __name__ == "__main__":
    # 先删旧文件：重跑不会重复写入，多个数据集也不会互相覆盖
    old_file = 'results/final_submission/text_baselines.csv'
    if os.path.exists(old_file):
        os.remove(old_file)
    # 加上 YelpNYC
    for ds in ['yelpnyc', 'yelpzip', 'fraudsquad_llama3', 'fraudsquad_qwen2', 'fraudsquad_qwen_dsr1']: 
        run_tfidf(ds)