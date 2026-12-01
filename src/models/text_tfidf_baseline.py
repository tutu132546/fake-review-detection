import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.data.load import load_dataset

def run_tfidf(ds_name):
    print(f"\n========== 正在跑 TF-IDF 基线: {ds_name} ==========")
    if ds_name == 'yelpchi':
        print("YelpChi 无文本，跳过。")
        return
        
    try:
        df = load_dataset(ds_name, columns=['user_id', 'label', 'text', 'date', 'review_id'], with_text=True)
    except Exception as e:
        print(f"读取失败: {e}")
        return
        
    # 提取账号级（去重，取每个用户的第一条评论），并去除空值
    df = df.drop_duplicates(subset=['user_id'])
    df = df.dropna(subset=['text', 'label'])
    
    X = df['text']
    y = df['label']
    
    if len(y.unique()) < 2:
        print("标签只有一类，无法计算AUC，跳过。")
        return

    # 70/30 划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # TF-IDF 向量化
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # 逻辑回归训练
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_vec, y_train)
    
    # 算 AUC
    y_pred_proba = clf.predict_proba(X_test_vec)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"✅ {ds_name} 纯文本 TF-IDF + LR 的测试集 AUC: {auc:.4f}")
    
    os.makedirs('results/final_submission', exist_ok=True)
    
    # 获取测试集的 user_id
    test_user_ids = df.loc[X_test.index, 'user_id'].astype(str).values
    
    submission_df = pd.DataFrame({
        'dataset': ds_name,
        'method': 'TF-IDF_LR',
        'account_id': test_user_ids,
        'score': y_pred_proba,
        'needs_labels': 1  # 有监督方法
    })
    
    file_path = 'results/final_submission/text_baselines.csv'
    # 判断文件是否存在，决定是追加还是新建
    file_mode = 'a' if os.path.exists(file_path) else 'w'
    header = (file_mode == 'w')
    
    submission_df.to_csv(file_path, mode=file_mode, header=header, index=False)
    print(f"✅ {ds_name} 格式化预测已追加至: {file_path}")

if __name__ == "__main__":
    for ds in ['yelpzip', 'fraudsquad_llama3', 'fraudsquad_qwen2', 'fraudsquad_qwen_dsr1']: 
        run_tfidf(ds)