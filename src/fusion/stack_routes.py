"""三路证据融合：行为（LOF/iForest/DBSCAN 最近核心点距离）、群组（用户-商品共评图）、文本（TF-IDF）。

各路先各自打分，再用训练账号的标签学习一个逻辑回归把分数合起来，在统一测试集上评估。
用法：python src/fusion/stack_routes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KDTree, LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
from splits import load_split  # noqa: E402

Z = ["n_reviews_z", "active_days_z", "daily_avg_reviews_z", "max_daily_reviews_z",
     "burstiness_z", "rating_deviation_z", "extreme_ratio_z"]
DATASETS = ["yelpchi", "fraudsquad_llama3", "fraudsquad_qwen2", "fraudsquad_qwen_dsr1"]
ITEM_CAP, MIN_W = 500, 2


def behavior(d: pd.DataFrame) -> pd.DataFrame:
    X = np.nan_to_num(np.c_[d[Z].to_numpy(float), d["burstiness_missing"].to_numpy(float)])
    # 三个检测器的参数与 5.1 节（src/models/multidata/detect.py）一致
    lof = LocalOutlierFactor(n_neighbors=20, algorithm="kd_tree").fit(X)
    iso = IsolationForest(n_estimators=200, max_samples=256, random_state=42).fit(X)
    return pd.DataFrame({"lof": -lof.negative_outlier_factor_, "iforest": -iso.score_samples(X),
                         "dbscan_core": dbscan_core_distance(X)}, index=d.index)


def dbscan_core_distance(x: np.ndarray) -> np.ndarray:
    """与 5.1 节相同：DBSCAN(eps=0.5, min_samples=5) 按重复样本加权拟合，取到最近核心样本的距离。"""
    unique, inverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    model = DBSCAN(eps=0.5, min_samples=5, algorithm="kd_tree").fit(unique, sample_weight=counts)
    core = unique[model.core_sample_indices_]
    return KDTree(core).query(x, k=1)[0].ravel() if len(core) else np.ones(len(x))


def group(rv: pd.DataFrame, users: pd.Index) -> pd.DataFrame:
    rv = rv.drop_duplicates(["user_id", "item_id"])
    sz = rv.groupby("item_id")["user_id"].transform("size")
    rv = rv[sz <= ITEM_CAP]
    ui = pd.Index(users)
    r = ui.get_indexer(rv["user_id"])
    keep = r >= 0
    c = pd.factorize(rv["item_id"][keep])[0]
    B = sp.csr_matrix((np.ones(keep.sum()), (r[keep], c)), shape=(len(ui), c.max() + 1))
    C = (B @ B.T).tocsr()
    C.setdiag(0); C.eliminate_zeros()
    strong = C.multiply(C >= MIN_W).tocsr()
    return pd.DataFrame({"group_deg": np.diff(strong.indptr),
                         "group_maxw": np.asarray(C.max(axis=1).todense()).ravel(),
                         "group_any": np.diff(C.indptr)}, index=users)


def text_scores(rv: pd.DataFrame, d: pd.DataFrame, tr: np.ndarray) -> np.ndarray:
    doc = rv.groupby("user_id")["text"].apply(lambda s: " ".join(map(str, s)))
    docs = doc.reindex(d["user_id"]).fillna("").to_numpy()
    y = d["account_is_fake"].to_numpy()
    out = np.zeros(len(d))
    mk = lambda: make_pipeline(TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                               LogisticRegression(max_iter=1000, class_weight="balanced"))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y[tr]):
        m = mk().fit(docs[tr[a]], y[tr[a]]); out[tr[b]] = m.predict_proba(docs[tr[b]])[:, 1]
    te = np.setdiff1d(np.arange(len(d)), tr)
    out[te] = mk().fit(docs[tr], y[tr]).predict_proba(docs[te])[:, 1]
    return out


def auc(y, s):
    return roc_auc_score(y, s)


def run(ds: str) -> list[dict]:
    d = pd.read_csv(ROOT / f"data/processed/features/feature_table_{ds}.csv", dtype={"user_id": str})
    s = load_split(ds); s["account_id"] = s["account_id"].astype(str)
    d = d.merge(s[["account_id", "split"]], left_on="user_id", right_on="account_id", validate="1:1").reset_index(drop=True)
    rv = pd.read_parquet(ROOT / f"data/processed/unified/{ds}.parquet", columns=["user_id", "item_id", "text"])
    rv["user_id"] = rv["user_id"].astype(str)
    F = behavior(d)
    F = F.join(group(rv, pd.Index(d["user_id"])).reset_index(drop=True))
    tr = np.flatnonzero(d["split"] == "train"); te = np.flatnonzero(d["split"] == "test")
    has_text = d["text_available"].max() == 1
    if has_text:
        F["text"] = text_scores(rv, d, tr)
    F["log_n"] = np.log1p(d["n_reviews"])
    y = d["account_is_fake"].to_numpy()
    F.assign(user_id=d["user_id"], split=d["split"], y=y).to_csv(ROOT / f"results/fusion/scores_{ds}.csv.gz", index=False)

    rows = []
    for col in F.columns:
        rows.append(dict(dataset=ds, method=f"单路:{col}", auc=auc(y[te], F[col].to_numpy()[te])))
    sets = {"行为三法": ["lof", "iforest", "dbscan_core"],
            "群组": ["group_deg", "group_maxw", "group_any"],
            "行为+群组": ["lof", "iforest", "dbscan_core", "group_deg", "group_maxw", "group_any"]}
    if has_text:
        sets["行为+群组+文本"] = sets["行为+群组"] + ["text"]
        sets["文本"] = ["text"]
    for name, cols in sets.items():
        X = F[cols].to_numpy(float)
        for mn, m in {"LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
                      "GBDT": HistGradientBoostingClassifier(random_state=0)}.items():
            m.fit(X[tr], y[tr])
            rows.append(dict(dataset=ds, method=f"融合[{mn}]:{name}", auc=auc(y[te], m.predict_proba(X[te])[:, 1])))
    return rows


if __name__ == "__main__":
    (ROOT / "results/fusion").mkdir(parents=True, exist_ok=True)
    allr = []
    for ds in (sys.argv[1:] or DATASETS):
        r = run(ds); allr += r
        print(pd.DataFrame(r).to_string(index=False), flush=True)
    pd.DataFrame(allr).to_csv(ROOT / "results/fusion/fusion_auc.csv", index=False)
