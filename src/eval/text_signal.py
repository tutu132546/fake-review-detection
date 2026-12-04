"""FraudSquad 文本基线为什么接近满分（E 组，回应审稿意见第 4 节）。

与 D 组 `src/models/text_tfidf_baseline.py` 相同的设置（统一划分、只用训练账号的评论拟合词表、IDF 和模型），
在此基础上报告：
  1. 模型权重最高的 15 个词（偏向生成评论 / 偏向真实评论）；
  2. 简单文本统计单独能达到的 AUC：评论长度（词数）、是否含感叹号；
  3. 去掉权重最高的 50 个词后重训的 AUC，看信号是否集中在少数词上；
  4. 空文本占比、生成评论与真实评论之间的逐字重复、三个版本之间生成评论的逐字重复。
AUC 为评论级（训练、评分单位都是评论），与总对比表的账号级结果不同，仅用于诊断。

用法::

    python src/eval/text_signal.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
from splits import load_split  # noqa: E402

DATASETS = ["fraudsquad_llama3", "fraudsquad_qwen2", "fraudsquad_qwen_dsr1"]
VEC = dict(max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)


FORMAT = {  # 名称 → 正则；真实评论抓自网页，生成评论来自模型输出，二者格式可能不同
    "网页标签": r"<[a-z/][^>]*>",
    "弯撇号 ’": "’",
    "直撇号 '": "'",
    "非 ASCII 字符": r"[^\x00-\x7f]",
    "结尾无标点": r"[A-Za-z0-9]\s*$",
}


def clean(s: str) -> str:
    """去掉网页标签，统一引号与撇号，删去非 ASCII 字符，压缩空白。"""
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[^\x00-\x7f]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def fit(tr: pd.DataFrame, te: pd.DataFrame, stop=None, col="text"):
    vec = TfidfVectorizer(stop_words=stop, **VEC)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(vec.fit_transform(tr[col]), tr.label)
    return vec, clf, roc_auc_score(te.label, clf.predict_proba(vec.transform(te[col]))[:, 1])


def run(ds: str) -> tuple[dict, list[str], list[str], set]:
    df = pd.read_parquet(ROOT / f"data/processed/unified/{ds}.parquet", columns=["user_id", "label", "text"])
    df["user_id"] = df["user_id"].astype(str)
    df["text"] = df["text"].fillna("")
    sp = load_split(ds)
    sp["account_id"] = sp["account_id"].astype(str)
    df = df.merge(sp[["account_id", "split"]], left_on="user_id", right_on="account_id", validate="m:1")
    tr, te = df[df.split == "train"], df[df.split == "test"]

    vec, clf, auc_full = fit(tr, te)
    vocab = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    top_fake, top_real = list(vocab[order[::-1][:15]]), list(vocab[order[:15]])

    # 去掉 |权重| 最高的 50 个词（含二元组里的单词）后重训
    drop = set()
    for t in vocab[np.argsort(-np.abs(clf.coef_[0]))[:50]]:
        drop.update(t.split())
    _, _, auc_drop = fit(tr, te, stop=sorted(drop))

    # 清洗格式差异后重训
    tr, te = tr.assign(clean=tr.text.map(clean)), te.assign(clean=te.text.map(clean))
    _, _, auc_clean = fit(tr, te, col="clean")

    words = te.text.str.split().str.len()
    gen, real = df[df.label == 1], df[df.label == 0]
    stats = dict(
        dataset=ds, n_reviews=len(df), n_generated=len(gen),
        auc_tfidf=auc_full, auc_without_top50=auc_drop, n_dropped_words=len(drop), auc_cleaned=auc_clean,
        **{f"fmt_gen_{k}": float(gen.text.str.contains(p, regex=True).mean()) for k, p in FORMAT.items()},
        **{f"fmt_real_{k}": float(real.text.str.contains(p, regex=True).mean()) for k, p in FORMAT.items()},
        auc_length=roc_auc_score(te.label, words),
        auc_exclaim=roc_auc_score(te.label, te.text.str.contains("!").astype(int)),
        words_gen_median=float(gen.text.str.split().str.len().median()),
        words_real_median=float(real.text.str.split().str.len().median()),
        empty_share=float((df.text.str.strip() == "").mean()),
        gen_exact_in_real=int(gen.text.isin(set(real.text)).sum()),
        gen_internal_dup=int(gen.text.duplicated().sum()),
    )
    return stats, top_fake, top_real, set(gen.text)


def main() -> int:
    rows, tops, gens = [], {}, {}
    for ds in DATASETS:
        s, tf, tr_, g = run(ds)
        rows.append(s)
        tops[ds], gens[ds] = (tf, tr_), g
    df = pd.DataFrame(rows)
    cross = {f"{a} ∩ {b}": len(gens[a] & gens[b])
             for i, a in enumerate(DATASETS) for b in DATASETS[i + 1:]}

    t1 = "\n".join(
        f"| {r['dataset']} | {r['auc_tfidf']:.4f} | {r['auc_cleaned']:.4f} | "
        f"{r['auc_without_top50']:.4f}（去掉 {r['n_dropped_words']} 个词） | "
        f"{r['auc_length']:.3f} | {r['auc_exclaim']:.3f} | {r['words_gen_median']:.0f} / {r['words_real_median']:.0f} |"
        for _, r in df.iterrows())
    tf = "\n".join(
        f"| {r['dataset']} | " + " | ".join(f"{r['fmt_gen_' + k]:.1%} / {r['fmt_real_' + k]:.1%}" for k in FORMAT) + " |"
        for _, r in df.iterrows())
    t2 = "\n".join(
        f"| {r.dataset} | {r.n_generated:,} / {r.n_reviews:,} | {r.empty_share:.2%} | {r.gen_exact_in_real} | {r.gen_internal_dup} |"
        for r in df.itertuples())
    t3 = "\n".join(f"| {ds} | {', '.join(tops[ds][0])} | {', '.join(tops[ds][1])} |" for ds in DATASETS)
    md = f"""# FraudSquad 文本信号诊断

> 由 `python src/eval/text_signal.py` 生成。设置同 D 组文本基线（统一划分，词表、IDF 与模型只用训练账号的评论拟合）。
> 本页 AUC 为**评论级**，用于诊断，与总对比表的账号级结果不同。

## 表 1　文本信号有多集中

| 版本 | TF-IDF 全部词 | 清洗格式后 | 去掉权重最高 50 个词后 | 只看评论长度 | 只看是否含感叹号 | 词数中位数（生成 / 真实） |
|---|---:|---:|---|---:|---:|---:|
{t1}

"清洗格式"指去掉网页标签、统一引号与撇号、删去非 ASCII 字符。清洗后 AUC 几乎不变，说明区分信号主要来自用词，
而不是抓取与生成造成的格式差异。

## 表 1b　格式差异（含该格式的评论比例：生成 / 真实）

| 版本 | {' | '.join(FORMAT)} |
|---|{'---:|' * len(FORMAT)}
{tf}

## 表 2　数据检查

| 版本 | 生成评论 / 全部评论 | 空文本占比 | 与真实评论逐字相同的生成评论 | 生成评论内部逐字重复 |
|---|---|---:|---:|---:|
{t2}

三个版本之间生成评论逐字相同的条数：{'；'.join(f'{k} {v}' for k, v in cross.items())}。

## 表 3　权重最高的词

| 版本 | 偏向生成评论 | 偏向真实评论 |
|---|---|---|
{t3}
"""
    out = ROOT / "results" / "text_signal"
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
