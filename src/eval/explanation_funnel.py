"""5.1 节解释实验的分阶段人数与"注入是否改变 LOF 判定"（E 组，回应审稿意见第 3 节）。

完全沿用 C 组 `src/models/multidata/explain.py` 的设置：
  - 解释人群 = 特征表中评论数 ≥ 3 且爆发性可计算的账号（接管后状态）；
  - 输入 = 七个标准化特征（特征表的 *_z 列）；LOF k=20，在解释人群上拟合；
  - 阈值 = 未接管账号分数的 95% 分位；目标 = 超阈值的被接管账号中分数最高的 20 个。
新增的检查：把某个被接管账号的特征换成"接管前"（只含真实评论）的值，用同一特征表的标准化参数，
在其余账号不变的情况下重新拟合 LOF 并与同一阈值比较——与 C 组检验反事实是否生效的方法相同。
接管前评论数不足 3 或爆发性不可计算的账号，七维特征无定义，单独计数。

用法::

    python src/eval/explanation_funnel.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features.build_feature_table import compute_account_features  # noqa: E402

DATASETS = ["fraudsquad_llama3", "fraudsquad_qwen2", "fraudsquad_qwen_dsr1"]
RAW = ["n_reviews", "active_days", "daily_avg_reviews", "max_daily_reviews",
       "burstiness", "rating_deviation", "extreme_ratio"]
HIJACKED = {"hijacked_llm", "hijacked_by_llm"}


def lof(x: np.ndarray) -> np.ndarray:
    return -LocalOutlierFactor(n_neighbors=20, algorithm="kd_tree").fit(x).negative_outlier_factor_


def analyse(ds: str, behav: pd.DataFrame, fid: pd.DataFrame) -> dict:
    f = pd.read_csv(ROOT / f"data/processed/features/feature_table_{ds}.csv", dtype={"user_id": str})
    scaler = json.loads((ROOT / f"data/processed/features/scaler_{ds}.json").read_text(encoding="utf-8"))
    hij_all = int(f["cohort"].isin(HIJACKED).sum())
    e = f.loc[(f.n_reviews >= 3) & (f.burstiness_missing == 0)].reset_index(drop=True)
    x = e[[c + "_z" for c in RAW]].to_numpy(float)
    s = lof(x)
    t = float(np.quantile(s[e.cohort == "native"], 0.95))
    hij = np.flatnonzero(e.cohort.isin(HIJACKED))
    flagged = hij[s[hij] > t]
    targets = sorted(flagged, key=lambda i: (-s[i], e.user_id[i]))[:20]

    rev = pd.read_parquet(ROOT / f"data/processed/unified/{ds}.parquet",
                          columns=["user_id", "item_id", "rating", "date", "label_source"])
    pre = compute_account_features(rev.loc[rev.label_source == "real_baseline", ["user_id", "item_id", "rating", "date"]]).set_index("user_id")
    pre.index = pre.index.astype(str)

    def pre_flag(i: int):
        p = pre.loc[e.user_id[i]]
        if p.n_reviews < 3 or pd.isna(p.burstiness):
            return None  # 接管前七维特征无定义
        z = np.array([(p[c] - scaler["features"][c]["mean"]) / scaler["features"][c]["std"] for c in RAW])
        x2 = x.copy()
        x2[i] = z
        return bool(lof(x2)[i] > t)

    pf_targets = [pre_flag(i) for i in targets]
    pf_flagged = [pre_flag(i) for i in flagged]
    name = ds.replace("fraudsquad_", "")
    c_threshold = behav.loc[(behav.dataset == ds) & (behav.method == "LOF"), "threshold"].iloc[0]
    if abs(c_threshold - t) > 1e-9:
        raise SystemExit(f"{ds}: 阈值 {t} 与 C 组 {c_threshold} 不一致，设置未能复现")
    fv = fid.set_index("dataset").loc[ds]

    def count(lst, v):
        return sum(1 for z in lst if z is v)

    return dict(
        dataset=ds, version=name, hijacked=hij_all, in_population=len(hij), flagged=len(flagged),
        flagged_pre_yes=count(pf_flagged, True), flagged_pre_no=count(pf_flagged, False),
        flagged_pre_undef=count(pf_flagged, None),
        targets=len(targets), targets_pre_yes=count(pf_targets, True),
        targets_pre_no=count(pf_targets, False), targets_pre_undef=count(pf_targets, None),
        dcfo_valid=int(fv["valid"]), threshold=t,
        target_ids=",".join(e.user_id[i] for i in targets),
    )


def main() -> int:
    behav = pd.read_csv(ROOT / "results/c_nov12/behavior_controls.csv")
    fid = pd.read_csv(ROOT / "results/c_nov12/fidelity.csv")
    rows = [analyse(ds, behav, fid) for ds in DATASETS]
    df = pd.DataFrame(rows)
    ids = [set(s.split(",")) for s in df.target_ids]
    union = set().union(*ids)
    tbl = "\n".join(
        f"| {r.version} | {r.hijacked:,} | {r.in_population:,} | {r.flagged} | "
        f"{r.flagged_pre_yes} / {r.flagged_pre_no} / {r.flagged_pre_undef} | {r.targets} | "
        f"{r.targets_pre_yes} / {r.targets_pre_no} / {r.targets_pre_undef} | {r.dcfo_valid} |"
        for r in df.itertuples())
    md = f"""# 解释实验分阶段人数与注入对 LOF 判定的影响

> 由 `python src/eval/explanation_funnel.py` 生成，设置与 C 组 `src/models/multidata/explain.py` 相同
> （解释人群：评论数 ≥ 3 且爆发性可计算；七维标准化特征；LOF k=20；阈值为未接管账号分数的 95% 分位）。
> "接管前是否已超阈值"：把该账号换成只含真实评论时的特征（同一标准化参数），其余账号不变，
> 重新拟合 LOF 后与同一阈值比较（阈值与 C 组 `behavior_controls.csv` 逐位一致，脚本会核对）。三个数依次为"是 / 否 / 接管前特征无定义（评论不足 3 条或爆发性不可计算）"。

| 版本 | 被接管账号 | 进入解释人群 | 接管后超阈值 | 其中接管前已超阈值（是 / 否 / 无定义） | 选为目标（Top-20） | 目标中接管前已超阈值（是 / 否 / 无定义） | DCFO 有效解释 |
|---|---:|---:|---:|---|---:|---|---:|
{tbl}

"否"的账号才是"生成评论使其由正常变为异常"的账号；对"是"的账号，LOF 报警在注入前就已存在，
其反事实解释与"接管前 − 接管后"方向的一致性，不能理解为解释找到了报警原因。

三个版本的 60 个目标是"账号—版本案例"，去重后为 {len(union)} 个不同账号
（Llama3 与 Qwen2 共有 {len(ids[0] & ids[1])} 个，Llama3 与 Qwen-DSR1 共有 {len(ids[0] & ids[2])} 个，
Qwen2 与 Qwen-DSR1 共有 {len(ids[1] & ids[2])} 个）。
"""
    out = ROOT / "results" / "explanation_funnel"
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(df.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
