"""Fixed-budget offline comparison on the saved DCFO evaluation cases."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from detect import D, db, frame, read_scaler
from explain import data, score
from validate import RAW, SETS, SHAS, agg, events

METHODS = ["LOF", "iForest", "DBSCAN-core-distance"]


def proposed_edits(real, generated, jobs, directions):
    """One category attempt per eligible account, at most its existing fake rows."""
    edited = generated.copy()
    for job, direction in zip(jobs, directions):
        top = int(np.argmax(np.abs(direction)))
        indices = generated.index[generated.user.eq(job["uid"])]
        history = real.loc[real.user.eq(job["uid"])].sort_values("dt")
        if not 1 <= len(indices) <= 2:
            raise ValueError("Expected one or two synthetic events for an account")
        if top in (5, 6):
            edited.loc[indices, "star"] = float(history.star.mode().iloc[0])
        elif top in (1, 2, 3, 4):
            positions = [len(history) // 3, 2 * len(history) // 3][:len(indices)]
            edited.loc[indices, "dt"] = history.dt.iloc[positions].values
    return edited


def replay(real, generated, jobs, directions, original, users):
    edited = proposed_edits(real, generated, jobs, directions)
    trial = agg(pd.concat([real, edited], ignore_index=True)).loc[users]
    for job, direction in zip(jobs, directions):
        index = job["i"]
        top = int(np.argmax(np.abs(direction)))
        movement = trial.iloc[index, top] - original.iloc[index, top]
        if not movement * direction[top] > 0:
            rows = edited.index[edited.user.eq(job["uid"])]
            edited.loc[rows, ["star", "dt"]] = generated.loc[rows, ["star", "dt"]]
    post = agg(pd.concat([real, edited], ignore_index=True)).loc[users]
    altered = edited.star.ne(generated.star) | edited.dt.ne(generated.dt)
    changed_users = set(edited.loc[altered, "user"])
    confirmed = sum(
        (post.iloc[job["i"], int(np.argmax(np.abs(direction)))]
         - original.iloc[job["i"], int(np.argmax(np.abs(direction)))])
        * direction[int(np.argmax(np.abs(direction)))] > 0
        for job, direction in zip(jobs, directions)
        if job["uid"] in changed_users
    )
    return post, changed_users, int(altered.sum()), int(confirmed)


def scores(matrix):
    forest = IsolationForest(
        n_estimators=200, max_samples=256, random_state=42, n_jobs=2
    ).fit(matrix)
    return [score(matrix), -forest.score_samples(matrix), db(matrix)[0]]


def run(output, repeats, seed):
    output.mkdir(parents=True, exist_ok=True)
    jobs_all = json.loads((D / "targets.json").read_text())
    real = events("amazon_2022_5core.csv.zip", SHAS[0])
    rows = []
    provenance = {}
    for dataset_index, (suffix, filename) in enumerate(SETS.items()):
        dataset = "fraudsquad_" + suffix
        generated = events("reviews_from_" + filename + ".csv", SHAS[dataset_index + 1])
        accounts, matrix = data(dataset)
        original = agg(pd.concat([real, generated], ignore_index=True)).loc[accounts.user_id]
        np.testing.assert_allclose(original.values, accounts[RAW].values, atol=1e-5)
        selected = [job for job in jobs_all if job["ds"] == dataset]
        jobs, dcfo = [], []
        for job in selected:
            result = json.loads((D / "cases" / f"{dataset}_{job['i']}.json").read_text())
            if accounts.iloc[job["i"]].user_id != job["uid"]:
                raise ValueError("Saved case does not match input account")
            if result["status"] == "valid":
                jobs.append(job)
                dcfo.append(result["delta"])
        scaler = read_scaler(dataset)["features"]
        deviations = np.array([scaler[column]["std"] for column in RAW])
        all_accounts, source_hash = frame(dataset)
        missing_fill = all_accounts.loc[all_accounts.burstiness_missing.eq(1), "burstiness_z"].iloc[0]
        before_scores = scores(np.column_stack([matrix, np.zeros(len(matrix))]))
        normal = accounts.cohort.eq("native").values
        thresholds = [float(np.quantile(values[normal], 0.95)) for values in before_scores]
        indices = [job["i"] for job in jobs]
        rng = np.random.default_rng(np.random.SeedSequence([seed, dataset_index]))
        for iteration in range(repeats + 1):
            # Every arm has exactly the same eligible accounts and attempt cap.
            # Isotropic directions give a uniform random top feature and sign.
            arm = "DCFO" if iteration == 0 else "random_direction"
            directions = np.asarray(dcfo) if iteration == 0 else rng.normal(size=(len(jobs), len(RAW)))
            post, changed_users, changed_events, confirmed = replay(
                real, generated, jobs, directions, original, accounts.user_id
            )
            post_matrix = matrix + (post.values - original.values) / deviations
            missing = np.isnan(post_matrix[:, 4])
            post_matrix[missing, 4] = missing_fill
            post_scores = scores(np.column_stack([post_matrix, missing.astype(float)]))
            changed = np.array([job["uid"] in changed_users for job in jobs])
            for method, before, after, threshold in zip(METHODS, before_scores, post_scores, thresholds):
                pre = before[indices] > threshold
                current = after[indices] > threshold
                rows.append(dict(
                    dataset=dataset, arm=arm, replicate=iteration, method=method,
                    eligible=len(jobs), attempts=len(jobs), changed_accounts=int(changed.sum()),
                    changed_events=changed_events, direction_confirmed=confirmed,
                    before=int(pre.sum()), after=int(current.sum()),
                    retained=int((pre & current).sum()), lost=int((pre & ~current).sum()),
                    new_flags=int((~pre & current).sum()), threshold=threshold,
                    changed_before=int((pre & changed).sum()),
                    changed_retained=int((pre & current & changed).sum()),
                ))
            print(dataset, arm, iteration, "edited", len(changed_users), flush=True)
        provenance[dataset] = source_hash
        temporary = output / "behavior_controls.tmp"
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(output / "behavior_controls.csv")
    config = dict(
        seed=seed, random_repeats=repeats, input_sha256=provenance,
        targets_sha256=hashlib.sha256((D / "targets.json").read_bytes()).hexdigest(),
        eligible="saved DCFO-valid cases, shared between arms",
        budget="one preassigned category attempt per account, at most two existing synthetic events",
        actual_cost="reported separately, including zero-effect attempts",
        selection="LOF Top-20 per generation model, then fixed original validity mask",
    )
    (output / "behavior_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    run(args.output, args.repeats, args.seed)
