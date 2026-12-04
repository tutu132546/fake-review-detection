"""Compare saved DCFO directions with label-free direction controls.

The primary comparison uses exactly the cases with saved valid DCFO output.
The supplemental comparison uses all original targets and contains controls only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def direction_metrics(directions, truth):
    """Match validate.py's ranking, missing-truth and strict sign conventions."""
    directions = np.asarray(directions, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if directions.shape[-2:] != truth.shape or not np.isfinite(directions).all():
        raise ValueError("Directions must be finite and align with truth rows and columns")
    known = np.isfinite(truth)
    if not known.any(axis=1).all():
        raise ValueError("Every target needs at least one known truth dimension")
    truth_top = np.argmax(np.where(known, np.abs(truth), -1), axis=1)
    suggested_top = np.argmax(np.abs(directions), axis=-1)
    top1 = suggested_top == truth_top
    safe_truth = np.where(known, truth, 0)
    selected_truth = np.take_along_axis(
        np.broadcast_to(safe_truth, directions.shape), suggested_top[..., None], axis=-1
    )[..., 0]
    selected_direction = np.take_along_axis(
        directions, suggested_top[..., None], axis=-1
    )[..., 0]
    signed = selected_direction * selected_truth > 0
    masked_direction = np.where(known, directions, 0)
    denominator = np.linalg.norm(masked_direction, axis=-1) * np.linalg.norm(
        safe_truth, axis=-1
    )
    cosine = np.divide(
        np.sum(masked_direction * safe_truth, axis=-1),
        denominator,
        out=np.full_like(denominator, np.nan),
        where=denominator > 0,
    )
    return {"top1": top1, "direction": signed, "cosine": cosine}


def neighbor_directions(features, target_indices, scores, threshold, neighbors):
    """Point toward the nearest model-normal neighbors' mean in z-score space."""
    normal_indices = np.flatnonzero(scores <= threshold)
    output = []
    for target in target_indices:
        candidates = normal_indices[normal_indices != target]
        if len(candidates) < neighbors:
            raise ValueError("Too few model-normal neighbors")
        distances = np.sum((features[candidates] - features[target]) ** 2, axis=1)
        # Input rows have stable string-ID order, which also breaks distance ties.
        closest = candidates[np.argsort(distances, kind="stable")[:neighbors]]
        output.append(features[closest].mean(axis=0) - features[target])
    return np.asarray(output), len(normal_indices)


def atomic_csv(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def summarize(dataset, scope, method, metrics):
    rows = []
    for metric, values in metrics.items():
        values = np.asarray(values, dtype=float)
        randomized = values.ndim == 2
        means = np.nanmean(values, axis=-1) if randomized else np.nanmean(values)
        means = np.atleast_1d(means)
        rows.append({
            "dataset": dataset,
            "scope": scope,
            "method": method,
            "metric": metric,
            "n": values.shape[-1],
            "repetitions": len(means),
            "mean": float(np.mean(means)),
            "random_p025": float(np.quantile(means, 0.025)) if randomized else None,
            "random_p975": float(np.quantile(means, 0.975)) if randomized else None,
            "defined_cases": int(np.isfinite(values).sum(axis=-1).min()),
        })
    return rows


def check_saved_fidelity(dataset, metrics, expected):
    row = expected.loc[dataset]
    if len(metrics["top1"]) != row.valid:
        raise ValueError("Saved valid count changed")
    if metrics["top1"].sum() != row.top1 or metrics["direction"].sum() != row.direction:
        raise ValueError("DCFO fidelity counts differ from original report")
    np.testing.assert_allclose(np.nanmean(metrics["cosine"]), row.mean_cos, atol=1e-12)


def run(output, repeats=1000, seed=42):
    # Imports are delayed so mathematical checks need no data files or environment.
    from detect import D, frame, read_scaler_bytes
    from explain import data, score
    from validate import RAW, SETS, SHAS, agg, events

    output.mkdir(parents=True, exist_ok=True)
    target_bytes = (D / "targets.json").read_bytes()
    jobs = json.loads(target_bytes)
    expected = pd.read_csv(D / "fidelity.csv").set_index("dataset")
    real = events("amazon_2022_5core.csv.zip", SHAS[0])
    before = agg(real)
    summaries = []
    differences = []
    details = []
    random_runs = []
    manifest = {
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": seed,
        "random_repetitions": repeats,
        "random_distribution": "independent isotropic Gaussian unit vectors in 7 z dimensions",
        "targets_sha256": hashlib.sha256(target_bytes).hexdigest(),
        "official_event_git_blob_sha1": SHAS,
        "primary_scope": "same saved valid DCFO cases, no reselection",
        "supplement_scope": "all original targets, baseline directions only",
        "normal_pool": "same cohort LOF score <= original saved threshold, target excluded",
        "neighbor_count": 20,
        "neighbor_sensitivity_count": 1,
        "tie_break": "string user ID ascending for neighbors, original feature order for Top-1",
        "uncertainty": "random-run percentile range conditional on targets, not account sampling CI",
        "baseline_validity": "directions only, LOF threshold crossing is not evaluated",
        "truth_usage": "metric calculation only, never control direction construction",
        "feature_order": RAW,
        "datasets": [],
    }
    for dataset_number, (name, source) in enumerate(SETS.items()):
        dataset = "fraudsquad_" + name
        features_frame, features = data(dataset)
        _, feature_hash = frame(dataset)
        if list(features_frame.filter(regex="_z$").columns) != [name + "_z" for name in RAW]:
            raise ValueError("Unexpected standardized feature order")
        generated = events("reviews_from_" + source + ".csv", SHAS[dataset_number + 1])
        after = agg(pd.concat([real, generated], ignore_index=True)).loc[features_frame.user_id]
        error = np.abs(after.values - features_frame[RAW].values).max(axis=0)
        if not np.all(error < 1e-5):
            raise ValueError("Event reconstruction differs from the supplied feature table")
        scaler_bytes = read_scaler_bytes(dataset)
        scaler = json.loads(scaler_bytes)["features"]
        std = np.asarray([scaler[column]["std"] for column in RAW])
        truth_all = (before.loc[features_frame.user_id].values - after.values) / std
        dataset_jobs = [job for job in jobs if job["ds"] == dataset]
        indices = np.asarray([job["i"] for job in dataset_jobs])
        thresholds = {job["threshold"] for job in dataset_jobs}
        if len(thresholds) != 1 or len(indices) != 20:
            raise ValueError("Expected 20 original targets sharing one threshold")
        threshold = thresholds.pop()
        scores = score(features)
        np.testing.assert_allclose(scores[indices], [job["before"] for job in dataset_jobs], atol=1e-12)
        cases = []
        case_hashes = {}
        for job in dataset_jobs:
            if features_frame.iloc[job["i"]].user_id != job["uid"]:
                raise ValueError("Saved target ID does not match feature row")
            path = D / "cases" / (dataset + "_" + str(job["i"]) + ".json")
            content = path.read_bytes()
            cases.append(json.loads(content))
            case_hashes[path.name] = hashlib.sha256(content).hexdigest()
        valid = np.asarray([case["status"] == "valid" for case in cases])
        truth = truth_all[indices]
        dcfo = np.asarray([case["delta"] for case in cases if case["status"] == "valid"])
        dcfo_metrics = direction_metrics(dcfo, truth[valid])
        check_saved_fidelity(dataset, dcfo_metrics, expected)
        summaries.extend(summarize(dataset, "matched_valid", "DCFO", dcfo_metrics))
        rng = np.random.default_rng(np.random.SeedSequence([seed, dataset_number]))
        random_direction = rng.normal(size=(repeats, len(indices), len(RAW)))
        random_direction /= np.linalg.norm(random_direction, axis=-1, keepdims=True)
        knn20, pool_size = neighbor_directions(features, indices, scores, threshold, 20)
        knn1, _ = neighbor_directions(features, indices, scores, threshold, 1)
        controls = {"random_direction": random_direction, "normal_centroid_k20": knn20, "normal_neighbor_k1": knn1}
        for scope, mask in [("matched_valid", valid), ("all_targets_controls", np.ones(len(indices), dtype=bool))]:
            for method, directions in controls.items():
                metrics = direction_metrics(directions[..., mask, :], truth[mask])
                summaries.extend(summarize(dataset, scope, method, metrics))
                if method == "random_direction":
                    for metric, values in metrics.items():
                        means = np.nanmean(values, axis=-1)
                        random_runs.extend({"dataset": dataset, "scope": scope, "metric": metric, "repeat": i, "mean": value} for i, value in enumerate(means))
                        if scope == "matched_valid":
                            observed = float(np.nanmean(dcfo_metrics[metric]))
                            gap = observed - means
                            differences.append({
                                "dataset": dataset, "metric": metric, "n": int(valid.sum()),
                                "dcfo": observed, "random_mean": float(means.mean()),
                                "dcfo_minus_random_mean": float(gap.mean()),
                                "gap_random_p025": float(np.quantile(gap, 0.025)),
                                "gap_random_p975": float(np.quantile(gap, 0.975)),
                                "random_fraction_ge_dcfo": float(np.mean(means >= observed)),
                            })
                else:
                    for position, job in enumerate(np.asarray(dataset_jobs, dtype=object)[mask]):
                        details.append({"dataset": dataset, "scope": scope, "method": method, "user_id": job["uid"], **{metric: values[position] for metric, values in metrics.items()}})
        for position, job in enumerate(np.asarray(dataset_jobs, dtype=object)[valid]):
            details.append({"dataset": dataset, "scope": "matched_valid", "method": "DCFO", "user_id": job["uid"], **{metric: values[position] for metric, values in dcfo_metrics.items()}})
        manifest["datasets"].append({
            "dataset": dataset, "feature_sha256": feature_hash,
            "scaler_sha256": hashlib.sha256(scaler_bytes).hexdigest(),
            "selected": len(indices), "dcfo_valid": int(valid.sum()),
            "model_normal_pool_size": pool_size, "threshold": threshold,
            "max_reconstruction_error": error.tolist(), "cases_sha256": case_hashes,
        })
        print(dataset, "controls verified", int(valid.sum()), "/", len(indices), flush=True)
    atomic_csv(pd.DataFrame(summaries), output / "explanation_controls.csv")
    atomic_csv(pd.DataFrame(differences), output / "dcfo_random_differences.csv")
    atomic_csv(pd.DataFrame(random_runs), output / "random_repetitions.csv")
    atomic_csv(pd.DataFrame(details), output / "directions_local.csv")
    path = output / "controls_manifest.json"
    path.with_suffix(".json.tmp").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    path.with_suffix(".json.tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 100:
        parser.error("Use at least 100 random repetitions")
    run(args.output.resolve(), args.repeats, args.seed)
