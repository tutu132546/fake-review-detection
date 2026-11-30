"""Reconstruct account features and evaluate the original offline edits."""

import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from detect import D, db, frame, read_scaler
from explain import P, data, score


RAW = [
    'n_reviews',
    'active_days',
    'daily_avg_reviews',
    'max_daily_reviews',
    'burstiness',
    'rating_deviation',
    'extreme_ratio',
]
SETS = {'llama3': 'llama3_8b', 'qwen2': 'qwen_72b', 'qwen_dsr1': 'qwen_dsr1'}
SHAS = [
    '267fd8efdeec07a29de79615453bdb9a7b364f6b',
    'b7f3527f5dd4363c891b88af67dd6510d577e033',
    '742792c762e3d1fc47af05d9a4083505101cf051',
    '5d97703d89e5b1aa976b16e44f0f26c4d91f3c15',
]


def events(name, sha):
    """Read event columns after checking the upstream Git blob hash."""
    source_dir = Path(os.getenv('C_AMAZON_DIR', str(D / 'upstream/data/Amazon')))
    candidates = [
        source_dir / name,
        D / ('real.zip' if name.endswith('.zip') else name),
    ]
    path = next(candidate for candidate in candidates if candidate.exists())
    contents = path.read_bytes()
    blob_header = b'blob ' + str(len(contents)).encode() + b'\0'
    assert hashlib.sha1(blob_header + contents).hexdigest() == sha

    read_options = {
        'usecols': ['user', 'product', 'star', 'reviewTime'],
        'dtype': {'user': str, 'product': str},
    }
    if name.endswith('.zip'):
        with zipfile.ZipFile(path) as archive:
            with archive.open('amazon_2022_5core.csv') as source:
                reviews = pd.read_csv(source, **read_options)
    else:
        reviews = pd.read_csv(path, **read_options)
    reviews['dt'] = pd.to_datetime(reviews.reviewTime, unit='s')
    return reviews


def agg(reviews):
    """Aggregate the same seven features used in the handed-off tables."""
    reviews = reviews.sort_values(['user', 'dt']).copy()
    day = reviews.dt.dt.normalize()
    users = reviews.groupby('user')
    accounts = users.size().to_frame('n_reviews')
    accounts['active_days'] = (
        day.groupby(reviews.user).max() - day.groupby(reviews.user).min()
    ).dt.days + 1
    accounts['daily_avg_reviews'] = accounts.n_reviews / accounts.active_days
    accounts['max_daily_reviews'] = (
        reviews.groupby([reviews.user, day]).size().groupby(level=0).max()
    )

    gaps = users.dt.diff().dt.total_seconds().groupby(reviews.user)
    accounts['burstiness'] = (gaps.std(ddof=0) / gaps.mean()).where(
        accounts.n_reviews >= 3
    )
    product_mean = reviews.groupby('product').star.transform('mean')
    accounts['rating_deviation'] = (
        (reviews.star - product_mean).groupby(reviews.user).mean()
    )
    accounts['extreme_ratio'] = (
        reviews.star.isin([1, 5]).groupby(reviews.user).mean()
    )
    return accounts[RAW]


def load_case(dataset, account_index):
    path = P / f'{dataset}_{account_index}.json'
    return json.loads(path.read_text())


def explanation_alignment(delta, truth):
    """Compare a proposed standardized change with the restoration direction."""
    top = int(np.argmax(abs(delta)))
    observed = np.isfinite(truth)
    truth_top = np.argmax(np.where(observed, abs(truth), -1))
    norm_product = np.linalg.norm(delta[observed]) * np.linalg.norm(truth[observed])
    cosine = None
    if norm_product:
        cosine = float(np.dot(delta[observed], truth[observed]) / norm_product)
    return {
        'top': RAW[top],
        'truth_top': RAW[truth_top],
        'match': bool(top == truth_top),
        'signed': bool(observed[top] and delta[top] * truth[top] > 0),
        'cos': cosine,
        'truth_dims': int(observed.sum()),
    }


def apply_prescribed_edit(edited, generated, real, user_id, top_feature):
    """Apply the original single edit rule to the user's generated events."""
    indices = edited.index[edited.user.eq(user_id)]
    history = real[real.user.eq(user_id)].sort_values('dt')
    assert 1 <= len(indices) <= 2
    action = 'none'
    if top_feature in ('rating_deviation', 'extreme_ratio'):
        edited.loc[indices, 'star'] = float(history.star.mode().iloc[0])
        action = 'historical_modal_rating'
    elif top_feature in (
        'active_days', 'daily_avg_reviews', 'max_daily_reviews', 'burstiness'
    ):
        positions = [len(history) // 3, 2 * len(history) // 3][:len(indices)]
        edited.loc[indices, 'dt'] = history.dt.iloc[positions].values
        action = 'historical_time_quantiles'

    changed = (
        edited.loc[indices, 'star'].ne(generated.loc[indices, 'star'])
        | edited.loc[indices, 'dt'].ne(generated.loc[indices, 'dt'])
    )
    return action, int(changed.sum())


def prepare_cases(dataset, jobs, accounts, before, after, std, real, generated):
    edited = generated.copy()
    selected = []
    rows = []
    for job in jobs:
        index = job['i']
        assert accounts.user_id[index] == job['uid']
        selected.append(index)
        case = load_case(dataset, index)
        row = {
            'dataset': dataset,
            'user': job['uid'],
            'status': case['status'],
            'before': job['before'],
            'threshold': job['threshold'],
            'after': case.get('after'),
            'action': 'none',
        }
        if case['status'] == 'valid':
            delta = np.array(case['delta'])
            truth = (before.iloc[index].values - after.iloc[index].values) / std
            row.update(explanation_alignment(delta, truth))
            action, changed = apply_prescribed_edit(
                edited, generated, real, job['uid'], row['top']
            )
            row['action'] = action
            row['changed_events'] = changed
        rows.append(row)
    return edited, selected, rows


def restore_wrong_direction_edits(
    dataset, rows, selected, trial, original, edited, generated
):
    """Check all edits against the same initial trial before restoring rows."""
    for row, index in zip(rows, selected):
        if not row.get('changed_events'):
            continue
        feature = row['top']
        delta = load_case(dataset, index)['delta'][RAW.index(feature)]
        realized_change = trial.iloc[index][feature] - original.iloc[index][feature]
        if not realized_change * delta > 0:
            indices = edited.index[edited.user.eq(row['user'])]
            edited.loc[indices, ['star', 'dt']] = generated.loc[indices, ['star', 'dt']]
            row['action'] = 'no_matching_direction'
            row['changed_events'] = 0


def record_final_directions(dataset, rows, selected, final, original):
    for row, index in zip(rows, selected):
        if row.get('changed_events'):
            feature = row['top']
            delta = load_case(dataset, index)['delta'][RAW.index(feature)]
            realized_change = final.iloc[index][feature] - original.iloc[index][feature]
            row['realized_direction'] = bool(realized_change * delta > 0)


def detector_scores(matrix):
    forest = IsolationForest(
        n_estimators=200, max_samples=256, random_state=42, n_jobs=2
    ).fit(matrix)
    return [score(matrix), -forest.score_samples(matrix), db(matrix)[0]]


def evaluate_edits(dataset, features, original, final, std, native, selected, rows):
    updated = features + (final.values - original.values) / std
    original_input = np.column_stack([features, np.zeros(len(features))])
    missing = np.isnan(updated[:, 4])
    full, _ = frame(dataset)
    imputed_value = full.loc[full.burstiness_missing.eq(1), 'burstiness_z'].iloc[0]
    updated[missing, 4] = imputed_value
    updated_input = np.column_stack([updated, missing.astype(float)])

    original_scores = detector_scores(original_input)
    updated_scores = detector_scores(updated_input)
    changed = np.array([row.get('changed_events', 0) > 0 for row in rows])
    actions = int(changed.sum())
    metrics = []
    methods = ['LOF', 'iForest', 'DBSCAN-core-distance']
    for method, before, after in zip(methods, original_scores, updated_scores):
        threshold = np.quantile(before[native], .95)
        pre = before[selected] > threshold
        post = after[selected] > threshold
        metrics.append({
            'direction_confirmed': sum(
                row.get('realized_direction', False) for row in rows
            ),
            'changed_pre': sum(pre & changed),
            'changed_post': sum(post & changed),
            'changed_retained': sum(pre & post & changed),
            'dataset': dataset,
            'method': method,
            'threshold': threshold,
            'selected': len(selected),
            'actions': actions,
            'pre': sum(pre),
            'post': sum(post),
            'still_detected': sum(pre & post),
            'new_flags': sum(~pre & post),
            'post_missing': sum(missing),
        })
    return metrics


def summarize_fidelity(dataset, rows):
    valid = [row for row in rows if row['status'] == 'valid']
    return {
        'dataset': dataset,
        'selected': len(rows),
        'valid': len(valid),
        'top1': sum(row['match'] for row in valid),
        'direction': sum(row['signed'] for row in valid),
        'mean_cos': np.mean([row['cos'] for row in valid if row['cos'] is not None]),
        'partial_truth': sum(row['truth_dims'] != 7 for row in valid),
    }


def run():
    real = events('amazon_2022_5core.csv.zip', SHAS[0])
    baseline = agg(real)
    jobs = json.loads((D / 'targets.json').read_text())
    summaries = []
    details = []
    metrics = []
    for number, (name, source) in enumerate(SETS.items()):
        dataset = 'fraudsquad_' + name
        generated = events('reviews_from_' + source + '.csv', SHAS[number + 1])
        accounts, features = data(dataset)
        after = agg(pd.concat([real, generated], ignore_index=True)).loc[accounts.user_id]
        before = baseline.loc[accounts.user_id]

        errors = np.max(abs(after.values - accounts[RAW].values), axis=0)
        print(dataset, 'reconstruction errors', errors, flush=True)
        assert np.all(errors < 1e-5), errors
        scaler = read_scaler(dataset)['features']
        std = np.array([scaler[column]['std'] for column in RAW])
        native = accounts.cohort.eq('native').values
        dataset_jobs = [job for job in jobs if job['ds'] == dataset]

        edited, selected, rows = prepare_cases(
            dataset, dataset_jobs, accounts, before, after, std, real, generated
        )
        trial = agg(pd.concat([real, edited], ignore_index=True)).loc[accounts.user_id]
        restore_wrong_direction_edits(
            dataset, rows, selected, trial, after, edited, generated
        )
        final = agg(pd.concat([real, edited], ignore_index=True)).loc[accounts.user_id]
        record_final_directions(dataset, rows, selected, final, after)
        metrics.extend(evaluate_edits(
            dataset, features, after, final, std, native, selected, rows
        ))
        details.extend(rows)
        summaries.append(summarize_fidelity(dataset, rows))

        pd.DataFrame(summaries).to_csv(D / 'fidelity.csv', index=False)
        pd.DataFrame(metrics).to_csv(D / 'robustness.csv', index=False)
        pd.DataFrame(details).to_csv(D / 'audit_local.csv', index=False)


if __name__ == '__main__':
    run()
