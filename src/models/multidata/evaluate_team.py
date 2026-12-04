"""Export C scores to E's protocol and evaluate digest-matching populations."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from detect import METHODS, SCORE_COLUMNS, frame


def read_scores(directory):
    metadata = json.loads((directory / 'scores_manifest.json').read_text())
    content = (directory / 'scores.csv').read_bytes()
    if hashlib.sha256(content).hexdigest() != metadata['scores_sha256']:
        raise ValueError('Saved scores changed: ' + directory.name)
    scores = pd.read_csv(directory / 'scores.csv', dtype={'user_id': str})
    if scores.user_id.isna().any() or scores.user_id.duplicated().any():
        raise ValueError('Scores require unique, nonempty account IDs')
    return scores, metadata


def population_status(dataset, summary, manifest):
    registered = manifest.loc[manifest.dataset.eq(dataset)]
    if len(registered) > 1:
        raise ValueError('Duplicate dataset in team manifest: ' + dataset)
    status = 'verified'
    if registered.empty:
        status = 'awaiting_team_manifest'
    elif registered.iloc[0]['digest'] != summary['digest']:
        status = 'population_digest_mismatch'
    return dict(**summary, status=status,
                expected_accounts=None if registered.empty else int(registered.iloc[0].n_accounts),
                expected_digest=None if registered.empty else registered.iloc[0]['digest'])


def run(scores_root, evaluation_root, output):
    sys.path.insert(0, str(evaluation_root / 'src'))
    from eval.splits import assign_split, read_manifest, summarize, SPLITS_DIR

    output.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest()
    accepted = []
    statuses = []
    provenance = {'evaluation_files_sha256': {}, 'input_score_manifests': {},
                  'evaluation': 'E evaluate.py defaults: seed 42, 1000 stratified bootstrap repetitions',
                  'split_policy': 'Generate using E assign_split, accept only matching registered digest'}
    for name in ['src/eval/evaluate.py', 'src/eval/splits.py', 'src/data/paths.py',
                 'results/eval_split_manifest.csv']:
        provenance['evaluation_files_sha256'][name] = hashlib.sha256((evaluation_root / name).read_bytes()).hexdigest()
    provenance['adapter_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for directory in sorted(scores_root.iterdir()):
        if not (directory / 'scores.csv').exists():
            continue
        dataset = directory.name
        scores, metadata = read_scores(directory)
        provenance['input_score_manifests'][dataset] = metadata
        accounts = scores[['user_id', 'account_is_fake']].rename(
            columns={'user_id': 'account_id', 'account_is_fake': 'account_label'})
        split = assign_split(accounts)
        summary = summarize(dataset, split)
        status_row = population_status(dataset, summary, manifest)
        status = status_row['status']
        statuses.append(status_row)
        features, feature_hash = frame(dataset)
        if feature_hash != metadata['feature_sha256']:
            raise ValueError('Feature input differs from score export: ' + dataset)
        counts = features.set_index('user_id').loc[scores.user_id, 'n_reviews'].to_numpy()
        long = []
        for method, values in list(zip(METHODS, [scores[c].to_numpy() for c in SCORE_COLUMNS])) + [('review_count', counts)]:
            long.append(pd.DataFrame(dict(dataset=dataset, method=method,
                                         account_id=scores.user_id, score=values, needs_labels=0)))
        combined = pd.concat(long, ignore_index=True)
        combined.to_csv(output / (dataset + '_scores.csv'), index=False)
        if status == 'verified':
            SPLITS_DIR.mkdir(parents=True, exist_ok=True)
            split_path = SPLITS_DIR / (dataset + '.csv')
            if split_path.exists():
                existing = pd.read_csv(split_path, dtype={'account_id': str})
                if summarize(dataset, existing)['digest'] != summary['digest']:
                    raise ValueError('Existing split differs; use a clean evaluation checkout: ' + dataset)
            else:
                split.to_csv(split_path, index=False)
            accepted.append(output / (dataset + '_scores.csv'))
        print(dataset, status, flush=True)
    pd.DataFrame(statuses).to_csv(output / 'split_status.csv', index=False)
    (output / 'evaluation_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    if accepted:
        subprocess.run([sys.executable, str(evaluation_root / 'src/eval/evaluate.py'),
                        '--scores', *map(str, accepted), '--out', str(output / 'team_evaluation')], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores-root', type=Path, required=True)
    parser.add_argument('--evaluation-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.scores_root.resolve(), args.evaluation_root.resolve(), args.output.resolve())
