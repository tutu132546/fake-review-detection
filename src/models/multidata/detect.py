"""Fit the fixed November detectors and save reproducible account scores."""

import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import warnings
import zipfile

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KDTree, LocalOutlierFactor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cohort_uncertainty import bootstrap_auc

D = Path(os.environ.get('C_RUN_DIR', 'data/processed/c_nov12')).resolve()
D.mkdir(exist_ok=True, parents=True)
FEATURE_DIRECTORY = Path(os.environ.get(
    'C_FEATURE_DIR', str(Path(__file__).resolve().parents[3] / 'data/processed/features')))
# Kept for the explanation scripts that read the frozen scaler from the ZIP.
Z = zipfile.ZipFile(os.environ['C_FEATURE_ZIP']) if os.environ.get('C_FEATURE_ZIP') else None
DATASETS = ['yelpchi', 'fraudsquad_llama3', 'fraudsquad_qwen2',
            'fraudsquad_qwen_dsr1', 'yelpzip']
METHODS = ['LOF', 'iForest', 'DBSCAN-core-distance']
SCORE_COLUMNS = ['lof_score', 'iforest_score', 'dbscan_core_distance']
CONFIG = {
    'LOF': {'n_neighbors': 20, 'algorithm': 'kd_tree', 'n_jobs': 2},
    'iForest': {'n_estimators': 200, 'max_samples': 256, 'random_state': 42, 'n_jobs': 2},
    'DBSCAN': {'eps': 0.5, 'min_samples': 5, 'algorithm': 'kd_tree', 'n_jobs': 1},
}


def frame(ds):
    """Use the repository reader by default; an explicit ZIP replays old results."""
    if Z is None:
        try:
            from features.build_feature_table import read_feature_table
        except ImportError as error:
            raise ImportError('Repository feature reader is unavailable; integrate PR #12 first') from error
        path = FEATURE_DIRECTORY / f'feature_table_{ds}.csv'
        content = path.read_bytes()
        result = read_feature_table(path)
    elif ds == 'yelpnyc':
        folder = Path(os.environ['C_NYC_DIR'])
        manifest = json.loads((folder / 'feature_table_yelpnyc.json').read_text(encoding='utf-8-sig'))
        content = (folder / 'feature_table_yelpnyc.csv').read_bytes()
        scaler = (folder / 'scaler_yelpnyc.json').read_bytes()
        windows_text = scaler.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        scaler_hashes = {hashlib.sha256(value).hexdigest() for value in (scaler, windows_text)}
        if manifest['scaler']['sha256'] not in scaler_hashes:
            raise ValueError('YelpNYC scaler checksum mismatch')
        if hashlib.sha256(content).hexdigest() != manifest['table']['sha256']:
            raise ValueError('YelpNYC CSV checksum mismatch')
    else:
        content = Z.read(f'features/feature_table_{ds}.csv')
    if Z is not None:
        result = pd.read_csv(io.BytesIO(content), dtype={'user_id': str})
    result['user_id'] = result['user_id'].astype('string')
    result = result.sort_values('user_id', kind='stable').reset_index(drop=True)
    if result.user_id.isna().any() or result.user_id.duplicated().any():
        raise ValueError(f'{ds}: account IDs must be present and unique')
    return result, hashlib.sha256(content).hexdigest()


def read_scaler_bytes(ds):
    """Read scaler bytes for input provenance and the selected feature version."""
    if Z is None:
        path = FEATURE_DIRECTORY / f'scaler_{ds}.json'
        return path.read_bytes()
    if ds == 'yelpnyc':
        path = Path(os.environ['C_NYC_DIR']) / 'scaler_yelpnyc.json'
        return path.read_bytes()
    return Z.read(f'features/scaler_{ds}.json')


def read_scaler(ds):
    """Read the scaler associated with the selected repository or replay input."""
    return json.loads(read_scaler_bytes(ds).decode('utf-8-sig'))


def db(x):
    """Preserve repeated observations using frequency weights during clustering."""
    unique, inverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    model = DBSCAN(**CONFIG['DBSCAN']).fit(unique, sample_weight=counts)
    core = unique[model.core_sample_indices_]
    distances = KDTree(core).query(x, k=1)[0].ravel() if len(core) else np.ones(len(x))
    return distances, model.labels_[inverse] == -1


def atomic_write(path, content):
    """Replace a complete file, leaving an existing output intact on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def metric_rows(dataset, labels, scores, source_hash, repeats=1000, seed=42):
    """Evaluate fixed scores with the existing paired, stratified bootstrap."""
    if len(labels) < 50:
        raise ValueError('P@50 needs at least 50 accounts')
    intervals = np.quantile(bootstrap_auc(labels, scores, repeats, seed), [.025, .975], axis=0)
    rows = []
    for column, method in enumerate(METHODS):
        values = scores[:, column]
        selected = np.argsort(-values, kind='stable')[:50]
        cutoff = values[selected[-1]]
        rows.append({
            'dataset': dataset, 'method': method, 'n': len(labels),
            'positives': int(sum(labels)), 'auc': roc_auc_score(labels, values),
            'lo': intervals[0, column], 'hi': intervals[1, column],
            'p50': labels[selected].mean(), 'boundary_ties': int(sum(values == cutoff)),
            'sha256': source_hash,
        })
    return rows


def save_scores(dataset, accounts, scores, source_hash, features, captured_warnings):
    saved = accounts[['user_id', 'account_is_fake']].copy()
    saved.insert(0, 'dataset', dataset)
    saved[SCORE_COLUMNS] = scores
    content = saved.to_csv(index=False).encode('utf-8')
    metadata = {
        'dataset': dataset, 'feature_sha256': source_hash,
        'scores_sha256': hashlib.sha256(content).hexdigest(), 'rows': len(saved),
        'score_columns': SCORE_COLUMNS, 'score_direction': 'higher_is_more_anomalous',
        'features': features, 'parameters': CONFIG, 'fit_population': 'all_except_self_injected',
        'preprocessing': 'provided_z_columns_and_burstiness_missing',
        'row_order': 'user_id_lexicographic_ascending',
        'bootstrap': {'repeats': 1000, 'seed': 42, 'method': 'stratified_paired_percentile'},
        'warnings': captured_warnings,
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'pandas': pd.__version__, 'scipy': scipy.__version__,
                        'sklearn': sklearn.__version__},
    }
    directory = D / dataset
    # Consumers verify the CSV hash before using a possibly interrupted pair.
    atomic_write(directory / 'scores.csv', content)
    atomic_write(directory / 'scores_manifest.json', json.dumps(metadata, indent=2).encode('utf-8'))


def run(datasets):
    rows = []
    for dataset in datasets:
        accounts, source_hash = frame(dataset)
        accounts = accounts.loc[accounts.cohort != 'self_injected'].reset_index(drop=True)
        features = [column for column in accounts if column.endswith('_z')] + ['burstiness_missing']
        values = accounts[features].to_numpy()
        labels = accounts.account_is_fake.to_numpy()
        if not np.isfinite(values).all() or set(np.unique(labels)) != {0, 1}:
            raise ValueError(f'{dataset}: finite features and binary labels are required')
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            lof = -LocalOutlierFactor(**CONFIG['LOF']).fit(values).negative_outlier_factor_
            forest = -IsolationForest(**CONFIG['iForest']).fit(values).score_samples(values)
            distance, _ = db(values)
        messages = sorted({str(warning.message) for warning in captured})
        for message in messages:
            print(f'{dataset}: {message}', flush=True)
        scores = np.column_stack([lof, forest, distance])
        if not np.isfinite(scores).all():
            raise ValueError(f'{dataset}: nonfinite detector scores')
        save_scores(dataset, accounts, scores, source_hash, features, messages)
        rows.extend(metric_rows(dataset, labels, scores, source_hash))
        atomic_write(D / 'detection.csv', pd.DataFrame(rows).to_csv(index=False).encode('utf-8'))
        print(dataset, 'OK', flush=True)


if __name__ == '__main__':
    datasets = DATASETS + (['yelpnyc'] if Z is None or os.environ.get('C_NYC_DIR') else [])
    run(sys.argv[1:] or datasets)
