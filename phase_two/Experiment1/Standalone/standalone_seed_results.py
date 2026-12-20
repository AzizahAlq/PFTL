"""One cumulative CSV per client, across all seeds. Standard library + pandas/sklearn."""
from pathlib import Path
import os
import tempfile
import fcntl
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

ROOT = Path(os.environ.get('STANDALONE_SEEDS_DIR', str(Path(__file__).resolve().parents[1] / 'results_fixed_split42' / 'Standalone' / 'seeds')))

def _upsert(path, new, key):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + '.lock')
    with open(lock_path, 'a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if path.exists() and path.stat().st_size:
                old = pd.read_csv(path)
                # Drop only this seed, never another seed's results.
                old = old[old[key].astype(str) != str(new[key].iloc[0])]
                new = pd.concat([old, new], ignore_index=True)
            new = new.sort_values(key, kind='stable').reset_index(drop=True)
            fd, temp_path = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
            try:
                with os.fdopen(fd, 'w', newline='') as f:
                    new.to_csv(f, index=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temp_path, path)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

def save_seed_results(client_id, seed, y_true, y_pred, class_names):
    """Write final_test.csv, per_class.csv and confusion_matrices.csv for one client/all seeds."""
    client_id = str(client_id)
    if client_id not in {f'client{i}' for i in range(1, 7)}:
        raise ValueError('Invalid client_id: ' + client_id)
    seed = int(seed)
    true = np.asarray(y_true).reshape(-1).astype(int)
    pred = np.asarray(y_pred).reshape(-1).astype(int)
    names = [str(x) for x in class_names]
    n = len(names)
    if len(true) != len(pred) or not len(true):
        raise ValueError('Invalid or empty test labels')
    if np.any((true < 0) | (true >= n) | (pred < 0) | (pred >= n)):
        raise ValueError('Class ID outside class_names range')
    labels = np.arange(n)
    mp, mr, mf, _ = precision_recall_fscore_support(true, pred, labels=labels, average='macro', zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(true, pred, labels=labels, average='weighted', zero_division=0)
    cp, cr, cf, cs = precision_recall_fscore_support(true, pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(true, pred, labels=labels)
    directory = ROOT / client_id
    summary = pd.DataFrame([dict(seed=seed, method='Standalone', client_id=client_id,
        test_samples=len(true), num_classes=n, accuracy=float(accuracy_score(true, pred)),
        macro_precision=float(mp), macro_recall=float(mr), macro_f1=float(mf),
        weighted_precision=float(wp), weighted_recall=float(wr), weighted_f1=float(wf))])
    per_class = pd.DataFrame(dict(seed=seed, method='Standalone', client_id=client_id,
        class_id=labels, class_name=names, precision=cp, recall=cr, f1_score=cf, support=cs))
    matrix = pd.DataFrame([dict(seed=seed, method='Standalone', client_id=client_id,
        true_class_id=i, true_class_name=names[i], predicted_class_id=j,
        predicted_class_name=names[j], count=int(cm[i,j]))
        for i in range(n) for j in range(n)])
    _upsert(directory / 'final_test.csv', summary, 'seed')
    _upsert(directory / 'per_class.csv', per_class, 'seed')
    _upsert(directory / 'confusion_matrices.csv', matrix, 'seed')
    print(f'[CENTRAL CSV] Saved seed {seed} for {client_id} in {directory}', flush=True)
