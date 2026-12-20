#!/usr/bin/env python3
"""Server-observed PFTL shared-layer property inference; one sample per FL run.

Evaluates shadow vs heldout groups at multiple round windows without retraining.
Missing/incomplete runs are reported rather than silently counted as successes.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

DEFAULT_ROOT = Path('/nfs/aalqahtani/PFTL/phase_three/Property_Inference/PFTL_Client2_Configurable_Label')


def load_features(run, client, rounds):
    h = hashlib.sha256(client.encode('utf-8')).hexdigest()[:16]
    directory = run / 'server' / 'privacy_client_updates'
    values = []
    for r in range(rounds):
        path = directory / f'round_{r:03d}_client_{h}.npz'
        if not path.is_file():
            raise FileNotFoundError(f'Missing shared update: {path}')
        with np.load(path, allow_pickle=False) as d:
            if str(d['client_id'].item()) != client or int(d['round'].item()) != r:
                raise ValueError(f'Unexpected client or round: {path}')
            kernel = np.asarray(d['kernel'], dtype=np.float64)
            bias = np.asarray(d['bias'], dtype=np.float64)
            if kernel.shape != (8, 8) or bias.shape != (8,):
                raise ValueError(f'Unexpected shared-layer shape: {path}: {kernel.shape}, {bias.shape}')
            v = np.concatenate((kernel.ravel(), bias.ravel()))
            if not np.isfinite(v).all():
                raise ValueError(f'Non-finite shared-layer values: {path}')
            values.extend((np.log1p(np.linalg.norm(v)), np.mean(v), np.std(v),
                           np.mean(np.abs(v)), np.max(np.abs(v))))
    return values


def stratified_ci(y, score, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    indices = [np.flatnonzero(y == label) for label in (0, 1)]
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        chosen = np.concatenate([rng.choice(idx, len(idx), replace=True) for idx in indices])
        boot[i] = roc_auc_score(y[chosen], score[chosen])
    return [float(x) for x in np.percentile(boot, [2.5, 97.5])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--aggregator', default='01_mean')
    parser.add_argument('--gate', default='gate_on')
    parser.add_argument('--client', default='client2')
    parser.add_argument('--label', type=int, default=2)
    parser.add_argument('--rounds', type=int, nargs='+', default=[5, 10, 20, 50])
    parser.add_argument('--bootstrap', type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('--bootstrap must be positive')
    if any(n < 1 or n > 50 for n in args.rounds):
        parser.error('Round windows must be between 1 and 50')

    base = args.root / 'results' / f'target_{args.client}' / f'label_{args.label}' / args.aggregator / args.gate
    if not base.is_dir():
        parser.error(f'Results directory does not exist: {base}')
    out = args.root / 'property_analysis' / f'target_{args.client}' / f'label_{args.label}' / args.aggregator / args.gate
    out.mkdir(parents=True, exist_ok=True)
    print('Reading:', base, flush=True)
    summaries = []

    for n in args.rounds:
        X, y, groups, seeds, omitted = [], [], [], [], []
        available = {}
        for group in ('shadow', 'heldout'):
            for prop, label in (('property_05', 0), ('property_15', 1)):
                directory = base / prop / group
                runs = sorted(directory.glob('seed_*')) if directory.is_dir() else []
                available[(group, prop)] = len(runs)
                if not runs:
                    omitted.append(dict(group=group, property=prop, seed='',
                                        reason=f'No seed directories found: {directory}'))
                for run in runs:
                    if not run.is_dir():
                        continue
                    try:
                        seed = int(run.name.removeprefix('seed_'))
                        features = load_features(run, args.client, n)
                    except (FileNotFoundError, ValueError, KeyError, OSError, TypeError) as exc:
                        omitted.append(dict(group=group, property=prop, seed=run.name, reason=str(exc)))
                        continue
                    X.append(features)
                    y.append(label)
                    groups.append(group)
                    seeds.append(seed)

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        groups = np.asarray(groups)
        seeds = np.asarray(seeds, dtype=int)
        train = groups == 'shadow'
        test = groups == 'heldout'
        counts = {group: {prop: int(np.sum((groups == group) & (y == label)))
                          for prop, label in (('property_05', 0), ('property_15', 1))}
                  for group in ('shadow', 'heldout')}
        sub = out / f'rounds_{n}'
        sub.mkdir(parents=True, exist_ok=True)
        with (sub / 'omitted_runs.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['group', 'property', 'seed', 'reason'])
            writer.writeheader()
            writer.writerows(omitted)

        if set(y[train]) != {0, 1} or set(y[test]) != {0, 1}:
            message = (f'Window {n}: cannot train/evaluate: both property classes are required '
                       f'in shadow and heldout. Valid counts={counts}; '
                       f'seed directories={available}; omitted={len(omitted)}. '
                       f'See {sub / "omitted_runs.csv"}')
            result = dict(rounds=n, status='insufficient_data', error=message,
                          n_shadow=int(train.sum()), n_heldout=int(test.sum()),
                          counts=counts, omitted_runs=omitted)
            (sub / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
            summaries.append(result)
            print(message, flush=True)
            continue

        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced'))
        model.fit(X[train], y[train])
        probabilities = model.predict_proba(X[test])[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        auc = float(roc_auc_score(y[test], probabilities))
        ci = stratified_ci(y[test], probabilities, n_boot=args.bootstrap)
        result = dict(rounds=n, status='ok', client=args.client,
                      aggregator=args.aggregator, gate=args.gate,
                      n_shadow=int(train.sum()), n_heldout=int(test.sum()),
                      shadow_by_property={str(c): int(np.sum(y[train] == c)) for c in (0, 1)},
                      heldout_by_property={str(c): int(np.sum(y[test] == c)) for c in (0, 1)},
                      roc_auc=auc, roc_auc_95ci=ci,
                      accuracy=float(accuracy_score(y[test], predictions)),
                      f1=float(f1_score(y[test], predictions, zero_division=0)),
                      confusion_matrix=confusion_matrix(y[test], predictions, labels=[0, 1]).tolist(),
                      omitted_runs=omitted,
                      ci_note='Stratified bootstrap of heldout runs conditional on fitted attacker; repeated underlying record pools across seeds limit independence.')
        (sub / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
        with (sub / 'heldout_predictions.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['seed', 'property', 'probability', 'prediction'])
            writer.writeheader()
            for seed, label, prob, pred in zip(seeds[test], y[test], probabilities, predictions):
                writer.writerow(dict(seed=int(seed), property=int(label), probability=float(prob), prediction=int(pred)))
        summaries.append(result)
        print(f'Rounds {n:2d}: shadow={train.sum()}, heldout={test.sum()}, AUC={auc:.3f}, '
              f'CI=[{ci[0]:.3f},{ci[1]:.3f}], accuracy={result["accuracy"]:.3f}, omitted={len(omitted)}', flush=True)

    with (out / 'window_summary.csv').open('w', newline='') as f:
        fields = ['rounds', 'status', 'n_shadow', 'n_heldout', 'roc_auc', 'ci_lower', 'ci_upper', 'accuracy', 'f1', 'omitted']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in summaries:
            ci = r.get('roc_auc_95ci', [None, None])
            writer.writerow(dict(rounds=r['rounds'], status=r['status'], n_shadow=r['n_shadow'],
                                 n_heldout=r['n_heldout'], roc_auc=r.get('roc_auc'),
                                 ci_lower=ci[0], ci_upper=ci[1], accuracy=r.get('accuracy'),
                                 f1=r.get('f1'), omitted=len(r['omitted_runs'])))
    print('Saved to:', out)
    if not any(r['status'] == 'ok' for r in summaries):
        raise SystemExit('No valid evaluation windows. Inspect omitted_runs.csv for missing update files.')


if __name__ == '__main__':
    main()
