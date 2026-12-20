"""Controlled, record-disjoint training-only property partitions for Experiment 5B."""
import os
import json
from pathlib import Path
import numpy as np


def apply_privacy_property(X, y, *, client_id, seed, run_group, property_value,
                           out_dir=None, sample_size=2000, injection_label=None):
    """Return subset (X,y) with 5% or 15% injection; independent shadow/test pools.

    Must be called AFTER the original train/validation/test split, BEFORE scaler fit.
    Splits original training indices into disjoint shadow and heldout pools.
    Each pool can be reused across multiple seeds; runs within a pool are not
    record-independent. For a truly independent run, use independent record pools.
    """
    if run_group not in ('shadow', 'heldout'):
        raise ValueError('run_group must be shadow or heldout')
    if property_value not in (0, 1):
        raise ValueError('property_value must be 0 or 1')
    if injection_label is None:
        raise ValueError("injection_label must be passed from the global class mapping")
    y = np.asarray(y)
    X = np.asarray(X)
    if len(X) != len(y):
        raise ValueError('X and y length mismatch')
    inj = np.flatnonzero(y == injection_label)
    other = np.flatnonzero(y != injection_label)
    # Stable client-specific pool split, independent of experiment seed.
    # Use a stable hash (not Python hash(), which is randomized by process).
    import hashlib
    salt = int.from_bytes(hashlib.sha256(str(client_id).encode()).digest()[:4], 'little')
    rng_pool = np.random.default_rng(20261118 + salt)
    inj = rng_pool.permutation(inj)
    other = rng_pool.permutation(other)
    inj_cut = len(inj) // 2
    other_cut = len(other) // 2
    if run_group == 'shadow':
        inj_pool, other_pool = inj[:inj_cut], other[:other_cut]
    else:
        inj_pool, other_pool = inj[inj_cut:], other[other_cut:]
    n_inj = int(round(sample_size * (0.05 if property_value == 0 else 0.15)))
    n_other = sample_size - n_inj
    if len(inj_pool) < n_inj or len(other_pool) < n_other:
        raise ValueError(f'Insufficient records in {run_group}: injection={len(inj_pool)}, other={len(other_pool)}')
    # Preserve every non-injection class using a minimum of one per class.
    labels, available = np.unique(y[other_pool], return_counts=True)
    if n_other < len(labels):
        raise ValueError('Sample size too small to preserve non-injection classes')
    # Allocate proportionally with exact total and availability constraints.
    desired = available / available.sum() * n_other
    allocation = np.ones(len(labels), dtype=int)
    remaining = n_other - len(labels)
    for _ in range(remaining):
        eligible = allocation < available
        if not np.any(eligible):
            raise ValueError('Insufficient non-injection samples')
        j = np.argmax(np.where(eligible, desired - allocation, -np.inf))
        allocation[j] += 1
    rng = np.random.default_rng(int(seed) + salt + (100000 if run_group == 'heldout' else 0))
    selected = [rng.choice(inj_pool, size=n_inj, replace=False)]
    for label, count in zip(labels, allocation):
        eligible = other_pool[y[other_pool] == label]
        selected.append(rng.choice(eligible, size=int(count), replace=False))
    indices = rng.permutation(np.concatenate(selected))
    counts = {str(int(k)): int(v) for k,v in zip(*np.unique(y[indices], return_counts=True))}
    assert len(indices) == sample_size
    assert np.sum(y[indices] == injection_label) == n_inj
    if out_dir:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        manifest = dict(client_id=str(client_id), seed=int(seed), run_group=run_group,
                        property_value=int(property_value), injection_fraction=n_inj/sample_size,
                        n_samples=sample_size, class_counts=counts,
                        # indices are relative to the ORIGINAL training partition
                        selected_training_indices=indices.tolist())
        (p / f'privacy_partition_{client_id}.json').write_text(json.dumps(manifest, indent=2))
    return X[indices], y[indices]
