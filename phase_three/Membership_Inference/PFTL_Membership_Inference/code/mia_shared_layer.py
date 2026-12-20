"""Reconstructed MIA module for PFTL.

IMPORTANT: This is a NEW implementation, not a recovered copy of the original.
Its attack definitions must be reviewed before comparing with historical MIA runs.

Attack scores (higher => more likely member):
 A0: negative per-example final cross-entropy
 A1_shared_grad_align: cosine(per-example shared-layer gradient, mean member gradient)
 A1_shared_loss_delta: per-example loss(before local training) - loss(after)
 A1full_grad_align: cosine(per-example all-trainable gradient, mean member gradient)
 A1full_loss_delta: same loss delta, evaluated with full model

The two loss-delta scores are identical by definition here; they are not independent
attacks. Do not present them as distinct evidence without revising the threat model.
"""
from __future__ import annotations
import copy
import json
import os
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score, roc_curve

ATTACKS = ('A0_loss_final_model', 'A1_shared_grad_align',
           'A1_shared_loss_delta', 'A1full_grad_align', 'A1full_loss_delta')


def _save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as fh:
        json.dump(data, fh, indent=2, allow_nan=False)
    os.replace(tmp, path)


class MIARecorder:
    def __init__(self, model, keep_every=1):
        self.model = model
        self.keep_every = max(1, int(keep_every))
        self.round = 0
        self.snapshots = []
        self._before = None

    def start_round(self):
        self.round += 1
        self._before = [w.copy() for w in self.model.get_weights()]

    def end_local_training(self):
        if self._before is None:
            return
        if (self.round - 1) % self.keep_every == 0:
            self.snapshots.append((self.round, self._before,
                                   [w.copy() for w in self.model.get_weights()]))
        self._before = None


def _per_sample_loss(model, x, y, from_logits=True, batch=256):
    out = []
    for start in range(0, len(x), batch):
        xb = tf.convert_to_tensor(x[start:start + batch], dtype=tf.float32)
        logits = model(xb, training=False)
        yb = np.asarray(y[start:start + batch])
        if yb.ndim == 2:
            losses = tf.keras.losses.categorical_crossentropy(
                tf.convert_to_tensor(yb, dtype=tf.float32), logits,
                from_logits=from_logits)
        else:
            losses = tf.keras.losses.sparse_categorical_crossentropy(
                tf.convert_to_tensor(yb.astype('int64')), logits,
                from_logits=from_logits)
        out.append(np.asarray(losses.numpy(), dtype=np.float64))
    return np.concatenate(out) if out else np.array([], dtype=np.float64)


def _auc(scores, membership, seed):
    scores = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError('Non-finite MIA attack scores')
    auc = float(roc_auc_score(membership, scores))
    fpr, tpr, _ = roc_curve(membership, scores)
    eligible = tpr[fpr <= 0.01 + 1e-12]
    tpr_at_1 = float(np.max(eligible)) if len(eligible) else 0.0
    advantage = float(np.max(tpr - fpr))
    # Stratified bootstrap CI
    rng = np.random.default_rng(seed)
    members = np.where(membership == 1)[0]
    nonmembers = np.where(membership == 0)[0]
    bs = []
    for _ in range(200):
        idx = np.r_[rng.choice(members, len(members), replace=True),
                    rng.choice(nonmembers, len(nonmembers), replace=True)]
        bs.append(roc_auc_score(membership[idx], scores[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(roc_auc=auc, ci_lower=float(lo), ci_upper=float(hi),
                tpr_at_1pct_fpr=tpr_at_1, advantage=advantage,
                n_members=len(members), n_nonmembers=len(nonmembers))


def _grad_scores(model, x, y, reference_x, reference_y, variables,
                 from_logits=True, batch=16):
    """Per-record gradient cosine to a reference gradient; expensive on large models.

    Computes each record separately to avoid TensorFlow jacobian retracing and
    unbounded memory growth. Batch is accepted for API compatibility.
    """
    # Trace a fixed-shape single-record gradient function once. This avoids
    # thousands of Python GradientTape/model-call overheads for LSTM clients.
    vars_tuple = tuple(variables)
    is_onehot = np.asarray(y).ndim == 2

    @tf.function(reduce_retracing=True)
    def grad_one_graph(xb, yb):
        with tf.GradientTape() as tape:
            logits = model(xb, training=False)
            if is_onehot:
                loss = tf.keras.losses.categorical_crossentropy(
                    yb, logits, from_logits=from_logits)[0]
            else:
                loss = tf.keras.losses.sparse_categorical_crossentropy(
                    yb, logits, from_logits=from_logits)[0]
        gs = tape.gradient(loss, vars_tuple)
        return tf.concat([tf.reshape(g if g is not None else tf.zeros_like(v), [-1])
                          for g, v in zip(gs, vars_tuple)], axis=0)

    def grad_one(xi, yi):
        xb = tf.convert_to_tensor(np.asarray(xi)[None, ...], tf.float32)
        if is_onehot:
            yb = tf.convert_to_tensor(np.asarray(yi)[None, ...], tf.float32)
        else:
            yb = tf.convert_to_tensor([int(yi)], tf.int64)
        return np.asarray(grad_one_graph(xb, yb).numpy(), dtype=np.float64)

    ref = np.mean([grad_one(a, b) for a, b in zip(reference_x, reference_y)], axis=0)
    norm_ref = np.linalg.norm(ref)
    result = []
    for a, b in zip(x, y):
        g = grad_one(a, b)
        result.append(float(np.dot(g, ref) / (np.linalg.norm(g) * norm_ref + 1e-12)))
    return np.array(result)


def run_mia(model, recorder, X_train, y_train, X_test, y_test, *,
            from_logits=True, n_per_side=2000, seed=64,
            include_full_model=True, full_batch=16, out_json,
            meta=None):
    """Run MIA with checkpointed JSON after each completed attack.

    Membership reference gradients use member records, which is a white-box
    attacker assumption. Sampling is reproducible and disjoint by train/test pool.
    """
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError('Empty member/nonmember pool')
    rng = np.random.default_rng(seed)
    n = min(int(n_per_side), len(X_train), len(X_test))
    if n < 2:
        raise ValueError('Need at least 2 member and 2 nonmember examples')
    mi = rng.choice(len(X_train), n, replace=False)
    ni = rng.choice(len(X_test), n, replace=False)
    xm, ym = np.asarray(X_train)[mi], np.asarray(y_train)[mi]
    xn, yn = np.asarray(X_test)[ni], np.asarray(y_test)[ni]
    x = np.concatenate([xm, xn])
    y = np.concatenate([ym, yn])
    membership = np.r_[np.ones(n, dtype=int), np.zeros(n, dtype=int)]
    output = dict(meta=meta or {}, seed=int(seed), n_per_side=n,
                  status='running', attacks={})
    _save(out_json, output)

    def record(name, scores):
        metrics = _auc(scores, membership, int(seed))
        output['attacks'][name] = metrics
        _save(out_json, output)
        print(f"[MIA] {name:28s} AUC={metrics['roc_auc']:.4f} "
              f"[{metrics['ci_lower']:.4f},{metrics['ci_upper']:.4f}] "
              f"TPR@1%FPR={metrics['tpr_at_1pct_fpr']:.4f} "
              f"adv={metrics['advantage']:.4f}", flush=True)

    final_losses = _per_sample_loss(model, x, y, from_logits)
    record('A0_loss_final_model', -final_losses)

    # Loss delta requires a pre-local-training model snapshot.
    if not recorder.snapshots:
        raise RuntimeError('MIARecorder has no local-training snapshots')
    before = recorder.snapshots[-1][1]
    current = model.get_weights()
    try:
        model.set_weights(before)
        before_losses = _per_sample_loss(model, x, y, from_logits)
    finally:
        model.set_weights(current)
    delta = before_losses - final_losses

    shared = model.get_layer('shared_dense').trainable_variables
    if not shared:
        raise RuntimeError('shared_dense has no trainable variables')
    # Limit gradient-reference set for tractability; this is a declared attack setting.
    ref_n = min(32, n)
    record('A1_shared_grad_align', _grad_scores(
        model, x, y, xm[:ref_n], ym[:ref_n], shared, from_logits, full_batch))
    record('A1_shared_loss_delta', delta)

    if include_full_model:
        record('A1full_grad_align', _grad_scores(
            model, x, y, xm[:ref_n], ym[:ref_n], model.trainable_variables,
            from_logits, full_batch))
        record('A1full_loss_delta', delta)
    else:
        # Do not fabricate unavailable full-model attack results.
        output['status'] = 'partial_full_model_disabled'
        _save(out_json, output)
        return output
    output['status'] = 'completed'
    _save(out_json, output)
    return output
