#!/usr/bin/env python3.10

# ============================================================
# Experiment 5 - PFTL Client 4
# Architecture: Transformer
#
# Robustness to Label-Flipping Attacks and
# Validation-Gate Analysis
#
# Client 4 is malicious only when IS_MALICIOUS=1.
# Label flipping is applied ONLY to the training labels.
# Validation and test labels always remain clean.
# ============================================================

import os
import time
import csv
import pickle
import random
from datetime import datetime
from pathlib import Path

# ============================================================
# Reproducibility
# ============================================================

SEED = int(os.environ.get("SEED", "123"))

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

import pandas as pd
import grpc

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

from tensorflow.keras import layers, models, optimizers

import PFTL.phase_three.Membership_Inference.PFTL_Membership_Inference.code.myproto_pb2 as myproto_pb2
import PFTL.phase_three.Membership_Inference.PFTL_Membership_Inference.code.myproto_pb2_grpc as myproto_pb2_grpc


# ============================================================
# Experiment Identity
# ============================================================

EXPERIMENT = "Exp5"

CLIENT_ID = os.environ.get("CLIENT_ID", "client4")
ARCHITECTURE = "Transformer"

SERVER_ADDRESS = os.environ.get(
    "SERVER_ADDRESS",
    "localhost:50055"
)

NUM_ROUNDS = int(
    os.environ.get("NUM_ROUNDS", "50")
)

PRIVATE_DIM = 8
SHARED_DIM = 8

# Client 4 private Transformer settings
EMBED_DIM = 32
NUM_HEADS = 4
KEY_DIM = 8
FF_DIM = 64
PRIVATE_DENSE = 32
TRANSFORMER_DROPOUT = 0.10


# ============================================================
# Experiment-5 Attack Settings
# ============================================================
#
# Examples:
#
# CLEAN:
#   IS_MALICIOUS=0
#   ATTACK_CONDITION=clean
#
# 1 malicious client:
#   client1 -> IS_MALICIOUS=1
#   ATTACK_CONDITION=attack_1of9
#
# 2 malicious clients:
#   client1/client2 -> IS_MALICIOUS=1
#   ATTACK_CONDITION=attack_2of9
#
# 3 malicious clients:
#   client1/client2/client3 -> IS_MALICIOUS=1
#   ATTACK_CONDITION=attack_3of9
#
# Deterministic cyclic attack:
# y -> (y + 1) mod 10
#
# ============================================================

ATTACK_TYPE = os.environ.get(
    "ATTACK_TYPE",
    "cyclic_label_flip"
)

ATTACK_CONDITION = os.environ.get(
    "ATTACK_CONDITION",
    "clean"
)

IS_MALICIOUS = (
    os.environ.get("IS_MALICIOUS", "0")
    .strip()
    .lower()
    in {"1", "true", "yes", "y"}
)

LABEL_FLIP_RATE = float(
    os.environ.get(
        "LABEL_FLIP_RATE",
        "1.0" if IS_MALICIOUS else "0.0"
    )
)

MALICIOUS_CLIENTS = os.environ.get(
    "MALICIOUS_CLIENTS",
    ""
)

ATTACK_FRACTION = float(
    os.environ.get(
        "ATTACK_FRACTION",
        "0.222222"
    )
)

# ============================================================
# Gate Setting
# ============================================================

GATE_ENABLED = (
    os.environ.get("GATE_ENABLED", "1")
    .strip()
    .lower()
    in {"1", "true", "yes", "y"}
)

ADAPT_GAMMA = True

# ============================================================
# [PR-PATCH] privacy / robustness extensions
# ============================================================
import sys as _pr_sys
_pr_sys.path.insert(0, os.environ.get("PFTL_PR_DIR", os.path.dirname(os.path.abspath(__file__))))
from PFTL.phase_three.Membership_Inference.PFTL_Membership_Inference.code.fl_attacks import poison_labels, poison_shared_upload, targeted_attack_metrics
from PFTL.phase_three.Membership_Inference.PFTL_Membership_Inference.code.mia_shared_layer import MIARecorder, run_mia
import json as _pr_json

LABEL_ATTACK = os.environ.get("LABEL_ATTACK", "cyclic" if IS_MALICIOUS else "none")
UPDATE_ATTACK = os.environ.get("UPDATE_ATTACK", "none")
UPDATE_LAMBDA = float(os.environ.get("UPDATE_LAMBDA", "5.0"))
TARGET_SRC = os.environ.get("TARGET_SRC", "injection,password")
TARGET_DST = os.environ.get("TARGET_DST", "Benign")
AGG_RULE_TAG = os.environ.get("AGG_RULE", "fedavg")
MIA_ENABLE = os.environ.get("MIA_ENABLE", "0") in {"1", "true", "yes"}
MIA_N_PER_SIDE = int(os.environ.get("MIA_N_PER_SIDE", "2000"))
MIA_FULL_MODEL = os.environ.get("MIA_FULL_MODEL", "1") in {"1", "true", "yes"}
MIA_FULL_BATCH = int(os.environ.get("MIA_FULL_BATCH", "16"))  # lower if memory-bound
MIA_KEEP_EVERY = int(os.environ.get("MIA_KEEP_EVERY", "1"))    # e.g. 5 = attack every 5th round (LSTM)
MIA_TRAIN_SUBSAMPLE = int(os.environ.get("MIA_TRAIN_SUBSAMPLE", "0"))  # positive control only
# Original Gate OFF keeps gamma_global FIXED at its initial value (= Static PFTL).
# GATE_OFF_ADAPT=1 makes Gate OFF match the paper text: adaptive gamma, no gate.
GATE_OFF_ADAPT = os.environ.get("GATE_OFF_ADAPT", "0") in {"1", "true", "yes"}


def _pr_src_tgt():
    src = [CLASS_TO_ID[c.strip()] for c in TARGET_SRC.split(",") if c.strip()]
    return src, CLASS_TO_ID[TARGET_DST.strip()]


def _pr_poison_labels(y_clean):
    src, tgt = _pr_src_tgt()
    return poison_labels(y_clean, LABEL_ATTACK, NUM_CLASSES, LABEL_FLIP_RATE, SEED, src, tgt)


def _pr_poison_upload(w, global_w, round_id):
    if not IS_MALICIOUS or UPDATE_ATTACK == "none":
        return w
    return poison_shared_upload(w, global_w, UPDATE_ATTACK, lam=UPDATE_LAMBDA,
                                seed=SEED * 1000 + int(round_id))


def _pr_subsample(X, y):
    """Positive control: keep a tiny, class-stratified training set."""
    if MIA_TRAIN_SUBSAMPLE <= 0 or MIA_TRAIN_SUBSAMPLE >= len(y):
        return X, y
    rng = np.random.default_rng(SEED)
    per = max(1, MIA_TRAIN_SUBSAMPLE // len(np.unique(y)))
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), min(per, (y == c).sum()), replace=False)
                          for c in np.unique(y)])
    return X[idx], y[idx]


def _pr_after_final_test(client, y_pred):
    src, tgt = _pr_src_tgt()
    extra = {
        "client_id": CLIENT_ID, "architecture": ARCHITECTURE, "seed": int(SEED),
        "agg_rule": AGG_RULE_TAG, "attack_condition": ATTACK_CONDITION,
        "is_malicious": int(IS_MALICIOUS), "label_attack": LABEL_ATTACK if IS_MALICIOUS else "none",
        "update_attack": UPDATE_ATTACK if IS_MALICIOUS else "none",
        "gate_enabled": int(GATE_ENABLED),
        **targeted_attack_metrics(client.y_test, y_pred, src, tgt),
    }
    with open(OUT_DIR / f"{CLIENT_ID}_robust_extra.json", "w") as fh:
        _pr_json.dump(extra, fh, indent=2)
    print(f"[{CLIENT_ID}] targeted ASR={extra['asr']:.4f} source_recall={extra['source_recall']:.4f}")


def _pr_run_mia_after_metrics(client):
    """Finalize MIA with explicit status and a validated nonempty CSV."""
    import traceback
    status_path = OUT_DIR / f"{CLIENT_ID}_mia_status.json"
    mia_path = OUT_DIR / f"{CLIENT_ID}_mia.json"
    metrics_path = OUT_DIR / f"{CLIENT_ID}_mia_metrics.csv"
    status = {"client_id": CLIENT_ID, "seed": int(SEED),
              "mia_enabled": bool(MIA_ENABLE),
              "status": "disabled" if not MIA_ENABLE else "pending",
              "mia_json": str(mia_path), "mia_csv": str(metrics_path),
              "timestamp": now_str()}
    def write_status():
        with open(status_path, "w") as fh:
            _pr_json.dump(status, fh, indent=2)
    if not MIA_ENABLE:
        write_status()
        print(f"[{CLIENT_ID}] MIA disabled: set MIA_ENABLE=1 in launcher environment", flush=True)
        return
    status["status"] = "running"
    write_status()
    try:
        if getattr(client, "mia_rec", None) is None:
            raise RuntimeError("MIA recorder not initialized")
        # Do not mistake files left by a previous attempt for this run's output.
        for path in (mia_path, metrics_path):
            if path.exists():
                path.unlink()
        run_mia(
            client.model, client.mia_rec,
            client.X_train, client.y_train_clean,
            client.X_test, client.y_test,
            from_logits=True, n_per_side=MIA_N_PER_SIDE,
            seed=SEED, include_full_model=MIA_FULL_MODEL,
            full_batch=MIA_FULL_BATCH, out_json=str(mia_path),
            meta={"client_id": CLIENT_ID, "architecture": ARCHITECTURE,
                  "seed": int(SEED), "agg_rule": AGG_RULE_TAG,
                  "train_subsample": MIA_TRAIN_SUBSAMPLE,
                  "epochs_per_round": EPOCHS_PER_ROUND,
                  "keep_every": MIA_KEEP_EVERY})
        if not mia_path.is_file() or mia_path.stat().st_size == 0:
            raise RuntimeError("run_mia did not create a nonempty MIA JSON")
        with open(mia_path) as fh:
            data = _pr_json.load(fh)
        if not isinstance(data, (dict, list)) or not data:
            raise ValueError("MIA JSON has no attack data")
        attack_names = {"A0_loss_final_model", "A1_shared_grad_align",
                        "A1_shared_loss_delta", "A1full_grad_align",
                        "A1full_loss_delta"}
        rows = []
        def scalar(v):
            return v is None or isinstance(v, (int, float, str, bool))
        def walk(obj, path=""):
            if isinstance(obj, dict):
                # Recognize known attacks even when nested, and generic attack
                # records with ROC-AUC fields; do not invent missing metrics.
                keys = set(obj)
                auc_keys = {"roc_auc", "auc", "roc_auc_score", "ROC_AUC", "ROC-AUC"}
                leaf = {str(k): v for k, v in obj.items() if scalar(v)}
                named_attack = path.split(".")[-1] in attack_names
                named_record = isinstance(obj.get("attack"), str)
                if leaf and (named_attack or named_record or bool(keys & auc_keys)):
                    row = {"seed": int(SEED), "client_id": CLIENT_ID,
                           "attack": obj.get("attack", path.split(".")[-1] or "unknown")}
                    row.update(leaf)
                    rows.append(row)
                for k, v in obj.items():
                    if isinstance(v, (dict, list)):
                        walk(v, f"{path}.{k}" if path else str(k))
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    walk(v, f"{path}.{i}" if path else str(i))
        walk(data)
        # Require actual measured AUC rather than a CSV of metadata only.
        auc_keys = ("roc_auc", "auc", "roc_auc_score", "ROC_AUC", "ROC-AUC")
        valid = [r for r in rows if any(
            isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)
            and np.isfinite(float(r[k])) and 0.0 <= float(r[k]) <= 1.0
            for k in auc_keys)]
        if not valid:
            raise ValueError("MIA JSON produced no recognizable numeric ROC-AUC attack records; inspect JSON schema")
        # A successful MIA run must contain every requested attack exactly once.
        present = [str(r.get("attack", "")) for r in valid]
        missing = sorted(attack_names - set(present))
        duplicated = sorted(name for name in attack_names if present.count(name) != 1 and name in present)
        if missing or duplicated:
            raise ValueError(f"Incomplete MIA attacks: missing={missing}; duplicated={duplicated}")
        pd.DataFrame(valid).to_csv(metrics_path, index=False)
        if not metrics_path.is_file() or metrics_path.stat().st_size == 0:
            raise RuntimeError("MIA metrics CSV was not written")
        status.update(status="completed", attacks_exported=len(valid),
                      metrics_csv_created=True)
        write_status()
        print(f"[{CLIENT_ID}] MIA verified: {mia_path} and {metrics_path}", flush=True)
    except Exception as exc:
        status.update(status="failed", error=repr(exc),
                      traceback=traceback.format_exc(), metrics_csv_created=False)
        write_status()
        print(f"[{CLIENT_ID}] MIA FAILED: {exc}", flush=True)
        raise


EPS = 0.001

GAMMA_GLOBAL_INIT = 0.50
ETA = float(os.environ.get("ETA_OVERRIDE", "0.05"))
TAU = 0.05

GAMMA_MIN = 0.10
GAMMA_MAX = 0.90


# ============================================================
# Data / Paths
# ============================================================

BASE_DIR = Path(os.environ.get("EXP5_ROOT", "/nfs/aalqahtani/PFTL/phase_three/Experiment5_PFTL_Label_Flipping"))

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/nfs/aalqahtani/PFTL/datasets/phase_two_datasets"))

CSV_PATH = os.environ.get(
    "CSV_PATH",
    str(
        DATA_ROOT
        / "ton_iot_10_virtual_clients"
        / "ton_iot_client04.csv"
    )
)

LABEL_COL = os.environ.get(
    "LABEL_COL",
    "Attack"
)

CLASS_NAMES = [
    "Benign",
    "xss",
    "password",
    "injection",
    "ransomware",
    "scanning",
    "backdoor",
    "mitm",
    "ddos",
    "dos",
]

CLASS_TO_ID = {
    name: idx
    for idx, name in enumerate(CLASS_NAMES)
}

NUM_CLASSES = len(CLASS_NAMES)


# ============================================================
# Output Directory
# ============================================================
#
# Separate folder for every:
# condition / gate / seed / client
#
# This prevents accidental mixing of old and new runs.
# ============================================================

GATE_NAME = (
    "gate_on"
    if GATE_ENABLED
    else "gate_off"
)

RUN_ID = (
    f"{EXPERIMENT}_"
    f"{ATTACK_CONDITION}_"
    f"{GATE_NAME}_"
    f"seed{SEED}"
)

DEFAULT_OUT_DIR = (
    BASE_DIR
    / "pftl_logs"
    / ATTACK_CONDITION
    / GATE_NAME
    / f"seed_{SEED}"
    / f"{CLIENT_ID}_transformer"
)

OUT_DIR = Path(
    os.environ.get(
        "OUT_DIR",
        str(DEFAULT_OUT_DIR)
    )
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Log Files
# ============================================================

COMM_LOG = OUT_DIR / (
    f"{CLIENT_ID}_comm_log.csv"
)

METRICS_LOG = OUT_DIR / (
    f"{CLIENT_ID}_metrics_log.csv"
)

CURVE_CSV = OUT_DIR / (
    f"{CLIENT_ID}_local_vs_global_curve.csv"
)

FINAL_TEST_CSV = OUT_DIR / (
    f"{CLIENT_ID}_pftl_final_metrics.csv"
)

ATTACK_LOG = OUT_DIR / (
    f"{CLIENT_ID}_attack_summary.csv"
)


# ============================================================
# Split
# ============================================================

TEST_SIZE = 0.15

VAL_SIZE_FROM_TRAIN = (
    0.17647058823529413
)


# ============================================================
# Training
# ============================================================

EPOCHS_PER_ROUND = int(os.environ.get("EPOCHS_PER_ROUND", "1"))
BATCH_SIZE = 128
LR = 1e-3


# ============================================================
# Networking
# ============================================================

MAX_GRPC_MSG = 50 * 1024 * 1024

WAIT_FOR_SERVER_MAX_SEC = 600
WAIT_FOR_SERVER_SLEEP_SEC = 2.0

BARRIER_TIMEOUT_SEC = 900
BARRIER_POLL_SEC = 1.0


# ============================================================
# Utilities
# ============================================================

def now_str():
    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def clip(x, lo, hi):
    return float(
        max(lo, min(hi, x))
    )


def safe_unpickle_weights(b):
    try:
        return pickle.loads(b)
    except Exception:
        return None


def is_valid_shared(weights_obj):
    return (
        isinstance(
            weights_obj,
            (list, tuple)
        )
        and len(weights_obj) == 2
    )


def predict_labels(
    model,
    X_batch,
    num_classes
):
    probs = model.predict(
        X_batch,
        batch_size=1024,
        verbose=0,
    )

    if num_classes == 2:
        return (
            probs.reshape(-1) >= 0.5
        ).astype(int)

    return np.argmax(
        probs,
        axis=1
    )


def eval_all_metrics(
    model,
    X_eval,
    y_eval,
    num_classes,
):
    y_hat = predict_labels(
        model,
        X_eval,
        num_classes
    )

    acc = float(
        accuracy_score(
            y_eval,
            y_hat
        )
    )

    mp, mr, mf1, _ = (
        precision_recall_fscore_support(
            y_eval,
            y_hat,
            average="macro",
            zero_division=0,
        )
    )

    wp, wr, wf1, _ = (
        precision_recall_fscore_support(
            y_eval,
            y_hat,
            average="weighted",
            zero_division=0,
        )
    )

    return (
        acc,
        float(mp),
        float(mr),
        float(mf1),
        float(wp),
        float(wr),
        float(wf1),
    )


# ============================================================
# Label-Flipping Attack
# ============================================================

def apply_label_flipping_attack(
    y_clean,
    flip_rate,
    seed,
    num_classes
):
    """
    Deterministic cyclic label flipping.

        y -> (y + 1) mod K

    Only selected training labels are changed.

    Validation and test labels are NOT passed
    to this function and therefore remain clean.
    """

    y_clean = np.asarray(
        y_clean,
        dtype=np.int32
    )

    y_attacked = y_clean.copy()

    if flip_rate <= 0.0:
        return (
            y_attacked,
            np.array([], dtype=int)
        )

    if not 0.0 <= flip_rate <= 1.0:
        raise ValueError(
            "LABEL_FLIP_RATE must be "
            "between 0 and 1."
        )

    n_samples = len(y_clean)

    if flip_rate >= 1.0:
        selected_idx = np.arange(
            n_samples
        )
    else:
        rng = np.random.default_rng(
            seed
        )

        n_flip = int(
            round(
                flip_rate * n_samples
            )
        )

        selected_idx = rng.choice(
            n_samples,
            size=n_flip,
            replace=False,
        )

    y_attacked[selected_idx] = (
        y_clean[selected_idx] + 1
    ) % num_classes

    return (
        y_attacked,
        selected_idx
    )


# ============================================================
# Gate + Adaptive Gamma
# ============================================================

def apply_unified_safety_adaptation(
    gamma_global,
    f1_local,
    f1_mixed,
    eps=EPS,
    eta=ETA,
    tau=TAU,
    adapt_gamma=ADAPT_GAMMA,
):
    delta = float(
        f1_mixed - f1_local
    )

    gate_margin = float(
        delta - float(eps)
    )

    # -----------------------------------------
    # Gate OFF condition
    # -----------------------------------------
    #
    # Collaborative candidate is always used.
    #
    # We still calculate delta and margin so
    # Gate ON/OFF can be compared afterward.
    # -----------------------------------------

    if not GATE_ENABLED and not GATE_OFF_ADAPT:

        switch_on = 1

        return (
            1.0 - float(gamma_global),
            float(gamma_global),
            delta,
            gate_margin,
            switch_on,
        )

    # -----------------------------------------
    # Gate ON
    # -----------------------------------------

    switch_on = int(
        gate_margin >= 0.0
    ) if GATE_ENABLED else 1

    if adapt_gamma:

        step = float(eta) * float(
            np.tanh(
                gate_margin
                / max(
                    float(tau),
                    1e-8
                )
            )
        )

        gamma_global = clip(
            float(gamma_global) + step,
            GAMMA_MIN,
            GAMMA_MAX,
        )

    else:
        gamma_global = float(
            gamma_global
        )

    gamma_local = (
        1.0 - gamma_global
    )

    return (
        gamma_local,
        gamma_global,
        delta,
        gate_margin,
        switch_on,
    )


# ============================================================
# CSV Initialization
# ============================================================

def ensure_csv_headers():

    if not COMM_LOG.exists():

        with open(
            COMM_LOG,
            "w",
            newline=""
        ) as f:

            csv.writer(f).writerow([
                "experiment",
                "run_id",
                "condition",
                "seed",
                "client_id",
                "architecture",
                "round",
                "is_malicious",
                "attack_fraction",
                "label_flip_rate",
                "gate_enabled",
                "bytes_sent",
                "rtt_sec",
                "barrier_wait_sec",
                "timestamp",
            ])

    if not METRICS_LOG.exists():

        with open(
            METRICS_LOG,
            "w",
            newline=""
        ) as f:

            csv.writer(f).writerow([
                "experiment",
                "run_id",
                "condition",

                "seed",
                "client_id",
                "architecture",

                "round",
                "stage",

                "is_malicious",
                "attack_type",
                "attack_fraction",
                "label_flip_rate",
                "gate_enabled",

                "train_loss",
                "train_acc",

                "val_loss",
                "val_acc",

                "acc",

                "macro_precision",
                "macro_recall",
                "macro_f1",

                "weighted_precision",
                "weighted_recall",
                "weighted_f1",

                "switch_on",
                "eps",
                "gate_margin",

                "gamma_local",
                "gamma_global",

                "delta_macro_f1_mixed_minus_local",

                "sent_weights_type",

                "local_train_time_sec",
                "mix_time_sec",
                "round_total_time_sec",

                "timestamp",
            ])

    if not CURVE_CSV.exists():

        with open(
            CURVE_CSV,
            "w",
            newline=""
        ) as f:

            csv.writer(f).writerow([
                "experiment",
                "run_id",
                "condition",

                "seed",
                "client_id",
                "architecture",

                "round",

                "is_malicious",
                "attack_fraction",
                "label_flip_rate",
                "gate_enabled",

                "local_macro_f1",
                "mixed_macro_f1",
                "delta_macro_f1",

                "eps",
                "gate_margin",
                "switch_on",

                "gamma_local",
                "gamma_global",

                "sent_weights_type",

                "timestamp",
            ])


# ============================================================
# Final Test Result
# ============================================================

def save_final_test_result(
    acc,
    macro_p,
    macro_r,
    macro_f1,
    weighted_p,
    weighted_r,
    weighted_f1,
    total_pftl_time_sec,
    total_local_training_time_sec,
    total_round_time_sec,
    total_bytes_sent,
    total_parameters,
    flipped_training_samples,
    total_training_samples,
):

    final_row = {

        "experiment": EXPERIMENT,
        "run_id": RUN_ID,
        "condition": ATTACK_CONDITION,

        "client_id": CLIENT_ID,
        "method": "PFTL",
        "architecture": ARCHITECTURE,

        "seed": int(SEED),

        "is_malicious": int(
            IS_MALICIOUS
        ),

        "attack_type": (
            ATTACK_TYPE
            if IS_MALICIOUS
            else "none"
        ),

        "malicious_clients":
            MALICIOUS_CLIENTS,

        "attack_fraction":
            float(ATTACK_FRACTION),

        "label_flip_rate":
            float(LABEL_FLIP_RATE if IS_MALICIOUS else 0.0),

        "flipped_training_samples":
            int(flipped_training_samples),

        "total_training_samples":
            int(total_training_samples),

        "gate_enabled":
            int(GATE_ENABLED),

        "rounds":
            int(NUM_ROUNDS),

        "epochs_per_round":
            int(EPOCHS_PER_ROUND),

        "batch_size":
            int(BATCH_SIZE),

        "learning_rate":
            float(LR),

        "private_adapter_dim":
            int(PRIVATE_DIM),

        "shared_dim":
            int(SHARED_DIM),

        "num_classes":
            int(NUM_CLASSES),

        "total_parameters":
            int(total_parameters),

        "total_pftl_time_sec":
            float(total_pftl_time_sec),

        "total_local_training_time_sec":
            float(
                total_local_training_time_sec
            ),

        "total_round_time_sec":
            float(total_round_time_sec),

        "total_bytes_sent":
            int(total_bytes_sent),

        "test_accuracy":
            float(acc),

        "test_macro_precision":
            float(macro_p),

        "test_macro_recall":
            float(macro_r),

        "test_macro_f1":
            float(macro_f1),

        "test_weighted_precision":
            float(weighted_p),

        "test_weighted_recall":
            float(weighted_r),

        "test_weighted_f1":
            float(weighted_f1),

        "timestamp":
            now_str(),
    }

    pd.DataFrame(
        [final_row]
    ).to_csv(
        FINAL_TEST_CSV,
        index=False
    )

    print(
        "\nFinal result saved:",
        FINAL_TEST_CSV
    )


# ============================================================
# Stage Logging
# ============================================================

def log_stage_row(
    round_id,
    stage,

    train_loss,
    train_acc,

    val_loss,
    val_acc,

    acc,
    mp,
    mr,
    mf1,
    wp,
    wr,
    wf1,

    switch_on,
    gate_margin,

    gamma_local,
    gamma_global,

    delta_f1,

    sent_type,

    local_train_time,
    mix_time,
    round_total_time,
):

    with open(
        METRICS_LOG,
        "a",
        newline=""
    ) as f:

        csv.writer(f).writerow([

            EXPERIMENT,
            RUN_ID,
            ATTACK_CONDITION,

            int(SEED),
            CLIENT_ID,
            ARCHITECTURE,

            int(round_id),
            str(stage),

            int(IS_MALICIOUS),

            (
                ATTACK_TYPE
                if IS_MALICIOUS
                else "none"
            ),

            float(ATTACK_FRACTION),
            float(LABEL_FLIP_RATE),
            int(GATE_ENABLED),

            f"{float(train_loss):.6f}",
            f"{float(train_acc):.6f}",

            f"{float(val_loss):.6f}",
            f"{float(val_acc):.6f}",

            f"{float(acc):.6f}",

            f"{float(mp):.6f}",
            f"{float(mr):.6f}",
            f"{float(mf1):.6f}",

            f"{float(wp):.6f}",
            f"{float(wr):.6f}",
            f"{float(wf1):.6f}",

            int(switch_on),

            f"{float(EPS):.6f}",

            f"{float(gate_margin):+.6f}",

            f"{float(gamma_local):.6f}",
            f"{float(gamma_global):.6f}",

            f"{float(delta_f1):+.6f}",

            str(sent_type),

            f"{float(local_train_time):.4f}",
            f"{float(mix_time):.4f}",
            f"{float(round_total_time):.4f}",

            now_str(),
        ])


# ============================================================
# Transformer Model
# ============================================================

class FeatureIdentityEmbedding(layers.Layer):
    """Learned identity vector for each fixed IDS feature/token."""

    def __init__(
        self,
        num_features,
        embed_dim,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_features = int(num_features)
        self.embed_dim = int(embed_dim)

    def build(self, input_shape):
        self.feature_embeddings = self.add_weight(
            name="feature_embeddings",
            shape=(
                1,
                self.num_features,
                self.embed_dim,
            ),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return (
            inputs
            + self.feature_embeddings
        )


def transformer_block(
    x,
    embed_dim,
    num_heads,
    key_dim,
    ff_dim,
    dropout_rate
):

    attention_output = (
        layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=dropout_rate,
            name="private_multihead_attention",
        )(
            x,
            x
        )
    )

    attention_output = layers.Dropout(
        dropout_rate,
        name="private_attention_dropout"
    )(attention_output)

    x = layers.Add(
        name="private_attention_residual"
    )([
        x,
        attention_output
    ])

    x = layers.LayerNormalization(
        epsilon=1e-6,
        name="private_attention_norm"
    )(x)

    ff_output = layers.Dense(
        ff_dim,
        activation="relu",
        name="private_transformer_ff1"
    )(x)

    ff_output = layers.Dropout(
        dropout_rate,
        name="private_transformer_ff_dropout"
    )(ff_output)

    ff_output = layers.Dense(
        embed_dim,
        activation=None,
        name="private_transformer_ff2"
    )(ff_output)

    x = layers.Add(
        name="private_ff_residual"
    )([
        x,
        ff_output
    ])

    x = layers.LayerNormalization(
        epsilon=1e-6,
        name="private_ff_norm"
    )(x)

    return x


def build_transformer(
    input_shape,
    num_classes
):

    inp = layers.Input(
        shape=input_shape,
        name="input"
    )

    # Project each scalar IDS feature to an embedding.
    x = layers.Dense(
        EMBED_DIM,
        activation=None,
        name="private_feature_projection"
    )(inp)

    # Learned identity for each fixed IDS feature/token.
    x = FeatureIdentityEmbedding(
        num_features=input_shape[0],
        embed_dim=EMBED_DIM,
        name="private_feature_identity"
    )(x)

    x = transformer_block(
        x=x,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        key_dim=KEY_DIM,
        ff_dim=FF_DIM,
        dropout_rate=TRANSFORMER_DROPOUT,
    )

    x = layers.GlobalAveragePooling1D(
        name="private_transformer_pool"
    )(x)

    x = layers.Dense(
        PRIVATE_DENSE,
        activation="relu",
        name="private_transformer_dense"
    )(x)

    x = layers.Dropout(
        0.25,
        name="private_transformer_dropout"
    )(x)

    # Private adapter
    x = layers.Dense(
        PRIVATE_DIM,
        activation="relu",
        name="private_adapter"
    )(x)

    # ONLY this layer is federated by PFTL.
    x = layers.Dense(
        SHARED_DIM,
        activation="relu",
        name="shared_dense"
    )(x)

    # Private classifier
    out = layers.Dense(
        num_classes,
        activation=None,
        name="y_out"
    )(x)

    model = models.Model(
        inp,
        out,
        name=f"PFTL_{CLIENT_ID}_Transformer"
    )

    opt = optimizers.Adam(
        learning_rate=LR,
        clipnorm=1.0
    )

    model.compile(
        optimizer=opt,
        loss=(
            tf.keras.losses
            .SparseCategoricalCrossentropy(
                from_logits=True
            )
        ),
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


# ============================================================
# Client
# ============================================================

class Exp5PFTLClient4:

    def __init__(self):

        ensure_csv_headers()

        self.current_round = 0

        self.gamma_global = float(
            GAMMA_GLOBAL_INIT
        )

        self.gamma_local = (
            1.0 - self.gamma_global
        )

        self.channel = grpc.insecure_channel(
            SERVER_ADDRESS,
            options=[
                (
                    "grpc.max_send_message_length",
                    MAX_GRPC_MSG
                ),
                (
                    "grpc.max_receive_message_length",
                    MAX_GRPC_MSG
                ),
            ],
        )

        self.stub = (
            myproto_pb2_grpc
            .AggregatorStub(
                self.channel
            )
        )

        self._load_data()

        self.model = build_transformer(
            self.input_shape,
            self.num_classes
        )

        print(
            "\n===== MODEL ====="
        )

        self.model.summary()

        self.mia_rec = MIARecorder(self.model, keep_every=MIA_KEEP_EVERY) if MIA_ENABLE else None

        self.wait_for_aggregator_reachable()

        # Align round counter only.
        # Keep local initialization.
        _w, r = self.pull_global_shared()

        self.current_round = int(r)

        print(
            f"\n[{CLIENT_ID}] "
            f"Initial server round={r}"
        )


    # ========================================================
    # gRPC
    # ========================================================

    def wait_for_aggregator_reachable(
        self
    ):

        t0 = time.perf_counter()

        print(
            f"\n[{CLIENT_ID}] "
            f"Waiting for aggregator "
            f"at {SERVER_ADDRESS} ..."
        )

        while True:

            try:

                _w, r = (
                    self.pull_global_shared()
                )

                print(
                    f"[{CLIENT_ID}] "
                    f"Aggregator reachable "
                    f"(server_round={r})"
                )

                return

            except Exception as e:

                if (
                    time.perf_counter() - t0
                    > WAIT_FOR_SERVER_MAX_SEC
                ):

                    raise RuntimeError(
                        f"[{CLIENT_ID}] "
                        f"Aggregator unavailable: "
                        f"{e}"
                    )

                time.sleep(
                    WAIT_FOR_SERVER_SLEEP_SEC
                )


    def pull_global_shared(self):

        resp = (
            self.stub.GetSharedWeights(
                myproto_pb2.EmptyRequest(),
                metadata=[
                    (
                        "client_id",
                        CLIENT_ID
                    )
                ],
            )
        )

        w = safe_unpickle_weights(
            resp.weights
        )

        return (
            w,
            int(resp.round)
        )


    def send_shared_update(
        self,
        shared_weights,
        num_samples
    ):

        payload = pickle.dumps(
            shared_weights
        )

        req = myproto_pb2.SharedUpdate(
            weights=payload,
            round=int(
                self.current_round
            ),
            num_samples=int(
                num_samples
            ),
        )

        t0 = time.perf_counter()

        ack = self.stub.SendSharedUpdate(
            req,
            metadata=[
                (
                    "client_id",
                    CLIENT_ID
                )
            ],
        )

        rtt = (
            time.perf_counter() - t0
        )

        ok = bool(
            getattr(
                ack,
                "ok",
                False
            )
        )

        return (
            ok,
            len(payload),
            rtt
        )


    def send_update_retry_once(
        self,
        shared_weights,
        num_samples
    ):

        ok, bytes_sent, rtt = (
            self.send_shared_update(
                shared_weights,
                num_samples
            )
        )

        if ok:
            return (
                ok,
                bytes_sent,
                rtt
            )

        _w, srv_round = (
            self.pull_global_shared()
        )

        if (
            int(srv_round)
            != int(self.current_round)
        ):

            self.current_round = int(
                srv_round
            )

        return self.send_shared_update(
            shared_weights,
            num_samples
        )


    def wait_for_server_round(
        self,
        target_round,
        timeout_sec
    ):

        t0 = time.perf_counter()

        while True:

            w, r = (
                self.pull_global_shared()
            )

            if int(r) >= int(
                target_round
            ):

                return (
                    w,
                    int(r),
                    time.perf_counter() - t0
                )

            if (
                time.perf_counter() - t0
                > timeout_sec
            ):

                return (
                    w,
                    int(r),
                    time.perf_counter() - t0
                )

            time.sleep(
                BARRIER_POLL_SEC
            )


    # ========================================================
    # Data
    # ========================================================

    def _load_data(self):

        print(
            "\n===== DATA CHECK ====="
        )

        print(
            "CSV:",
            CSV_PATH
        )

        if not os.path.exists(
            CSV_PATH
        ):
            raise FileNotFoundError(
                f"Dataset not found:\n"
                f"{CSV_PATH}"
            )

        df = pd.read_csv(
            CSV_PATH,
            low_memory=False
        )

        df.columns = (
            df.columns
            .astype(str)
            .str.replace(
                "\ufeff",
                "",
                regex=False
            )
            .str.strip()
        )

        if LABEL_COL not in df.columns:

            raise ValueError(
                f"Label column "
                f"'{LABEL_COL}' "
                f"not found."
            )

        label_names = (
            df[LABEL_COL]
            .astype(str)
            .str.replace(
                "\ufeff",
                "",
                regex=False
            )
            .str.replace(
                "�",
                "-",
                regex=False
            )
            .str.replace(
                r"\s+",
                " ",
                regex=True
            )
            .str.strip()
        )

        unknown = sorted(
            set(
                label_names.unique()
            )
            - set(CLASS_NAMES)
        )

        if unknown:

            raise ValueError(
                f"Unexpected labels: "
                f"{unknown}"
            )

        missing = sorted(
            set(CLASS_NAMES)
            - set(
                label_names.unique()
            )
        )

        if missing:

            raise ValueError(
                "Experiment 5 requires "
                "all 10 aligned classes. "
                f"Missing: {missing}"
            )

        y = (
            label_names
            .map(CLASS_TO_ID)
            .astype(np.int32)
            .to_numpy()
        )

        self.num_classes = (
            NUM_CLASSES
        )

        excluded_columns = {
            LABEL_COL,
            "source_row_id",
            "Label",
            "binary_label",
            "local_label_id",
            "semantic_label",
            "original_label",
        }

        X_df = (
            df.drop(
                columns=[
                    c
                    for c
                    in excluded_columns
                    if c in df.columns
                ],
                errors="ignore",
            )
            .select_dtypes(
                include=[np.number]
            )
            .copy()
        )

        X_df = (
            X_df
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .fillna(0.0)
        )

        X = X_df.values.astype(
            np.float32
        )

        self.feature_names = (
            X_df.columns.tolist()
        )

        # ------------------------------------------
        # Clean 70/15/15 split FIRST
        # ------------------------------------------

        (
            X_train,
            X_test,
            y_train_clean,
            y_test,
        ) = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=SEED,
            stratify=y,
        )

        (
            X_train,
            X_val,
            y_train_clean,
            y_val,
        ) = train_test_split(
            X_train,
            y_train_clean,
            test_size=(
                VAL_SIZE_FROM_TRAIN
            ),
            random_state=SEED,
            stratify=y_train_clean,
        )

        # ------------------------------------------
        # IMPORTANT:
        # Attack ONLY training labels
        # ------------------------------------------

        X_train, y_train_clean = _pr_subsample(X_train, y_train_clean)
        self.y_train_clean = (
            y_train_clean.copy()
        )

        if IS_MALICIOUS:

            (
                y_train,
                flipped_idx,
            ) = _pr_poison_labels(y_train_clean)

        else:

            y_train = (
                y_train_clean.copy()
            )

            flipped_idx = np.array(
                [],
                dtype=int
            )

        # Validation and test stay clean
        self.y_val = y_val.copy()
        self.y_test = y_test.copy()

        self.flipped_training_samples = (
            len(flipped_idx)
        )

        # ------------------------------------------
        # Scale using TRAIN features only
        # ------------------------------------------

        self.scaler = (
            StandardScaler()
        )

        X_train = (
            self.scaler
            .fit_transform(
                X_train
            )
        )

        X_val = (
            self.scaler
            .transform(
                X_val
            )
        )

        X_test = (
            self.scaler
            .transform(
                X_test
            )
        )

        self.X_train = (
            X_train.astype(
                np.float32
            )[..., np.newaxis]
        )

        self.X_val = (
            X_val.astype(
                np.float32
            )[..., np.newaxis]
        )

        self.X_test = (
            X_test.astype(
                np.float32
            )[..., np.newaxis]
        )

        self.y_train = y_train

        self.input_shape = (
            self.X_train.shape[1],
            1,
        )

        # Class weights are based on labels
        # actually used for local training.

        classes_idx = np.unique(
            self.y_train
        )

        cw = compute_class_weight(
            class_weight="balanced",
            classes=classes_idx,
            y=self.y_train,
        )

        self.class_weight = {
            int(i): float(w)
            for i, w
            in zip(
                classes_idx,
                cw
            )
        }

        # ------------------------------------------
        # Attack summary
        # ------------------------------------------

        actual_flip_rate = (
            self.flipped_training_samples
            / len(self.y_train)
        )

        attack_summary = {
            "experiment":
                EXPERIMENT,

            "run_id":
                RUN_ID,

            "condition":
                ATTACK_CONDITION,

            "seed":
                SEED,

            "client_id":
                CLIENT_ID,

            "architecture":
                ARCHITECTURE,

            "csv_path":
                CSV_PATH,

            "samples_total":
                len(X),

            "features":
                X.shape[1],

            "num_classes":
                NUM_CLASSES,

            "train_samples":
                len(self.X_train),

            "validation_samples":
                len(self.X_val),

            "test_samples":
                len(self.X_test),

            "is_malicious":
                int(IS_MALICIOUS),

            "attack_type":
                (
                    ATTACK_TYPE
                    if IS_MALICIOUS
                    else "none"
                ),

            "requested_flip_rate":
                (LABEL_FLIP_RATE if IS_MALICIOUS else 0.0),

            "actual_flip_rate":
                actual_flip_rate,

            "flipped_training_samples":
                self.flipped_training_samples,

            "validation_labels_clean":
                1,

            "test_labels_clean":
                1,

            "gate_enabled":
                int(GATE_ENABLED),

            "timestamp":
                now_str(),
        }

        pd.DataFrame(
            [attack_summary]
        ).to_csv(
            ATTACK_LOG,
            index=False
        )

        print(
            f"Client       : {CLIENT_ID}"
        )

        print(
            f"Architecture : "
            f"{ARCHITECTURE}"
        )

        print(
            f"Condition    : "
            f"{ATTACK_CONDITION}"
        )

        print(
            f"Seed         : {SEED}"
        )

        print(
            f"Samples      : {len(X)}"
        )

        print(
            f"Features     : "
            f"{X.shape[1]}"
        )

        print(
            f"Classes      : "
            f"{NUM_CLASSES}"
        )

        print(
            "Splits       :",
            len(self.X_train),
            len(self.X_val),
            len(self.X_test),
        )

        print(
            f"Malicious    : "
            f"{IS_MALICIOUS}"
        )

        print(
            f"Flip rate    : "
            f"{actual_flip_rate:.2%}"
        )

        print(
            f"Flipped      : "
            f"{self.flipped_training_samples}"
        )

        print(
            "Val labels   : CLEAN"
        )

        print(
            "Test labels  : CLEAN"
        )

        print(
            f"Gate enabled : "
            f"{GATE_ENABLED}"
        )

        print(
            f"Output       : "
            f"{OUT_DIR}"
        )


    # ========================================================
    # Shared Layer
    # ========================================================

    def get_shared(self):

        return (
            self.model
            .get_layer(
                "shared_dense"
            )
            .get_weights()
        )


    def set_shared(self, w):

        if not is_valid_shared(w):
            return

        if any(
            np.isnan(x).any()
            for x in w
        ):
            return

        (
            self.model
            .get_layer(
                "shared_dense"
            )
            .set_weights(
                list(w)
            )
        )


    def blend(
        self,
        local_w,
        global_w
    ):

        gl = float(
            self.gamma_local
        )

        gg = float(
            self.gamma_global
        )

        return [
            gl * l + gg * g
            for l, g
            in zip(
                local_w,
                global_w
            )
        ]


    # ========================================================
    # Training
    # ========================================================

    def train_one_epoch(self):

        hist = self.model.fit(
            self.X_train,
            self.y_train,

            validation_data=(
                self.X_val,
                self.y_val
            ),

            epochs=EPOCHS_PER_ROUND,
            batch_size=BATCH_SIZE,

            class_weight=(
                self.class_weight
            ),

            verbose=1,
        )

        train_loss = float(
            hist.history["loss"][0]
        )

        val_loss = float(
            hist.history[
                "val_loss"
            ][0]
        )

        train_acc = float(
            hist.history.get(
                "accuracy",
                [np.nan]
            )[0]
        )

        val_acc = float(
            hist.history.get(
                "val_accuracy",
                [np.nan]
            )[0]
        )

        return (
            train_loss,
            train_acc,
            val_loss,
            val_acc
        )


    # ========================================================
    # Main
    # ========================================================

    def run(self):

        pftl_start_time = (
            time.perf_counter()
        )

        total_local_training_time_sec = 0.0
        total_round_time_sec = 0.0
        total_bytes_sent = 0

        for local_iter in range(
            NUM_ROUNDS
        ):

            round_id = (
                local_iter + 1
            )

            round_start = (
                time.perf_counter()
            )

            # Align round only
            _w_srv, srv_round = (
                self.pull_global_shared()
            )

            if (
                int(srv_round)
                != int(
                    self.current_round
                )
            ):
                self.current_round = int(
                    srv_round
                )

            print(
                f"\n[{CLIENT_ID}] "
                f"===== Round "
                f"{round_id}/"
                f"{NUM_ROUNDS} ====="
            )

            # --------------------------------------
            # Local training
            # --------------------------------------

            t0 = time.perf_counter()

            if self.mia_rec is not None:

                self.mia_rec.start_round()

            (
                train_loss,
                train_acc,
                val_loss,
                val_acc,
            ) = self.train_one_epoch()

            local_train_time = (
                time.perf_counter()
                - t0
            )

            total_local_training_time_sec += (
                local_train_time
            )

            local_w = self.get_shared()

            if self.mia_rec is not None:

                self.mia_rec.end_local_training()

            # --------------------------------------
            # Local validation
            # CLEAN validation labels
            # --------------------------------------

            (
                local_acc,
                local_mp,
                local_mr,
                local_mf1,
                local_wp,
                local_wr,
                local_wf1,
            ) = eval_all_metrics(
                self.model,
                self.X_val,
                self.y_val,
                self.num_classes,
            )

            # --------------------------------------
            # Global + candidate mixture
            # --------------------------------------

            t1 = time.perf_counter()

            global_w, _ = (
                self.pull_global_shared()
            )

            if not is_valid_shared(
                global_w
            ):
                global_w = local_w

            mixed_w = self.blend(
                local_w,
                global_w
            )

            self.set_shared(
                mixed_w
            )

            mix_time = (
                time.perf_counter()
                - t1
            )

            # --------------------------------------
            # Candidate validation
            # CLEAN validation labels
            # --------------------------------------

            (
                mixed_acc,
                mixed_mp,
                mixed_mr,
                mixed_mf1,
                mixed_wp,
                mixed_wr,
                mixed_wf1,
            ) = eval_all_metrics(
                self.model,
                self.X_val,
                self.y_val,
                self.num_classes,
            )

            # --------------------------------------
            # Gate
            # --------------------------------------

            (
                self.gamma_local,
                self.gamma_global,
                delta_f1,
                gate_margin,
                switch_on,
            ) = (
                apply_unified_safety_adaptation(
                    self.gamma_global,
                    local_mf1,
                    mixed_mf1,
                )
            )

            if GATE_ENABLED:

                if switch_on:

                    sent_type = "mixed"
                    weights_to_send = (
                        mixed_w
                    )

                else:

                    # rollback
                    self.set_shared(
                        local_w
                    )

                    sent_type = "local"

                    weights_to_send = (
                        local_w
                    )

            else:

                # Gate OFF:
                # always keep/send candidate
                self.set_shared(
                    mixed_w
                )

                sent_type = "mixed"

                weights_to_send = (
                    mixed_w
                )

            print(
                f"[{CLIENT_ID}] "
                f"Local={local_mf1:.6f} | "
                f"Mixed={mixed_mf1:.6f} | "
                f"Delta={delta_f1:+.6f} | "
                f"Margin={gate_margin:+.6f} | "
                f"Gate="
                f"{'ON' if GATE_ENABLED else 'OFF'} | "
                f"Accept={switch_on} | "
                f"Send={sent_type} | "
                f"gamma_global="
                f"{self.gamma_global:.3f}"
            )

            # --------------------------------------
            # Curve log
            # --------------------------------------

            with open(
                CURVE_CSV,
                "a",
                newline=""
            ) as f:

                csv.writer(f).writerow([

                    EXPERIMENT,
                    RUN_ID,
                    ATTACK_CONDITION,

                    int(SEED),
                    CLIENT_ID,
                    ARCHITECTURE,

                    int(round_id),

                    int(IS_MALICIOUS),
                    float(
                        ATTACK_FRACTION
                    ),
                    float(
                        LABEL_FLIP_RATE
                    ),
                    int(GATE_ENABLED),

                    f"{local_mf1:.16f}",
                    f"{mixed_mf1:.16f}",
                    f"{delta_f1:+.16f}",

                    f"{EPS:.6f}",
                    f"{gate_margin:+.16f}",
                    int(switch_on),

                    f"{self.gamma_local:.16f}",
                    f"{self.gamma_global:.16f}",

                    sent_type,

                    now_str(),
                ])

            # --------------------------------------
            # Send
            # --------------------------------------

            (
                ok,
                bytes_sent,
                rtt,
            ) = (
                self.send_update_retry_once(
                    _pr_poison_upload(weights_to_send, global_w, round_id),
                    self.X_train.shape[0],
                )
            )

            total_bytes_sent += int(
                bytes_sent
            )

            # --------------------------------------
            # Barrier
            # --------------------------------------

            target_round = (
                int(
                    self.current_round
                ) + 1
            )

            (
                _w_new,
                new_round,
                waited,
            ) = self.wait_for_server_round(
                target_round,
                timeout_sec=(
                    BARRIER_TIMEOUT_SEC
                ),
            )

            barrier_wait = waited

            if (
                int(new_round)
                >= target_round
            ):

                self.current_round = int(
                    new_round
                )

            else:

                print(
                    f"[{CLIENT_ID}] "
                    f"Barrier timeout."
                )

            # --------------------------------------
            # Communication log
            # --------------------------------------

            with open(
                COMM_LOG,
                "a",
                newline=""
            ) as f:

                csv.writer(f).writerow([

                    EXPERIMENT,
                    RUN_ID,
                    ATTACK_CONDITION,

                    int(SEED),
                    CLIENT_ID,
                    ARCHITECTURE,

                    int(round_id),

                    int(IS_MALICIOUS),
                    float(
                        ATTACK_FRACTION
                    ),
                    float(
                        LABEL_FLIP_RATE
                    ),
                    int(GATE_ENABLED),

                    int(bytes_sent),
                    f"{float(rtt):.3f}",
                    f"{float(barrier_wait):.3f}",

                    now_str(),
                ])

            # --------------------------------------
            # Metrics log
            # --------------------------------------

            round_total_time = (
                time.perf_counter()
                - round_start
            )

            total_round_time_sec += (
                round_total_time
            )

            log_stage_row(
                round_id,
                "LOCAL",

                train_loss,
                train_acc,

                val_loss,
                val_acc,

                local_acc,
                local_mp,
                local_mr,
                local_mf1,

                local_wp,
                local_wr,
                local_wf1,

                switch_on,
                gate_margin,

                self.gamma_local,
                self.gamma_global,

                delta_f1,

                sent_type,

                local_train_time,
                mix_time,
                round_total_time,
            )

            log_stage_row(
                round_id,
                "MIXED",

                train_loss,
                train_acc,

                val_loss,
                val_acc,

                mixed_acc,
                mixed_mp,
                mixed_mr,
                mixed_mf1,

                mixed_wp,
                mixed_wr,
                mixed_wf1,

                switch_on,
                gate_margin,

                self.gamma_local,
                self.gamma_global,

                delta_f1,

                sent_type,

                local_train_time,
                mix_time,
                round_total_time,
            )


        # ====================================================
        # Runtime ends before final test
        # ====================================================

        total_pftl_time_sec = (
            time.perf_counter()
            - pftl_start_time
        )


        # ====================================================
        # FINAL CLEAN TEST
        # ====================================================

        print(
            f"\n[{CLIENT_ID}] "
            f"===== FINAL CLEAN TEST ====="
        )

        y_pred = predict_labels(
            self.model,
            self.X_test,
            self.num_classes,
        )

        # Final clean-test confusion matrix and IDS false-positive rate.
        # CLASS_NAMES explicitly maps Benign to index 0 in this experiment.
        cm_final = confusion_matrix(
            self.y_test, y_pred, labels=np.arange(self.num_classes)
        )
        benign_id = CLASS_TO_ID["Benign"]
        benign_total = int(cm_final[benign_id, :].sum())
        benign_correct = int(cm_final[benign_id, benign_id])
        benign_as_attack = benign_total - benign_correct
        ids_fpr = (
            benign_as_attack / benign_total if benign_total > 0 else np.nan
        )
        cm_file = OUT_DIR / f"{CLIENT_ID}_final_confusion_matrix.csv"
        pd.DataFrame(
            cm_final,
            index=[f"true_{name}" for name in CLASS_NAMES],
            columns=[f"pred_{name}" for name in CLASS_NAMES],
        ).to_csv(cm_file, index_label="actual_class")
        pd.DataFrame([dict(
            experiment=EXPERIMENT, run_id=RUN_ID, client_id=CLIENT_ID,
            seed=SEED, is_malicious=int(IS_MALICIOUS),
            gate_enabled=int(GATE_ENABLED),
            benign_class_id=benign_id, benign_class_name="Benign",
            actual_benign=benign_total, true_negative=benign_correct,
            false_positive=benign_as_attack,
            fpr_benign_as_attack=ids_fpr,
            fpr_definition="actual benign predicted as any attack / actual benign",
        )]).to_csv(
            OUT_DIR / f"{CLIENT_ID}_final_fpr.csv", index=False
        )
        print(
            f"[{CLIENT_ID}] FINAL IDS FPR: {ids_fpr:.6f} "
            f"(FP={benign_as_attack}, TN={benign_correct})", flush=True
        )

        acc = float(
            accuracy_score(
                self.y_test,
                y_pred
            )
        )

        (
            macro_p,
            macro_r,
            macro_f1,
            _,
        ) = (
            precision_recall_fscore_support(
                self.y_test,
                y_pred,
                average="macro",
                zero_division=0,
            )
        )

        (
            w_p,
            w_r,
            w_f1,
            _,
        ) = (
            precision_recall_fscore_support(
                self.y_test,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        )

        _pr_after_final_test(self, y_pred)

        save_final_test_result(
            acc=acc,

            macro_p=macro_p,
            macro_r=macro_r,
            macro_f1=macro_f1,

            weighted_p=w_p,
            weighted_r=w_r,
            weighted_f1=w_f1,

            total_pftl_time_sec=(
                total_pftl_time_sec
            ),

            total_local_training_time_sec=(
                total_local_training_time_sec
            ),

            total_round_time_sec=(
                total_round_time_sec
            ),

            total_bytes_sent=(
                total_bytes_sent
            ),

            total_parameters=(
                self.model.count_params()
            ),

            flipped_training_samples=(
                self.flipped_training_samples
            ),

            total_training_samples=(
                len(self.y_train)
            ),
        )

        # Preserve final IDS results even if MIA fails.
        _pr_run_mia_after_metrics(self)

        print(
            "\n===== FINAL TEST RESULTS ====="
        )

        print(
            f"Accuracy : {acc:.6f}"
        )

        print(
            f"Macro-F1 : {macro_f1:.6f}"
        )

        print(
            f"Weighted-F1 : {w_f1:.6f}"
        )

        print(
            "\n===== ATTACK ====="
        )

        print(
            f"Condition : "
            f"{ATTACK_CONDITION}"
        )

        print(
            f"Malicious : "
            f"{IS_MALICIOUS}"
        )

        print(
            f"Training labels flipped : "
            f"{self.flipped_training_samples}"
            f"/{len(self.y_train)}"
        )

        print(
            "Validation labels : CLEAN"
        )

        print(
            "Test labels       : CLEAN"
        )

        print(
            f"Gate enabled      : "
            f"{GATE_ENABLED}"
        )

        print(
            "\n===== CLASSIFICATION REPORT ====="
        )

        print(
            classification_report(
                self.y_test,
                y_pred,
                target_names=(
                    CLASS_NAMES
                ),
                zero_division=0,
            )
        )

        print(
            "\n===== CONFUSION MATRIX ====="
        )

        print(
            confusion_matrix(
                self.y_test,
                y_pred
            )
        )

        print(
            "\n===== TIME / COMM ====="
        )

        print(
            f"Total PFTL time : "
            f"{total_pftl_time_sec:.3f} sec"
        )

        print(
            f"Local training  : "
            f"{total_local_training_time_sec:.3f} sec"
        )

        print(
            f"Round time      : "
            f"{total_round_time_sec:.3f} sec"
        )

        print(
            f"Bytes sent      : "
            f"{total_bytes_sent:,}"
        )

        print(
            f"Parameters      : "
            f"{self.model.count_params():,}"
        )

        print(
            "\n===== SAVED ====="
        )

        print(
            "Output:",
            OUT_DIR
        )

        print(
            "Curve:",
            CURVE_CSV
        )

        print(
            "Metrics:",
            METRICS_LOG
        )

        print(
            "Comm:",
            COMM_LOG
        )

        print(
            "Attack:",
            ATTACK_LOG
        )

        print(
            "Final:",
            FINAL_TEST_CSV
        )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    Exp5PFTLClient4().run()