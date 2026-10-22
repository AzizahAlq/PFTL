#!/usr/bin/env python3.10
# ============================================================
# Phase One - FedClassAvg - Client 5
# Dataset: UNSW-NB15
#
# ============================================================

import os
import random

# ============================================================
# MANUALLY CHANGE ONLY THIS VALUE FOR EACH RUN
# ============================================================

SEED = int(os.environ.get("SEED", "32"))
# 30 seeds:
# 32, 123, 12, 999, 308, 5, 77, 45, 101, 190,
# 17, 42, 88, 202, 314, 512, 777, 888, 2026, 4096,
# 7, 21, 55, 66, 111, 256, 333, 444, 1024, 2048

SPLIT_SEED = SEED

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np

random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf

tf.random.set_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

import time
import csv
import pickle
import grpc
from datetime import datetime

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)

from tensorflow.keras import (
    models,
    layers,
    initializers,
    optimizers,
)

import myproto_pb2
import myproto_pb2_grpc


# ============================================================
# FEDERATION
# ============================================================

SERVER_ADDRESS = f"localhost:{os.environ.get('PORT', '50051')}"

CLIENT_ID = "client5"
DATASET_NAME = "UNSW-NB15"

DATA_PATH = (
    "/Users/azizahalq/Desktop/PFTL_Binary/"
    "Datasets_processed/D3_CICIOT2023/"
    "final_balanced_nusw_nb15_minmax.csv"
)

LABEL_COL = "binary_label"


# ============================================================
# TRAINING
# ============================================================

NUM_ROUNDS = 8
BATCH_SIZE = 256
LOCAL_EPOCHS = 1

BARRIER_POLL_SEC = 1.0
SYNC_TIMEOUT_SEC = 600.0

CONV_FILTERS = 4
PRIVATE_DIM = 4
HIDDEN_DIM = 4

LR = 1e-3

METHOD = "fedclassavg_clf_only"

# FedClassAvg = classifier only
SHARED_LAYER_NAMES = ["clf"]

TEST_SIZE = 0.20
VAL_SIZE = 0.10


# ============================================================
# LOGGING
# ============================================================

LOG_DIR = os.path.join(
    "logs",
    METHOD,
)

os.makedirs(
    LOG_DIR,
    exist_ok=True,
)

COMM_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_comm.csv",
)

METRICS_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_metrics.csv",
)

SUMMARY_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_local_global_macro_f1_by_round.csv",
)

FINAL_30SEEDS_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_FedClassAvg_30seeds_final.csv",
)


# ============================================================
# HEADERS
# ============================================================

COMM_HEADER = [
    "timestamp",
    "method",
    "dataset",
    "seed",
    "client",
    "round",
    "bytes_sent",
    "bytes_recv",
    "rtt_sec",
    "train_time_sec",
    "server_round_after",
]

METRICS_HEADER = [
    "timestamp",
    "method",
    "dataset",
    "seed",
    "client",
    "round",
    "phase",
    "acc",
    "prec_macro",
    "rec_macro",
    "f1_macro",
    "prec_weighted",
    "rec_weighted",
    "f1_weighted",
    "prec0",
    "rec0",
    "f10",
    "prec1",
    "rec1",
    "f11",
    "tn",
    "fp",
    "fn",
    "tp",
]

SUMMARY_HEADER = [
    "timestamp",
    "method",
    "dataset",
    "seed",
    "client",
    "round",
    "local_macro_f1",
    "global_macro_f1",
]

FINAL_30SEEDS_HEADER = [
    "seed",
    "client",
    "dataset",
    "method",
    "final_round",
    "macro_f1",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
    "weighted_precision",
    "weighted_recall",
    "prec0",
    "rec0",
    "f10",
    "prec1",
    "rec1",
    "f11",
    "tn",
    "fp",
    "fn",
    "tp",
]


# ============================================================
# CSV HELPERS
# ============================================================

def ensure_csv(path, header):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)


def append_csv(path, row, header):
    ensure_csv(path, header)

    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


def now_ts():
    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


# ============================================================
# SAVE FINAL RESULT
#
# One final row for each seed.
# If a seed is accidentally rerun, replace its previous row.
# ============================================================

def save_final_seed_result(path, m, final_round):
    new_row = {
        "seed": int(SEED),
        "client": CLIENT_ID,
        "dataset": DATASET_NAME,
        "method": METHOD,
        "final_round": int(final_round),
        "macro_f1": round(float(m["mf1"]), 6),
        "accuracy": round(float(m["acc"]), 6),
        "macro_precision": round(float(m["mp"]), 6),
        "macro_recall": round(float(m["mr"]), 6),
        "weighted_f1": round(float(m["wf1"]), 6),
        "weighted_precision": round(float(m["wp"]), 6),
        "weighted_recall": round(float(m["wr"]), 6),
        "prec0": round(float(m["prec0"]), 6),
        "rec0": round(float(m["rec0"]), 6),
        "f10": round(float(m["f10"]), 6),
        "prec1": round(float(m["prec1"]), 6),
        "rec1": round(float(m["rec1"]), 6),
        "f11": round(float(m["f11"]), 6),
        "tn": int(m["tn"]),
        "fp": int(m["fp"]),
        "fn": int(m["fn"]),
        "tp": int(m["tp"]),
    }

    seed_order = [
        32, 123, 12, 999, 308, 5, 77, 45, 101, 190,
        17, 42, 88, 202, 314, 512, 777, 888, 2026, 4096,
        7, 21, 55, 66, 111, 256, 333, 444, 1024, 2048
    ]

    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            old_df = pd.read_csv(path)
            if "seed" in old_df.columns:
                old_df["seed"] = pd.to_numeric(old_df["seed"], errors="coerce")
                old_df = old_df[old_df["seed"] != int(SEED)]
            final_df = pd.concat([old_df, pd.DataFrame([new_row])], ignore_index=True)
        except Exception as e:
            print(f"[{CLIENT_ID}] WARNING: Could not read existing 30-seed CSV: {e}")
            final_df = pd.DataFrame([new_row])
    else:
        final_df = pd.DataFrame([new_row])

    order_map = {s: i for i, s in enumerate(seed_order)}
    final_df["_seed_order"] = final_df["seed"].map(order_map).fillna(len(seed_order))
    final_df = final_df.sort_values("_seed_order").drop(columns=["_seed_order"])

    tmp_path = path + ".tmp"
    final_df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)

    print("\n" + "=" * 70)
    print(f"[{CLIENT_ID}] FINAL 30-SEED ROW SAVED")
    print("=" * 70)
    print(f"Seed       : {SEED}")
    print(f"Final round: {final_round}")
    print(f"Macro-F1   : {m['mf1']:.6f}")
    print(f"Accuracy   : {m['acc']:.6f}")
    print(f"CSV        : {path}")
    print(f"Rows saved : {len(final_df)}/30")
    print("=" * 70)


# ============================================================
# DATA
# ============================================================

def load_dataset():

    df = pd.read_csv(
        DATA_PATH,
        encoding="ISO-8859-1",
        low_memory=False,
    )

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    if LABEL_COL not in df.columns:

        raise ValueError(
            f"[{CLIENT_ID}] "
            f"'{LABEL_COL}' not found. "
            f"Example cols: "
            f"{df.columns.tolist()[:25]}"
        )

    y = df[
        LABEL_COL
    ].astype(int)

    X = df.drop(
        columns=[
            LABEL_COL
        ],
        errors="ignore",
    )

    X = X.apply(
        pd.to_numeric,
        errors="coerce",
    )

    X = X.replace(
        [
            np.inf,
            -np.inf,
        ],
        np.nan,
    ).fillna(0.0)

    # ========================================================
    # TEST = 20%
    # ========================================================

    (
        X_trainval,
        X_test,
        y_trainval,
        y_test,
    ) = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SPLIT_SEED,
        stratify=y,
    )

    # ========================================================
    # VALIDATION = 10% OF TOTAL
    # ========================================================

    val_frac = (
        VAL_SIZE
        / (1.0 - TEST_SIZE)
    )

    (
        X_train,
        X_val,
        y_train,
        y_val,
    ) = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_frac,
        random_state=SPLIT_SEED,
        stratify=y_trainval,
    )

    # ========================================================
    # STANDARDIZE
    # ========================================================

    sc = StandardScaler()

    X_train = sc.fit_transform(
        X_train
    )

    X_val = sc.transform(
        X_val
    )

    X_test = sc.transform(
        X_test
    )

    nf = X_train.shape[1]

    X_train = X_train.reshape(
        (-1, nf, 1)
    ).astype(
        "float32"
    )

    X_val = X_val.reshape(
        (-1, nf, 1)
    ).astype(
        "float32"
    )

    X_test = X_test.reshape(
        (-1, nf, 1)
    ).astype(
        "float32"
    )

    print(
        f"[{CLIENT_ID}] Dataset = "
        f"{DATASET_NAME}"
    )

    print(
        f"[{CLIENT_ID}] Seed = "
        f"{SEED}"
    )

    print(
        f"[{CLIENT_ID}] Train = "
        f"{len(y_train)}, "
        f"Val = {len(y_val)}, "
        f"Test = {len(y_test)}"
    )

    print(
        f"[{CLIENT_ID}] Features = "
        f"{nf}"
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train.values,
        y_val.values,
        y_test.values,
        nf,
    )


# ============================================================
# MODEL
# ============================================================

def build_model(
    input_steps,
):

    ki = initializers.GlorotUniform(
        seed=SEED
    )

    bi = initializers.Zeros()

    return models.Sequential([

        layers.Input(
            shape=(
                input_steps,
                1,
            )
        ),

        layers.Conv1D(
            CONV_FILTERS,
            5,
            activation="relu",
            padding="same",
            name="input_adapter",
            kernel_initializer=ki,
            bias_initializer=bi,
        ),

        layers.MaxPooling1D(
            2,
            name="pool",
        ),

        layers.GlobalAveragePooling1D(
            name="gap"
        ),

        layers.Dense(
            PRIVATE_DIM,
            activation="relu",
            name="feat1",
            kernel_initializer=ki,
            bias_initializer=bi,
        ),

        layers.Dense(
            HIDDEN_DIM,
            activation="relu",
            name="shared_dense",
            kernel_initializer=ki,
            bias_initializer=bi,
        ),

        layers.Dense(
            1,
            activation="sigmoid",
            name="clf",
            kernel_initializer=ki,
            bias_initializer=bi,
        ),
    ])


# ============================================================
# FEDCLASSAVG
# SHARE CLASSIFIER ONLY
# ============================================================

def get_shared_clf(
    model,
):

    w = model.get_layer(
        "clf"
    ).get_weights()

    if (
        not isinstance(
            w,
            (list, tuple),
        )
        or len(w) != 2
    ):

        raise ValueError(
            f"[{CLIENT_ID}] "
            f"clf weights invalid "
            f"(expected [W,b])."
        )

    if any(
        np.isnan(
            np.asarray(x)
        ).any()
        for x in w
    ):

        raise ValueError(
            f"[{CLIENT_ID}] "
            f"NaN in clf weights."
        )

    return {
        "clf": w
    }


def set_shared_clf(
    model,
    payload,
):

    if (
        not isinstance(
            payload,
            dict,
        )
        or not payload
    ):

        print(
            f"[{CLIENT_ID}] WARNING: "
            f"payload not dict/empty; skip."
        )

        return False

    w = payload.get(
        "clf",
        None,
    )

    if (
        w is None
        or not isinstance(
            w,
            (list, tuple),
        )
        or len(w) != 2
    ):

        print(
            f"[{CLIENT_ID}] WARNING: "
            f"missing/bad clf in payload; skip."
        )

        return False

    if any(
        np.isnan(
            np.asarray(x)
        ).any()
        for x in w
    ):

        print(
            f"[{CLIENT_ID}] WARNING: "
            f"NaN in clf payload; skip."
        )

        return False

    try:

        model.get_layer(
            "clf"
        ).set_weights(
            w
        )

        return True

    except Exception as e:

        print(
            f"[{CLIENT_ID}] WARNING: "
            f"could not set clf: {e}"
        )

        return False


# ============================================================
# METRICS
# ============================================================

def compute_metrics(
    model,
    X,
    y_true,
):

    probs = model.predict(
        X,
        verbose=0,
    ).reshape(-1)

    probs = np.nan_to_num(
        probs,
        nan=0.5,
    )

    y_pred = (
        probs >= 0.5
    ).astype(int)

    acc = float(
        accuracy_score(
            y_true,
            y_pred,
        )
    )

    (
        mp,
        mr,
        mf1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    (
        wp,
        wr,
        wf1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    (
        p_cls,
        r_cls,
        f_cls,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[
            0,
            1,
        ],
        average=None,
        zero_division=0,
    )

    prec0 = float(
        p_cls[0]
    )

    rec0 = float(
        r_cls[0]
    )

    f10 = float(
        f_cls[0]
    )

    prec1 = float(
        p_cls[1]
    )

    rec1 = float(
        r_cls[1]
    )

    f11 = float(
        f_cls[1]
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[
            0,
            1,
        ],
    )

    tn, fp, fn, tp = [
        int(x)
        for x in cm.ravel()
    ]

    return {
        "y_pred": y_pred,
        "cm": cm,

        "acc": acc,

        "mp": float(mp),
        "mr": float(mr),
        "mf1": float(mf1),

        "wp": float(wp),
        "wr": float(wr),
        "wf1": float(wf1),

        "prec0": prec0,
        "rec0": rec0,
        "f10": f10,

        "prec1": prec1,
        "rec1": rec1,
        "f11": f11,

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# ============================================================
# LOG METRICS
# ============================================================

def log_metrics(
    phase,
    rnd,
    m,
):

    append_csv(
        METRICS_CSV,
        [
            now_ts(),
            METHOD,
            DATASET_NAME,
            SEED,
            CLIENT_ID,

            int(rnd),
            phase,

            round(
                m["acc"],
                6,
            ),

            round(
                m["mp"],
                6,
            ),

            round(
                m["mr"],
                6,
            ),

            round(
                m["mf1"],
                6,
            ),

            round(
                m["wp"],
                6,
            ),

            round(
                m["wr"],
                6,
            ),

            round(
                m["wf1"],
                6,
            ),

            round(
                m["prec0"],
                6,
            ),

            round(
                m["rec0"],
                6,
            ),

            round(
                m["f10"],
                6,
            ),

            round(
                m["prec1"],
                6,
            ),

            round(
                m["rec1"],
                6,
            ),

            round(
                m["f11"],
                6,
            ),

            int(
                m["tn"]
            ),

            int(
                m["fp"]
            ),

            int(
                m["fn"]
            ),

            int(
                m["tp"]
            ),
        ],
        METRICS_HEADER,
    )


# ============================================================
# PRINT RESULTS
# ============================================================

def print_client5_style(
    title,
    m,
    y_true,
):

    print(
        f"\n[{CLIENT_ID}] "
        f"===== {title} ====="
    )

    print(
        "\n===== RESULTS ====="
    )

    print(
        f"Accuracy        : "
        f"{m['acc']:.6f}"
    )

    print(
        f"Macro-Precision : "
        f"{m['mp']:.6f}"
    )

    print(
        f"Macro-Recall    : "
        f"{m['mr']:.6f}"
    )

    print(
        f"Macro-F1        : "
        f"{m['mf1']:.6f}"
    )

    print(
        "\n===== WEIGHTED "
        "(support-weighted) METRICS ====="
    )

    print(
        f"Weighted-Precision : "
        f"{m['wp']:.6f}"
    )

    print(
        f"Weighted-Recall    : "
        f"{m['wr']:.6f}"
    )

    print(
        f"Weighted-F1        : "
        f"{m['wf1']:.6f}"
    )

    print(
        "\n==== Classification Report ===="
    )

    print(
        classification_report(
            y_true,
            m["y_pred"],
            zero_division=0,
        )
    )

    print(
        "\n==== Confusion Matrix ===="
    )

    print(
        m["cm"]
    )


# ============================================================
# CLIENT 5
# ============================================================

class FedClassAvgClient5:

    def __init__(self):

        (
            self.Xtr,
            self.Xva,
            self.Xte,
            self.ytr,
            self.yva,
            self.yte,
            self.nf,
        ) = load_dataset()

        # ====================================================
        # CLASS WEIGHTS
        # ====================================================

        classes = np.unique(
            self.ytr
        )

        cw = class_weight.compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=self.ytr,
        )

        self.class_weights = {
            int(c): float(w)
            for c, w in zip(
                classes,
                cw,
            )
        }

        print(
            f"[{CLIENT_ID}] "
            f"class_weight = "
            f"{self.class_weights}"
        )

        print(
            f"[{CLIENT_ID}] "
            f"RUNNING SEED = {SEED}"
        )

        print(
            f"[{CLIENT_ID}] "
            f"METHOD = {METHOD}"
        )

        print(
            f"[{CLIENT_ID}] "
            f"FEDERATED LAYER = clf ONLY"
        )

        # ====================================================
        # MODEL
        # ====================================================

        self.model = build_model(
            self.nf
        )

        self.model.compile(
            optimizer=optimizers.Adam(
                learning_rate=LR,
                clipnorm=1.0,
            ),

            loss="binary_crossentropy",

            metrics=[
                tf.keras.metrics.BinaryAccuracy(
                    name="accuracy"
                )
            ],
        )

        # ====================================================
        # GRPC
        # ====================================================

        self.channel = grpc.insecure_channel(
            SERVER_ADDRESS,
            options=[
                (
                    "grpc.max_send_message_length",
                    50 * 1024 * 1024,
                ),

                (
                    "grpc.max_receive_message_length",
                    50 * 1024 * 1024,
                ),
            ],
        )

        self.stub = (
            myproto_pb2_grpc
            .AggregatorStub(
                self.channel
            )
        )

        self.current_round = 0

        # ====================================================
        # CSV FILES
        # ====================================================

        ensure_csv(
            COMM_CSV,
            COMM_HEADER,
        )

        ensure_csv(
            METRICS_CSV,
            METRICS_HEADER,
        )

        ensure_csv(
            SUMMARY_CSV,
            SUMMARY_HEADER,
        )

        # ====================================================
        # BOOTSTRAP CLASSIFIER
        # ====================================================

        try:

            resp = self.stub.GetSharedWeights(
                myproto_pb2.EmptyRequest(),
                metadata=[
                    (
                        "client_id",
                        CLIENT_ID,
                    )
                ],
            )

            if resp.weights:

                try:

                    payload = pickle.loads(
                        resp.weights
                    )

                except Exception as e:

                    print(
                        f"[{CLIENT_ID}] "
                        f"WARNING: could not "
                        f"deserialize bootstrap "
                        f"payload: {e}"
                    )

                    payload = None

                if isinstance(
                    payload,
                    dict,
                ):

                    set_shared_clf(
                        self.model,
                        payload,
                    )

            self.current_round = int(
                resp.round
            )

            print(
                f"[{CLIENT_ID}] "
                f"Aggregator reachable "
                f"(server_round="
                f"{self.current_round}) "
                f"[bootstrap OK]"
            )

        except Exception as e:

            print(
                f"[{CLIENT_ID}] "
                f"Bootstrap failed: {e}"
            )


    # ========================================================
    # RUN
    # ========================================================

    def run(self):

        for loop_i in range(
            NUM_ROUNDS
        ):

            sent_round = int(
                self.current_round
            )

            target = (
                sent_round + 1
            )

            print(
                f"\n[{CLIENT_ID}] "
                f"===== Loop "
                f"{loop_i + 1}/{NUM_ROUNDS} "
                f"(server_round="
                f"{sent_round}) ====="
            )

            # =================================================
            # LOCAL TRAINING
            # =================================================

            t_train0 = (
                time.perf_counter()
            )

            self.model.fit(
                self.Xtr,
                self.ytr,

                epochs=LOCAL_EPOCHS,
                batch_size=BATCH_SIZE,

                verbose=0,
                shuffle=True,

                validation_data=(
                    self.Xva,
                    self.yva,
                ),

                class_weight=(
                    self.class_weights
                ),
            )

            train_time = (
                time.perf_counter()
                - t_train0
            )

            # =================================================
            # LOCAL METRICS
            # =================================================

            m_local = compute_metrics(
                self.model,
                self.Xte,
                self.yte,
            )

            log_metrics(
                "local_before_sync",
                sent_round,
                m_local,
            )

            print_client5_style(
                "TEST EVALUATION "
                "(local_before_sync)",
                m_local,
                self.yte,
            )

            local_mf1 = float(
                m_local["mf1"]
            )

            # =================================================
            # SEND CLASSIFIER ONLY
            # =================================================

            try:

                payload_bytes = pickle.dumps(
                    get_shared_clf(
                        self.model
                    ),

                    protocol=(
                        pickle.HIGHEST_PROTOCOL
                    ),
                )

            except Exception as e:

                print(
                    f"[{CLIENT_ID}] "
                    f"ERROR preparing "
                    f"clf payload: {e}"
                )

                continue

            bytes_sent = int(
                len(payload_bytes)
            )

            print(
                f"[{CLIENT_ID}] "
                f"Sending classifier only: "
                f"{bytes_sent} bytes"
            )

            t0 = (
                time.perf_counter()
            )

            # =================================================
            # SEND UPDATE
            # =================================================

            ack = self.stub.SendSharedUpdate(

                myproto_pb2.SharedUpdate(
                    weights=payload_bytes,
                    round=sent_round,

                    num_samples=int(
                        self.Xtr.shape[0]
                    ),
                ),

                metadata=[
                    (
                        "client_id",
                        CLIENT_ID,
                    )
                ],
            )

            if (
                hasattr(
                    ack,
                    "status",
                )
                and str(
                    ack.status
                ).upper().startswith(
                    "ERROR"
                )
            ):

                print(
                    f"[{CLIENT_ID}] "
                    f"Server rejected update: "
                    f"{ack.status} "
                    f"(server_round="
                    f"{getattr(ack, 'current_round', sent_round)})"
                )

                self.current_round = int(
                    getattr(
                        ack,
                        "current_round",
                        sent_round,
                    )
                )

                continue

            # =================================================
            # STRICT BARRIER
            # =================================================

            wait_start = (
                time.perf_counter()
            )

            while True:

                time.sleep(
                    BARRIER_POLL_SEC
                )

                resp = self.stub.GetSharedWeights(
                    myproto_pb2.EmptyRequest(),

                    metadata=[
                        (
                            "client_id",
                            CLIENT_ID,
                        )
                    ],
                )

                # =============================================
                # GLOBAL UPDATE READY
                # =============================================

                if int(
                    resp.round
                ) >= target:

                    rtt = (
                        time.perf_counter()
                        - t0
                    )

                    bytes_recv = int(
                        len(resp.weights)
                        if resp.weights
                        else 0
                    )

                    global_payload = None

                    if resp.weights:

                        try:

                            global_payload = (
                                pickle.loads(
                                    resp.weights
                                )
                            )

                        except Exception as e:

                            print(
                                f"[{CLIENT_ID}] "
                                f"WARNING: could not "
                                f"deserialize global "
                                f"classifier: {e}"
                            )

                            global_payload = None

                    # =========================================
                    # APPLY GLOBAL CLASSIFIER ONLY
                    # =========================================

                    if isinstance(
                        global_payload,
                        dict,
                    ):

                        set_shared_clf(
                            self.model,
                            global_payload,
                        )

                    self.current_round = int(
                        resp.round
                    )

                    # =========================================
                    # GLOBAL METRICS
                    # =========================================

                    m_global = compute_metrics(
                        self.model,
                        self.Xte,
                        self.yte,
                    )

                    log_metrics(
                        "global_after_sync",
                        self.current_round,
                        m_global,
                    )

                    print_client5_style(
                        "TEST EVALUATION "
                        "(global_after_sync)",
                        m_global,
                        self.yte,
                    )

                    global_mf1 = float(
                        m_global["mf1"]
                    )

                    # =========================================
                    # SUMMARY
                    # =========================================

                    append_csv(
                        SUMMARY_CSV,
                        [
                            now_ts(),
                            METHOD,
                            DATASET_NAME,
                            SEED,
                            CLIENT_ID,

                            int(
                                self.current_round
                            ),

                            round(
                                float(
                                    local_mf1
                                ),
                                6,
                            ),

                            round(
                                float(
                                    global_mf1
                                ),
                                6,
                            ),
                        ],
                        SUMMARY_HEADER,
                    )

                    # =========================================
                    # COMMUNICATION
                    # =========================================

                    append_csv(
                        COMM_CSV,
                        [
                            now_ts(),
                            METHOD,
                            DATASET_NAME,
                            SEED,
                            CLIENT_ID,

                            int(
                                sent_round
                            ),

                            int(
                                bytes_sent
                            ),

                            int(
                                bytes_recv
                            ),

                            round(
                                float(
                                    rtt
                                ),
                                6,
                            ),

                            round(
                                float(
                                    train_time
                                ),
                                6,
                            ),

                            int(
                                self.current_round
                            ),
                        ],
                        COMM_HEADER,
                    )

                    print(
                        f"[{CLIENT_ID}] "
                        f"Barrier passed -> "
                        f"server_round="
                        f"{self.current_round}"
                    )

                    break

                # =============================================
                # TIMEOUT
                # =============================================

                if (
                    time.perf_counter()
                    - wait_start
                ) > SYNC_TIMEOUT_SEC:

                    print(
                        f"[{CLIENT_ID}] "
                        f"WARNING: timeout after "
                        f"{SYNC_TIMEOUT_SEC}s "
                        f"waiting for global. "
                        f"Continue."
                    )

                    break

                print(
                    f"[{CLIENT_ID}] "
                    f"Waiting server... "
                    f"(server_round="
                    f"{resp.round}, "
                    f"target={target})"
                )

        # =====================================================
        # FINAL EVALUATION
        # =====================================================

        m_final = compute_metrics(
            self.model,
            self.Xte,
            self.yte,
        )

        log_metrics(
            "final",
            self.current_round,
            m_final,
        )

        print_client5_style(
            "FINAL TEST EVALUATION",
            m_final,
            self.yte,
        )

        # =====================================================
        # SAVE ONE FINAL ROW FOR CURRENT SEED
        # =====================================================

        save_final_seed_result(
            FINAL_30SEEDS_CSV,
            m_final,
            self.current_round,
        )

        # =====================================================
        # FILES
        # =====================================================

        print(
            "\n===== SAVED "
            "(CSV ONLY) ====="
        )

        print(
            "Metrics CSV      :",
            METRICS_CSV,
        )

        print(
            "Comm CSV         :",
            COMM_CSV,
        )

        print(
            "Summary CSV      :",
            SUMMARY_CSV,
        )

        print(
            "30-seed Final CSV:",
            FINAL_30SEEDS_CSV,
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print(
        "PHASE ONE - FEDCLASSAVG - CLIENT 5"
    )
    print("=" * 70)

    print(
        f"Client  : {CLIENT_ID}"
    )

    print(
        f"Dataset : {DATASET_NAME}"
    )

    print(
        f"Method  : {METHOD}"
    )

    print(
        f"Seed    : {SEED}"
    )

    print(
        "Sharing : classifier (clf) ONLY"
    )

    print("=" * 70)

    FedClassAvgClient5().run()