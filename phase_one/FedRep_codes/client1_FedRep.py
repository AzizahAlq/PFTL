#!/usr/bin/env python3.10
# ============================================================
# client1_FEDREP_share_representation_clf_private_TWO_STAGE.py
#
# FedRep (Representation shared, Head personalized):
# - Shared/Representation layers (send + receive):
#     input_adapter, feat1, shared_dense
# - Private/Personal head (never shared):
#     clf
#
# Each round uses TWO-STAGE training:
#   Stage A: train representation (freeze clf)
#   Stage B: train clf (freeze representation)
#
# 30-seed batch version:
# - SEED comes automatically from run_30_seeds.sh
# - Final result CSV preserves previous seeds
# - Re-running the same seed replaces only that seed
# ============================================================

import os
import random

# ============================================================
# SEED
# ============================================================

# run_30_seeds.sh exports SEED before launching this client.
# Default to 32 only when running the client manually.
SEED = int(os.environ.get("SEED", "32"))

# Final 30 seeds:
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
# CONFIG
# ============================================================

SERVER_ADDRESS = "localhost:50051"

METHOD = "fedrep_repr_shared_head_private"
CLIENT_ID = "client1"
DATASET_NAME = "CIC-IoT-2022"

NUM_ROUNDS = 8
BATCH_SIZE = 256

# FedRep two-stage epochs
REP_EPOCHS = 1
HEAD_EPOCHS = 1

BARRIER_POLL_SEC = 1.0

# FedRep: share representation only.
# Classifier head remains private.
REP_LAYER_NAMES = [
    "input_adapter",
    "feat1",
    "shared_dense",
]

HEAD_LAYER_NAMES = [
    "clf",
]

CONV_FILTERS = 4
PRIVATE_DIM = 4
SHARED_DIM = 4

LR_REP = 1e-3
LR_HEAD = 1e-3


# ============================================================
# DATASET
# ============================================================

DATA_PATH = (
    "/Users/azizahalq/Desktop/PFTL_Binary/"
    "Datasets_processed/D1_CIC_IOT_2022/"
    "CIC-IoT-V2_Balanced_16k+16k.csv"
)

LABEL_COL = "binary_label"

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

METRICS_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_metrics.csv",
)

COMM_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_comm.csv",
)

LOCAL_GLOBAL_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_local_global_macro_f1_by_round.csv",
)

FINAL_30SEEDS_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_FedRep_30seeds_final.csv",
)

LOCAL_GLOBAL_HEADER = [
    "round",
    "local_macro_f1",
    "global_macro_f1",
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
    "prec_bin",
    "rec_bin",
    "f1_bin",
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


# ============================================================
# CSV HELPERS
# ============================================================

def ensure_csv(path, header):

    if not os.path.exists(path):

        with open(
            path,
            "w",
            newline="",
        ) as f:

            csv.writer(f).writerow(header)


def append_csv(path, row, header):

    ensure_csv(
        path,
        header,
    )

    with open(
        path,
        "a",
        newline="",
    ) as f:

        csv.writer(f).writerow(row)


def save_local_global_csv(rows, path):

    with open(
        path,
        "w",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            LOCAL_GLOBAL_HEADER
        )

        writer.writerows(
            rows
        )


def now_ts():

    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


# ============================================================
# FINAL 30-SEED RESULT SAVER
# ============================================================

def save_final_seed_result(
    path,
    macro_precision,
    macro_recall,
    macro_f1,
    weighted_f1,
    accuracy,
    final_round,
):
    """
    Save one final result per seed.

    Important:
    - Previous seeds are preserved.
    - If the current seed already exists, only that row is replaced.
    - Saves all metrics required for Phase One statistical analysis.
    """

    row = {
        "seed": int(SEED),
        "client": CLIENT_ID,
        "dataset": DATASET_NAME,
        "method": METHOD,
        "final_round": int(final_round),
        "macro_precision": round(float(macro_precision), 6),
        "macro_recall": round(float(macro_recall), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "accuracy": round(float(accuracy), 6),
    }

    columns = [
        "seed",
        "client",
        "dataset",
        "method",
        "final_round",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "accuracy",
    ]

    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            old_df = pd.read_csv(path)

            # Upgrade an older Macro-F1-only file safely.
            for column in columns:
                if column not in old_df.columns:
                    old_df[column] = np.nan

            old_df = old_df[columns]
            old_df["seed"] = pd.to_numeric(old_df["seed"], errors="coerce")
            old_df = old_df[old_df["seed"].notna()].copy()
            old_df["seed"] = old_df["seed"].astype(int)

            # Replace only the current seed.
            old_df = old_df[old_df["seed"] != int(SEED)]

            final_df = pd.concat(
                [old_df, pd.DataFrame([row])],
                ignore_index=True,
            )

        except Exception as e:
            print(
                f"[{CLIENT_ID}] WARNING: "
                f"could not read existing 30-seed CSV: {e}"
            )
            final_df = pd.DataFrame([row], columns=columns)
    else:
        final_df = pd.DataFrame([row], columns=columns)

    seed_order = [
        32, 123, 12, 999, 308, 5, 77, 45, 101, 190,
        17, 42, 88, 202, 314, 512, 777, 888, 2026, 4096,
        7, 21, 55, 66, 111, 256, 333, 444, 1024, 2048,
    ]

    order_map = {seed: index for index, seed in enumerate(seed_order)}

    final_df["_seed_order"] = (
        final_df["seed"].astype(int).map(order_map).fillna(9999)
    )

    final_df = (
        final_df
        .sort_values("_seed_order")
        .drop(columns=["_seed_order"])
        .reset_index(drop=True)
    )

    temp_path = path + ".tmp"
    final_df.to_csv(temp_path, index=False)
    os.replace(temp_path, path)

    print("\n" + "=" * 70)
    print(f"[{CLIENT_ID}] FINAL 30-SEED RESULT SAVED")
    print("=" * 70)
    print(f"Seed            : {SEED}")
    print(f"Macro-Precision : {macro_precision:.6f}")
    print(f"Macro-Recall    : {macro_recall:.6f}")
    print(f"Macro-F1        : {macro_f1:.6f}")
    print(f"Weighted-F1     : {weighted_f1:.6f}")
    print(f"Accuracy        : {accuracy:.6f}")
    print(f"CSV             : {path}")
    print(f"Rows saved      : {len(final_df)}/30")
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
        .str
        .strip()
    )

    if LABEL_COL not in df.columns:

        raise ValueError(
            f"[{CLIENT_ID}] "
            f"'{LABEL_COL}' not found. "
            f"Example cols: "
            f"{df.columns.tolist()[:25]}"
        )

    y = (
        df[LABEL_COL]
        .astype(int)
    )

    X = df.drop(
        columns=[LABEL_COL],
        errors="ignore",
    )

    X = X.apply(
        pd.to_numeric,
        errors="coerce",
    )

    X = (
        X
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .fillna(0.0)
    )

    # Test = 20%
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

    # Validation = 10% of total
    # 10 / 80 = 0.125 of trainval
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

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train
    )

    X_val = scaler.transform(
        X_val
    )

    X_test = scaler.transform(
        X_test
    )

    nf = X_train.shape[1]

    X_train = (
        X_train
        .astype("float32")
        .reshape((-1, nf, 1))
    )

    X_val = (
        X_val
        .astype("float32")
        .reshape((-1, nf, 1))
    )

    X_test = (
        X_test
        .astype("float32")
        .reshape((-1, nf, 1))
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

def build_model(input_steps):

    ki = initializers.GlorotUniform(
        seed=SEED
    )

    bi = initializers.Zeros()

    return models.Sequential(
        [
            layers.Input(
                shape=(input_steps, 1)
            ),

            # -----------------------------------------------
            # Shared representation
            # -----------------------------------------------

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
                name="gap",
            ),

            layers.Dense(
                PRIVATE_DIM,
                activation="relu",
                name="feat1",
                kernel_initializer=ki,
                bias_initializer=bi,
            ),

            layers.Dense(
                SHARED_DIM,
                activation="relu",
                name="shared_dense",
                kernel_initializer=ki,
                bias_initializer=bi,
            ),

            # -----------------------------------------------
            # Private classifier
            # -----------------------------------------------

            layers.Dense(
                1,
                activation="sigmoid",
                name="clf",
                kernel_initializer=ki,
                bias_initializer=bi,
            ),
        ]
    )


# ============================================================
# PAYLOAD HELPERS
# ============================================================

def model_layer_names(model):

    return [
        layer.name
        for layer in model.layers
    ]


def get_layers_payload(
    model,
    layer_names,
):

    names = set(
        model_layer_names(model)
    )

    payload = {}

    for layer_name in layer_names:

        if layer_name not in names:

            raise ValueError(
                f"[{CLIENT_ID}] "
                f"layer '{layer_name}' not found. "
                f"Available: "
                f"{sorted(list(names))}"
            )

        weights = (
            model
            .get_layer(layer_name)
            .get_weights()
        )

        if (
            not isinstance(
                weights,
                (list, tuple),
            )
            or len(weights) < 1
        ):

            raise ValueError(
                f"[{CLIENT_ID}] "
                f"layer '{layer_name}' "
                f"weights invalid."
            )

        if any(
            np.isnan(
                np.asarray(weight)
            ).any()
            for weight in weights
        ):

            raise ValueError(
                f"[{CLIENT_ID}] "
                f"NaN detected in "
                f"layer '{layer_name}'."
            )

        payload[layer_name] = weights

    return payload


def set_layers_payload(
    model,
    payload,
):

    if (
        not isinstance(payload, dict)
        or not payload
    ):

        print(
            f"[{CLIENT_ID}] WARNING: "
            f"global payload empty/invalid; "
            f"skipping set."
        )

        return

    names = set(
        model_layer_names(model)
    )

    for layer_name, weights in payload.items():

        if layer_name not in names:
            continue

        if (
            not isinstance(
                weights,
                (list, tuple),
            )
            or len(weights) < 1
        ):
            continue

        if any(
            np.isnan(
                np.asarray(weight)
            ).any()
            for weight in weights
        ):
            continue

        try:

            model.get_layer(
                layer_name
            ).set_weights(
                weights
            )

        except Exception as e:

            print(
                f"[{CLIENT_ID}] WARNING: "
                f"could not set layer "
                f"'{layer_name}': {e}"
            )


# ============================================================
# FREEZE / UNFREEZE HELPERS
# ============================================================

def set_trainable_representation(
    model: tf.keras.Model,
    train_rep: bool,
):
    """
    train_rep=True:
        representation trainable
        clf frozen

    train_rep=False:
        representation frozen
        clf trainable
    """

    rep_set = set(
        REP_LAYER_NAMES
    )

    for layer in model.layers:

        if layer.name in rep_set:

            layer.trainable = bool(
                train_rep
            )

        if layer.name == "clf":

            layer.trainable = not bool(
                train_rep
            )


def compile_for_rep(model):

    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=LR_REP,
            clipnorm=1.0,
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            )
        ],
    )


def compile_for_head(model):

    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=LR_HEAD,
            clipnorm=1.0,
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            )
        ],
    )


# ============================================================
# METRICS
# ============================================================

def eval_and_log(
    model,
    X,
    y,
    phase,
    rnd,
    print_report=False,
):

    probs = (
        model
        .predict(
            X,
            verbose=0,
        )
        .reshape(-1)
    )

    probs = np.nan_to_num(
        probs,
        nan=0.5,
    )

    y_pred = (
        probs >= 0.5
    ).astype(int)

    acc = float(
        accuracy_score(
            y,
            y_pred,
        )
    )

    mp, mr, mf1, _ = (
        precision_recall_fscore_support(
            y,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    wp, wr, wf1, _ = (
        precision_recall_fscore_support(
            y,
            y_pred,
            average="weighted",
            zero_division=0,
        )
    )

    bp, br, bf1, _ = (
        precision_recall_fscore_support(
            y,
            y_pred,
            average="binary",
            zero_division=0,
        )
    )

    (
        p_cls,
        r_cls,
        f_cls,
        _,
    ) = precision_recall_fscore_support(
        y,
        y_pred,
        labels=[0, 1],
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
        y,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = [
        int(x)
        for x in cm.ravel()
    ]

    print(
        f"\n[{CLIENT_ID}] ===== "
        f"{phase.upper()} | "
        f"round={rnd} ====="
    )

    print(
        f"Accuracy        : "
        f"{acc:.6f}"
    )

    print(
        f"Macro-Precision : "
        f"{mp:.6f} | "
        f"Macro-Recall : "
        f"{mr:.6f} | "
        f"Macro-F1 : "
        f"{mf1:.6f}"
    )

    print(
        f"Weighted-Prec   : "
        f"{wp:.6f} | "
        f"Weighted-Rec : "
        f"{wr:.6f} | "
        f"Weighted-F1 : "
        f"{wf1:.6f}"
    )

    print(
        f"Binary(POS=1)   : "
        f"P={bp:.6f} | "
        f"R={br:.6f} | "
        f"F1={bf1:.6f}"
    )

    print(
        "Confusion Matrix:\n",
        cm,
    )

    if print_report:

        print(
            "\n==== Classification Report ===="
        )

        print(
            classification_report(
                y,
                y_pred,
                zero_division=0,
            )
        )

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
                acc,
                6,
            ),

            round(
                float(bp),
                6,
            ),

            round(
                float(br),
                6,
            ),

            round(
                float(bf1),
                6,
            ),

            round(
                float(mp),
                6,
            ),

            round(
                float(mr),
                6,
            ),

            round(
                float(mf1),
                6,
            ),

            round(
                float(wp),
                6,
            ),

            round(
                float(wr),
                6,
            ),

            round(
                float(wf1),
                6,
            ),

            round(
                prec0,
                6,
            ),

            round(
                rec0,
                6,
            ),

            round(
                f10,
                6,
            ),

            round(
                prec1,
                6,
            ),

            round(
                rec1,
                6,
            ),

            round(
                f11,
                6,
            ),

            tn,
            fp,
            fn,
            tp,
        ],
        METRICS_HEADER,
    )

    return {
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "weighted_f1": float(wf1),
        "accuracy": float(acc),
    }


# ============================================================
# FEDREP CLIENT
# ============================================================

class FedRepClient:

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

        classes = np.unique(
            self.ytr
        )

        cw = (
            class_weight
            .compute_class_weight(
                class_weight="balanced",
                classes=classes,
                y=self.ytr,
            )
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
            f"SEED = {SEED}"
        )

        print(
            f"[{CLIENT_ID}] "
            f"class_weight = "
            f"{self.class_weights}"
        )

        self.model = build_model(
            self.nf
        )

        compile_for_rep(
            self.model
        )

        self.channel = grpc.insecure_channel(
            SERVER_ADDRESS
        )

        self.stub = (
            myproto_pb2_grpc
            .AggregatorStub(
                self.channel
            )
        )

        self.current_round = 0

        ensure_csv(
            METRICS_CSV,
            METRICS_HEADER,
        )

        ensure_csv(
            COMM_CSV,
            COMM_HEADER,
        )

        # ----------------------------------------------------
        # Bootstrap
        # ----------------------------------------------------

        try:

            resp = (
                self.stub
                .GetSharedWeights(
                    myproto_pb2.EmptyRequest(),
                    metadata=[
                        (
                            "client_id",
                            CLIENT_ID,
                        )
                    ],
                )
            )

            if resp.weights:

                global_payload = pickle.loads(
                    resp.weights
                )

                if isinstance(
                    global_payload,
                    dict,
                ):

                    set_layers_payload(
                        self.model,
                        global_payload,
                    )

            self.current_round = int(
                resp.round
            )

            print(
                f"[{CLIENT_ID}] "
                f"Bootstrapped representation "
                f"from server "
                f"round={resp.round} "
                f"(clf private)."
            )

        except Exception as e:

            print(
                f"[{CLIENT_ID}] "
                f"Bootstrap failed: {e}"
            )


    def _pull_global(self):

        resp = (
            self.stub
            .GetSharedWeights(
                myproto_pb2.EmptyRequest(),
                metadata=[
                    (
                        "client_id",
                        CLIENT_ID,
                    )
                ],
            )
        )

        weights = (
            pickle.loads(
                resp.weights
            )
            if resp.weights
            else None
        )

        bytes_recv = (
            len(resp.weights)
            if resp.weights
            else 0
        )

        return (
            weights,
            int(resp.round),
            int(bytes_recv),
        )


    def _personalize_head(self):
        """
        Head-only fitting after receiving
        global representation.
        """

        set_trainable_representation(
            self.model,
            train_rep=False,
        )

        compile_for_head(
            self.model
        )

        self.model.fit(
            self.Xtr,
            self.ytr,
            epochs=max(
                1,
                HEAD_EPOCHS,
            ),
            batch_size=BATCH_SIZE,
            verbose=0,
            shuffle=True,
            class_weight=self.class_weights,
            validation_data=(
                self.Xva,
                self.yva,
            ),
        )


    def run(self):

        local_global_rows = []

        for i in range(NUM_ROUNDS):

            print(
                f"\n[{CLIENT_ID}] "
                f"==== Round "
                f"{i + 1}/{NUM_ROUNDS} | "
                f"current_round="
                f"{self.current_round} ===="
            )


            # =================================================
            # STAGE A:
            # Train representation, freeze head
            # =================================================

            set_trainable_representation(
                self.model,
                train_rep=True,
            )

            compile_for_rep(
                self.model
            )

            t_train0 = (
                time.perf_counter()
            )

            self.model.fit(
                self.Xtr,
                self.ytr,
                epochs=REP_EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=0,
                shuffle=True,
                class_weight=self.class_weights,
                validation_data=(
                    self.Xva,
                    self.yva,
                ),
            )


            # =================================================
            # STAGE B:
            # Train private head, freeze representation
            # =================================================

            set_trainable_representation(
                self.model,
                train_rep=False,
            )

            compile_for_head(
                self.model
            )

            self.model.fit(
                self.Xtr,
                self.ytr,
                epochs=HEAD_EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=0,
                shuffle=True,
                class_weight=self.class_weights,
                validation_data=(
                    self.Xva,
                    self.yva,
                ),
            )

            train_time = (
                time.perf_counter()
                - t_train0
            )


            # =================================================
            # LOCAL RESULT BEFORE SYNC
            # =================================================

            local_metrics = eval_and_log(
                self.model,
                self.Xte,
                self.yte,
                "local_before_sync",
                self.current_round,
            )
            local_mf1 = local_metrics["macro_f1"]


            # =================================================
            # SEND REPRESENTATION ONLY
            # =================================================

            payload_dict = (
                get_layers_payload(
                    self.model,
                    REP_LAYER_NAMES,
                )
            )

            payload = pickle.dumps(
                payload_dict,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

            bytes_sent = len(
                payload
            )

            t0 = (
                time.perf_counter()
            )

            ack = (
                self.stub
                .SendSharedUpdate(
                    myproto_pb2.SharedUpdate(
                        weights=payload,
                        round=int(
                            self.current_round
                        ),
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
            )


            # =================================================
            # SERVER REJECTION / RESYNC
            # =================================================

            if (
                hasattr(
                    ack,
                    "status",
                )
                and str(
                    ack.status
                ).startswith("ERROR")
            ):

                print(
                    f"[{CLIENT_ID}] "
                    f"Server rejected update: "
                    f"{ack.status} "
                    f"(server_round="
                    f"{ack.current_round})"
                )

                try:

                    (
                        global_weights,
                        server_round,
                        _,
                    ) = self._pull_global()

                    if isinstance(
                        global_weights,
                        dict,
                    ):

                        set_layers_payload(
                            self.model,
                            global_weights,
                        )

                    self.current_round = int(
                        server_round
                    )

                except Exception as e:

                    print(
                        f"[{CLIENT_ID}] "
                        f"Resync failed: {e}"
                    )

                continue


            # =================================================
            # BARRIER
            # =================================================

            server_round_before = int(
                self.current_round
            )

            target = (
                server_round_before + 1
            )

            while True:

                time.sleep(
                    BARRIER_POLL_SEC
                )

                (
                    global_weights,
                    r_check,
                    bytes_recv,
                ) = self._pull_global()

                if int(r_check) >= target:

                    rtt = (
                        time.perf_counter()
                        - t0
                    )

                    # Apply global representation only
                    if isinstance(
                        global_weights,
                        dict,
                    ):

                        set_layers_payload(
                            self.model,
                            global_weights,
                        )

                    else:

                        print(
                            f"[{CLIENT_ID}] "
                            f"WARNING: "
                            f"global payload invalid; "
                            f"keep local."
                        )

                    self.current_round = int(
                        r_check
                    )


                    # =========================================
                    # FEDREP:
                    # Re-personalize private head
                    # =========================================

                    self._personalize_head()


                    # =========================================
                    # GLOBAL RESULT AFTER SYNC
                    # =========================================

                    global_metrics = eval_and_log(
                        self.model,
                        self.Xte,
                        self.yte,
                        "global_after_sync",
                        self.current_round,
                    )
                    global_mf1 = global_metrics["macro_f1"]


                    # =========================================
                    # SAVE LOCAL VS GLOBAL
                    # =========================================

                    local_global_rows.append(
                        [
                            int(
                                self.current_round
                            ),
                            float(
                                local_mf1
                            ),
                            float(
                                global_mf1
                            ),
                        ]
                    )


                    # =========================================
                    # COMMUNICATION LOG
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
                                server_round_before
                            ),
                            int(
                                bytes_sent
                            ),
                            int(
                                bytes_recv
                            ),
                            round(
                                rtt,
                                6,
                            ),
                            round(
                                train_time,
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

                else:

                    print(
                        f"[{CLIENT_ID}] "
                        f"Waiting server... "
                        f"(server_round="
                        f"{r_check}, "
                        f"my_round="
                        f"{self.current_round})"
                    )


        # =====================================================
        # SAVE ROUND SUMMARY
        # =====================================================

        save_local_global_csv(
            local_global_rows,
            LOCAL_GLOBAL_CSV,
        )

        print(
            f"[{CLIENT_ID}] "
            f"Saved local/global summary: "
            f"{LOCAL_GLOBAL_CSV}"
        )


        # =====================================================
        # FINAL EVALUATION
        # =====================================================

        final_metrics = eval_and_log(
            self.model,
            self.Xte,
            self.yte,
            "final",
            self.current_round,
            print_report=True,
        )


        # =====================================================
        # SAVE CURRENT SEED INTO 30-SEED CSV
        # =====================================================

        save_final_seed_result(
            FINAL_30SEEDS_CSV,
            final_metrics["macro_precision"],
            final_metrics["macro_recall"],
            final_metrics["macro_f1"],
            final_metrics["weighted_f1"],
            final_metrics["accuracy"],
            self.current_round,
        )


        # =====================================================
        # FINAL PATHS
        # =====================================================

        print(
            f"\n[{CLIENT_ID}] "
            f"Saved metrics : "
            f"{METRICS_CSV}"
        )

        print(
            f"[{CLIENT_ID}] "
            f"Saved comm    : "
            f"{COMM_CSV}"
        )

        print(
            f"[{CLIENT_ID}] "
            f"30-seed final: "
            f"{FINAL_30SEEDS_CSV}"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    FedRepClient().run()