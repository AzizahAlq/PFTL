#!/usr/bin/env python3.10

# ============================================================
# PFTL - Client 4 (Transformer)
# Shared-BENIGN / Disjoint Attack-Label Experiment
#
# Client 4:
#   BENIGN
#   DoS GoldenEye
#   DoS slowloris
#
# Architecture EXACTLY matched to Standalone Client 4:
#
# Feature projection Dense(32)
# + Feature-ID embedding
# -> Transformer block:
#      MultiHeadAttention(num_heads=4, key_dim=8)
#      Residual + LayerNorm
#      FFN Dense(64) -> Dense(32)
#      Residual + LayerNorm
# -> GlobalAveragePooling1D
# -> Dense(32, ReLU)
# -> Dropout(0.25)
# -> private_adapter Dense(8, ReLU)
# -> shared_dense Dense(8, ReLU)
# -> Dense(3), logits
#
# PFTL fixed budget:
#   30 rounds x 1 local epoch
#   Batch = 128
#   LR = 1e-3
#
# PFTL gate:
#   EPS = 0.001
#   gamma_global init = 0.50
#   ETA = 0.05
#   TAU = 0.05
#   gamma bounds = [0.10, 0.90]
#
# Only shared_dense parameters are exchanged.
# ============================================================


import os
import time
import csv
import json
import pickle
import random
from datetime import datetime

import numpy as np
import pandas as pd


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 190

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf

tf.random.set_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# ============================================================
# 2. OTHER IMPORTS
# ============================================================

import grpc

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

import myproto_pb2
import myproto_pb2_grpc


# ============================================================
# 3. CONFIGURATION
# ============================================================

CLIENT_ID = os.environ.get(
    "CLIENT_ID",
    "client4",
)

METHOD = "PFTL"
ARCHITECTURE = "Transformer"

SERVER_ADDRESS = os.environ.get(
    "SERVER_ADDRESS",
    "localhost:50051",
)

NUM_ROUNDS = int(
    os.environ.get(
        "NUM_ROUNDS",
        "50",
    )
)

EPOCHS_PER_ROUND = 1

BATCH_SIZE = 128
LEARNING_RATE = 1e-3

PRIVATE_ADAPTER_DIM = 8
INTERFACE_DIM = 8


# ============================================================
# 4. TRANSFORMER CONFIGURATION
# ============================================================

D_MODEL = 32
NUM_HEADS = 4
KEY_DIM = 8
FF_DIM = 64
TRANSFORMER_DROPOUT = 0.10


# ============================================================
# 5. PFTL GATE / GAMMA
# ============================================================

ADAPT_GAMMA = True

EPS = 0.001

GAMMA_GLOBAL_INIT = 0.50

ETA = 0.05
TAU = 0.05

GAMMA_MIN = 0.10
GAMMA_MAX = 0.90


# ============================================================
# 6. NETWORKING
# ============================================================

MAX_GRPC_MSG = 50 * 1024 * 1024

WAIT_FOR_SERVER_MAX_SEC = 600
WAIT_FOR_SERVER_SLEEP_SEC = 2.0

BARRIER_TIMEOUT_SEC = 900
BARRIER_POLL_SEC = 1.0


# ============================================================
# 7. DATA
# ============================================================

DATA_PATH = (
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT/"
    "datasets/client04.csv"
)

CLASS_NAMES = [
    "BENIGN",
    "DoS GoldenEye",
    "DoS slowloris",
]

NUM_CLASSES = 3

LABEL_TO_LOCAL = {
    "BENIGN": 0,
    "DoS GoldenEye": 1,
    "DoS slowloris": 2,
}

LOCAL_TO_LABEL = {
    value: key
    for key, value in LABEL_TO_LOCAL.items()
}


# ============================================================
# 8. OUTPUT
# ============================================================

OUT_DIR = (
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT/"
    "pftl_logs/client4_transformer"
)

SEED_DIR = os.path.join(
    OUT_DIR,
    f"seed_{SEED}",
)

os.makedirs(
    SEED_DIR,
    exist_ok=True,
)


COMM_LOG = os.path.join(
    SEED_DIR,
    "communication_log.csv",
)

ROUND_LOG = os.path.join(
    SEED_DIR,
    "round_metrics.csv",
)

CURVE_CSV = os.path.join(
    SEED_DIR,
    "local_vs_mixed_curve.csv",
)

FINAL_METRICS_CSV = os.path.join(
    SEED_DIR,
    "final_metrics.csv",
)

PER_CLASS_CSV = os.path.join(
    SEED_DIR,
    "per_class_test_metrics.csv",
)

CONFUSION_CSV = os.path.join(
    SEED_DIR,
    "confusion_matrix.csv",
)

PREDICTIONS_CSV = os.path.join(
    SEED_DIR,
    "predictions.csv",
)

CONFIG_JSON = os.path.join(
    SEED_DIR,
    "run_config.json",
)

MODEL_PATH = os.path.join(
    SEED_DIR,
    "final_model.keras",
)


# ============================================================
# 9. HELPERS
# ============================================================

def now_str():
    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def clip(x, lo, hi):
    return float(
        max(
            lo,
            min(hi, x)
        )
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


def calculate_metrics(
    y_true,
    logits,
):

    y_pred = np.argmax(
        logits,
        axis=1,
    )

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy":
            float(accuracy),

        "macro_precision":
            float(macro_precision),

        "macro_recall":
            float(macro_recall),

        "macro_f1":
            float(macro_f1),

        "weighted_precision":
            float(weighted_precision),

        "weighted_recall":
            float(weighted_recall),

        "weighted_f1":
            float(weighted_f1),

        "predictions":
            y_pred,
    }


# ============================================================
# 10. CSV HEADERS
# ============================================================

def ensure_csv_headers():

    if not os.path.exists(COMM_LOG):

        with open(
            COMM_LOG,
            "w",
            newline="",
        ) as f:

            csv.writer(f).writerow([
                "seed",
                "round",
                "bytes_sent",
                "rtt_sec",
                "barrier_wait_sec",
                "timestamp",
            ])

    if not os.path.exists(ROUND_LOG):

        with open(
            ROUND_LOG,
            "w",
            newline="",
        ) as f:

            csv.writer(f).writerow([
                "client_id",
                "method",
                "architecture",
                "seed",
                "round",

                "train_loss",
                "train_accuracy",

                "local_val_accuracy",
                "local_val_macro_precision",
                "local_val_macro_recall",
                "local_val_macro_f1",

                "mixed_val_accuracy",
                "mixed_val_macro_precision",
                "mixed_val_macro_recall",
                "mixed_val_macro_f1",

                "delta_macro_f1_mixed_minus_local",
                "gate_margin",
                "switch_on",

                "gamma_local",
                "gamma_global",

                "sent_weights_type",

                "local_train_time_sec",
                "mix_eval_time_sec",
                "rtt_sec",
                "barrier_wait_sec",
                "round_total_time_sec",

                "bytes_sent",
                "timestamp",
            ])

    if not os.path.exists(CURVE_CSV):

        with open(
            CURVE_CSV,
            "w",
            newline="",
        ) as f:

            csv.writer(f).writerow([
                "seed",
                "round",
                "local_macro_f1",
                "mixed_macro_f1",
                "delta_macro_f1",
                "gate_margin",
                "switch_on",
                "gamma_global",
            ])


# ============================================================
# 11. FEATURE-ID EMBEDDING
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="PFTL"
)
class FeatureIdentityEmbedding(
    tf.keras.layers.Layer
):

    def __init__(
        self,
        num_features,
        embedding_dim,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.num_features = int(
            num_features
        )

        self.embedding_dim = int(
            embedding_dim
        )

        self.embedding = (
            tf.keras.layers.Embedding(
                input_dim=self.num_features,
                output_dim=self.embedding_dim,
                name="feature_id_embedding_table",
            )
        )

    def call(
        self,
        inputs,
    ):

        feature_ids = tf.range(
            start=0,
            limit=self.num_features,
            delta=1,
        )

        feature_embeddings = (
            self.embedding(
                feature_ids
            )
        )

        feature_embeddings = (
            tf.expand_dims(
                feature_embeddings,
                axis=0,
            )
        )

        return (
            inputs
            + feature_embeddings
        )

    def get_config(
        self,
    ):

        config = (
            super()
            .get_config()
        )

        config.update(
            {
                "num_features":
                    self.num_features,

                "embedding_dim":
                    self.embedding_dim,
            }
        )

        return config


# ============================================================
# 12. BUILD CLIENT 4 TRANSFORMER
# ============================================================

def build_model(
    input_features,
):

    tf.keras.backend.clear_session()

    inputs = tf.keras.Input(
        shape=(
            input_features,
            1,
        ),
        name="input",
    )

    # --------------------------------------------------------
    # Scalar feature -> D_MODEL token representation
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        D_MODEL,
        activation=None,
        name="feature_projection",
    )(inputs)

    # --------------------------------------------------------
    # Feature identity embedding
    # --------------------------------------------------------

    x = FeatureIdentityEmbedding(
        num_features=input_features,
        embedding_dim=D_MODEL,
        name="feature_identity_embedding",
    )(x)

    # ========================================================
    # Transformer block
    # ========================================================

    # --------------------------------------------------------
    # Multi-head self-attention
    # --------------------------------------------------------

    attention_output = (
        tf.keras.layers.MultiHeadAttention(
            num_heads=NUM_HEADS,
            key_dim=KEY_DIM,
            dropout=TRANSFORMER_DROPOUT,
            name="private_mha",
        )(
            query=x,
            value=x,
            key=x,
        )
    )

    attention_output = (
        tf.keras.layers.Dropout(
            TRANSFORMER_DROPOUT,
            name="private_attention_dropout",
        )(attention_output)
    )

    # --------------------------------------------------------
    # Residual + normalization
    # --------------------------------------------------------

    x = tf.keras.layers.Add(
        name="private_attention_residual",
    )([
        x,
        attention_output,
    ])

    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6,
        name="private_attention_norm",
    )(x)

    # --------------------------------------------------------
    # Feed-forward network
    # --------------------------------------------------------

    ffn = tf.keras.layers.Dense(
        FF_DIM,
        activation="relu",
        name="private_ffn_1",
    )(x)

    ffn = tf.keras.layers.Dense(
        D_MODEL,
        activation=None,
        name="private_ffn_2",
    )(ffn)

    ffn = tf.keras.layers.Dropout(
        TRANSFORMER_DROPOUT,
        name="private_ffn_dropout",
    )(ffn)

    # --------------------------------------------------------
    # Residual + normalization
    # --------------------------------------------------------

    x = tf.keras.layers.Add(
        name="private_ffn_residual",
    )([
        x,
        ffn,
    ])

    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6,
        name="private_ffn_norm",
    )(x)

    # ========================================================
    # Pool feature tokens
    # ========================================================

    x = (
        tf.keras.layers
        .GlobalAveragePooling1D(
            name="private_gap",
        )(x)
    )

    # ========================================================
    # Private dense representation
    # ========================================================

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        name="private_dense_32",
    )(x)

    x = tf.keras.layers.Dropout(
        0.25,
        name="private_dropout",
    )(x)

    # ========================================================
    # Private adapter
    # ========================================================

    x = tf.keras.layers.Dense(
        PRIVATE_ADAPTER_DIM,
        activation="relu",
        name="private_adapter",
    )(x)

    # ========================================================
    # PFTL shared interface
    #
    # Standalone:
    #     local_interface Dense(8)
    #
    # PFTL:
    #     shared_dense Dense(8)
    #
    # ONLY THIS LAYER IS EXCHANGED.
    # ========================================================

    x = tf.keras.layers.Dense(
        INTERFACE_DIM,
        activation="relu",
        name="shared_dense",
    )(x)

    # ========================================================
    # Private classifier - LOGITS
    # ========================================================

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation=None,
        name="clf",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="pftl_client4_transformer",
    )

    optimizer = (
        tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE,
            clipnorm=1.0,
        )
    )

    loss_fn = (
        tf.keras.losses
        .SparseCategoricalCrossentropy(
            from_logits=True
        )
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


# ============================================================
# 13. PFTL CLIENT
# ============================================================

class PFTLClient:

    def __init__(
        self,
    ):

        ensure_csv_headers()

        self.current_round = 0

        self.gamma_global = float(
            GAMMA_GLOBAL_INIT
        )

        self.gamma_local = (
            1.0
            - self.gamma_global
        )

        # ----------------------------------------------------
        # gRPC
        # ----------------------------------------------------

        self.channel = (
            grpc.insecure_channel(
                SERVER_ADDRESS,
                options=[
                    (
                        "grpc.max_send_message_length",
                        MAX_GRPC_MSG,
                    ),
                    (
                        "grpc.max_receive_message_length",
                        MAX_GRPC_MSG,
                    ),
                ],
            )
        )

        self.stub = (
            myproto_pb2_grpc
            .AggregatorStub(
                self.channel
            )
        )

        # ----------------------------------------------------
        # Data
        # ----------------------------------------------------

        self.load_data()

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        self.model = build_model(
            self.input_features
        )

        print(
            "\n"
            + "=" * 80
        )

        print(
            "PFTL Client 4 - Transformer"
        )

        print(
            "=" * 80
        )

        self.model.summary()

        self.total_parameters = (
            self.model.count_params()
        )

        print(
            f"\nTotal parameters: "
            f"{self.total_parameters:,}"
        )

        # ----------------------------------------------------
        # Connect to aggregator
        # ----------------------------------------------------

        self.wait_for_aggregator_reachable()

        # Synchronize server round only.
        # Do NOT overwrite the client's private/random
        # initialization with the server layer here.

        _w, r = (
            self.pull_global_shared()
        )

        self.current_round = int(
            r
        )

        print(
            f"[{CLIENT_ID}] "
            f"Initial sync: "
            f"server_round={r}; "
            "local initialization retained."
        )

    # ========================================================
    # DATA
    # ========================================================

    def load_data(
        self,
    ):

        df = pd.read_csv(
            DATA_PATH
        )

        print(
            "\nDataset shape:",
            df.shape,
        )

        possible_label_columns = [
            "Label",
            "label",
            "LABEL",
            "Class",
            "class",
            "target",
            "Target",
        ]

        label_col = None

        for col in (
            possible_label_columns
        ):

            if col in df.columns:

                label_col = col
                break

        if label_col is None:

            raise ValueError(
                "Could not identify "
                "label column. "
                f"Available columns: "
                f"{df.columns.tolist()}"
            )

        print(
            f"\nDetected label column: "
            f"{label_col}"
        )

        df[label_col] = (
            df[label_col]
            .astype(str)
            .str.strip()
        )

        print(
            "\nRaw label distribution:"
        )

        print(
            df[label_col]
            .value_counts()
        )

        # ----------------------------------------------------
        # Verify exact Client 4 labels
        # ----------------------------------------------------

        observed_labels = set(
            df[label_col].unique()
        )

        expected_labels = set(
            CLASS_NAMES
        )

        if (
            observed_labels
            != expected_labels
        ):

            raise ValueError(
                "\nUnexpected Client 4 labels.\n"
                f"Expected: "
                f"{sorted(expected_labels)}\n"
                f"Observed: "
                f"{sorted(observed_labels)}"
            )

        # ----------------------------------------------------
        # Local classifier mapping
        # ----------------------------------------------------

        df["_local_label"] = (
            df[label_col]
            .map(
                LABEL_TO_LOCAL
            )
        )

        if (
            df["_local_label"]
            .isna()
            .any()
        ):

            raise ValueError(
                "Some labels could not "
                "be mapped to local IDs."
            )

        df["_local_label"] = (
            df["_local_label"]
            .astype(int)
        )

        print(
            "\nLocal label mapping:"
        )

        print(
            LABEL_TO_LOCAL
        )

        print(
            "\nEncoded distribution:"
        )

        print(
            df["_local_label"]
            .value_counts()
            .sort_index()
        )

        with open(
            os.path.join(
                SEED_DIR,
                "label_mapping.json",
            ),
            "w",
        ) as f:

            json.dump(
                {
                    "client_id":
                        CLIENT_ID,

                    "local_mapping":
                        LABEL_TO_LOCAL,

                    "global_semantic_mapping": {
                        "BENIGN": 0,
                        "DoS GoldenEye": 7,
                        "DoS slowloris": 8,
                    },
                },
                f,
                indent=4,
            )

        # ----------------------------------------------------
        # Numeric features
        # ----------------------------------------------------

        feature_df = df.drop(
            columns=[
                label_col,
                "_local_label",
            ],
            errors="ignore",
        ).copy()

        feature_df = (
            feature_df
            .select_dtypes(
                include=[np.number]
            )
            .copy()
        )

        if (
            feature_df.shape[1]
            == 0
        ):

            raise ValueError(
                "No numeric input "
                "features were found."
            )

        feature_df = (
            feature_df.replace(
                [np.inf, -np.inf],
                np.nan,
            )
        )

        X = feature_df.to_numpy(
            dtype=np.float32
        )

        y = (
            df["_local_label"]
            .to_numpy(
                dtype=np.int32
            )
        )

        self.input_features = (
            X.shape[1]
        )

        print(
            f"\nInput features: "
            f"{self.input_features}"
        )

        print(
            f"Total samples : "
            f"{len(y)}"
        )

        # ----------------------------------------------------
        # EXACT SAME 70/15/15 SPLIT AS STANDALONE
        # ----------------------------------------------------

        (
            X_train,
            X_temp,
            y_train,
            y_temp,
        ) = train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=SEED,
            stratify=y,
        )

        (
            X_val,
            X_test,
            y_val,
            y_test,
        ) = train_test_split(
            X_temp,
            y_temp,
            test_size=0.5,
            random_state=SEED,
            stratify=y_temp,
        )

        print(
            "\nSplit sizes:"
        )

        print(
            f"Train: "
            f"{len(y_train)}"
        )

        print(
            f"Val  : "
            f"{len(y_val)}"
        )

        print(
            f"Test : "
            f"{len(y_test)}"
        )

        # ----------------------------------------------------
        # TRAIN-ONLY median imputation
        # ----------------------------------------------------

        train_medians = (
            np.nanmedian(
                X_train,
                axis=0,
            )
        )

        train_medians = (
            np.where(
                np.isnan(
                    train_medians
                ),
                0.0,
                train_medians,
            )
        )

        def impute_with_train_medians(
            X_input,
        ):

            X_output = (
                X_input.copy()
            )

            rows, cols = np.where(
                np.isnan(
                    X_output
                )
            )

            if len(rows) > 0:

                X_output[
                    rows,
                    cols
                ] = train_medians[
                    cols
                ]

            return X_output

        X_train = (
            impute_with_train_medians(
                X_train
            )
        )

        X_val = (
            impute_with_train_medians(
                X_val
            )
        )

        X_test = (
            impute_with_train_medians(
                X_test
            )
        )

        # ----------------------------------------------------
        # TRAIN-ONLY StandardScaler
        # ----------------------------------------------------

        scaler = StandardScaler()

        X_train = (
            scaler
            .fit_transform(
                X_train
            )
            .astype(
                np.float32
            )
        )

        X_val = (
            scaler
            .transform(
                X_val
            )
            .astype(
                np.float32
            )
        )

        X_test = (
            scaler
            .transform(
                X_test
            )
            .astype(
                np.float32
            )
        )

        # ----------------------------------------------------
        # Verify distributions
        # ----------------------------------------------------

        def print_distribution(
            name,
            labels,
        ):

            counts = (
                pd.Series(
                    labels
                )
                .value_counts()
                .sort_index()
            )

            print(
                f"\n{name} distribution:"
            )

            for class_id in range(
                NUM_CLASSES
            ):

                count = int(
                    counts.get(
                        class_id,
                        0,
                    )
                )

                print(
                    f"  {class_id} "
                    f"({LOCAL_TO_LABEL[class_id]}): "
                    f"{count}"
                )

        print_distribution(
            "TRAIN",
            y_train,
        )

        print_distribution(
            "VALIDATION",
            y_val,
        )

        print_distribution(
            "TEST",
            y_test,
        )

        # ----------------------------------------------------
        # Transformer input:
        #
        # Each scalar network-flow feature is one token.
        #
        # (samples, features)
        #          ->
        # (samples, features, 1)
        #
        # EXACTLY matched to Standalone Client 4.
        # ----------------------------------------------------

        X_train = np.expand_dims(
            X_train,
            axis=-1,
        )

        X_val = np.expand_dims(
            X_val,
            axis=-1,
        )

        X_test = np.expand_dims(
            X_test,
            axis=-1,
        )

        print(
            "\nTransformer input shapes:"
        )

        print(
            "Train:",
            X_train.shape,
        )

        print(
            "Val  :",
            X_val.shape,
        )

        print(
            "Test :",
            X_test.shape,
        )

        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test

        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test

    # ========================================================
    # SHARED LAYER
    # ========================================================

    def get_shared(
        self,
    ):

        return [
            np.array(
                w,
                copy=True,
            )
            for w in (
                self.model
                .get_layer(
                    "shared_dense"
                )
                .get_weights()
            )
        ]

    def set_shared(
        self,
        weights,
    ):

        if not is_valid_shared(
            weights
        ):

            return False

        self.model.get_layer(
            "shared_dense"
        ).set_weights(
            weights
        )

        return True

    def blend(
        self,
        local_w,
        global_w,
    ):

        return [
            (
                self.gamma_local
                * np.asarray(
                    local_w[i]
                )
                +
                self.gamma_global
                * np.asarray(
                    global_w[i]
                )
            ).astype(
                np.float32
            )

            for i in range(2)
        ]

    # ========================================================
    # NETWORK
    # ========================================================

    def pull_global_shared(
        self,
    ):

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
            safe_unpickle_weights(
                resp.weights
            )
        )

        return (
            weights,
            int(
                resp.round
            ),
        )

    def send_shared_update(
        self,
        shared_weights,
    ):

        payload = pickle.dumps(
            shared_weights
        )

        req = (
            myproto_pb2
            .SharedUpdate(
                weights=payload,
                round=int(
                    self.current_round
                ),
                num_samples=int(
                    len(
                        self.y_train
                    )
                ),
            )
        )

        t0 = (
            time.perf_counter()
        )

        ack = (
            self.stub
            .SendSharedUpdate(
                req,
                metadata=[
                    (
                        "client_id",
                        CLIENT_ID,
                    )
                ],
            )
        )

        rtt = (
            time.perf_counter()
            - t0
        )

        ok = bool(
            getattr(
                ack,
                "ok",
                False,
            )
        )

        return (
            ok,
            len(payload),
            rtt,
        )

    def send_update_retry_once(
        self,
        shared_weights,
    ):

        (
            ok,
            bytes_sent,
            rtt,
        ) = (
            self.send_shared_update(
                shared_weights
            )
        )

        if ok:

            return (
                ok,
                bytes_sent,
                rtt,
            )

        _w, server_round = (
            self.pull_global_shared()
        )

        if (
            int(server_round)
            != int(
                self.current_round
            )
        ):

            print(
                f"[{CLIENT_ID}] "
                f"Resync round "
                f"{self.current_round} "
                f"-> {server_round}"
            )

            self.current_round = int(
                server_round
            )

        return (
            self.send_shared_update(
                shared_weights
            )
        )

    def wait_for_aggregator_reachable(
        self,
    ):

        start = (
            time.perf_counter()
        )

        print(
            f"[{CLIENT_ID}] "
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
                    f"(server_round={r})."
                )

                return

            except Exception as exc:

                elapsed = (
                    time.perf_counter()
                    - start
                )

                if (
                    elapsed
                    >
                    WAIT_FOR_SERVER_MAX_SEC
                ):

                    raise RuntimeError(
                        "Aggregator not "
                        "reachable after "
                        f"{WAIT_FOR_SERVER_MAX_SEC}s: "
                        f"{exc}"
                    )

                time.sleep(
                    WAIT_FOR_SERVER_SLEEP_SEC
                )

    def wait_for_server_round(
        self,
        target_round,
    ):

        start = (
            time.perf_counter()
        )

        while True:

            weights, server_round = (
                self.pull_global_shared()
            )

            elapsed = (
                time.perf_counter()
                - start
            )

            if (
                int(server_round)
                >= int(
                    target_round
                )
            ):

                return (
                    weights,
                    int(
                        server_round
                    ),
                    elapsed,
                )

            if (
                elapsed
                >
                BARRIER_TIMEOUT_SEC
            ):

                return (
                    weights,
                    int(
                        server_round
                    ),
                    elapsed,
                )

            time.sleep(
                BARRIER_POLL_SEC
            )

    # ========================================================
    # LOCAL TRAINING
    # ========================================================

    def train_one_epoch(
        self,
    ):

        history = self.model.fit(
            self.X_train,
            self.y_train,
            validation_data=(
                self.X_val,
                self.y_val,
            ),
            epochs=EPOCHS_PER_ROUND,
            batch_size=BATCH_SIZE,
            shuffle=True,
            verbose=0,
        )

        train_loss = float(
            history.history[
                "loss"
            ][-1]
        )

        train_accuracy = float(
            history.history[
                "accuracy"
            ][-1]
        )

        return (
            train_loss,
            train_accuracy,
        )

    # ========================================================
    # EVALUATION
    # ========================================================

    def evaluate(
        self,
        X,
        y,
    ):

        logits = (
            self.model.predict(
                X,
                batch_size=BATCH_SIZE,
                verbose=0,
            )
        )

        return (
            calculate_metrics(
                y,
                logits,
            )
        )

    # ========================================================
    # MAIN PFTL LOOP
    # ========================================================

    def run(
        self,
    ):

        pftl_start = (
            time.perf_counter()
        )

        total_local_training_time = 0.0
        total_bytes_sent = 0

        gate_accepts = 0
        gate_rejects = 0

        for round_id in range(
            1,
            NUM_ROUNDS + 1,
        ):

            round_start = (
                time.perf_counter()
            )

            print(
                "\n"
                + "=" * 80
            )

            print(
                f"[{CLIENT_ID}] "
                f"Round "
                f"{round_id}/"
                f"{NUM_ROUNDS} "
                f"| server_round="
                f"{self.current_round}"
            )

            print(
                "=" * 80
            )

            # =================================================
            # STEP 1: LOCAL TRAINING
            # =================================================

            t0 = (
                time.perf_counter()
            )

            (
                train_loss,
                train_accuracy,
            ) = (
                self.train_one_epoch()
            )

            local_train_time = (
                time.perf_counter()
                - t0
            )

            total_local_training_time += (
                local_train_time
            )

            # Save the locally trained shared layer.

            local_w = (
                self.get_shared()
            )

            # =================================================
            # STEP 2: LOCAL VALIDATION
            # =================================================

            local_metrics = (
                self.evaluate(
                    self.X_val,
                    self.y_val,
                )
            )

            local_mf1 = float(
                local_metrics[
                    "macro_f1"
                ]
            )

            # =================================================
            # STEP 3: PULL SERVER SHARED LAYER
            # =================================================

            t1 = (
                time.perf_counter()
            )

            (
                global_w,
                pulled_round,
            ) = (
                self.pull_global_shared()
            )

            if not is_valid_shared(
                global_w
            ):

                global_w = local_w

            # =================================================
            # STEP 4: BUILD PERSONALIZED MIXED CANDIDATE
            #
            # mixed =
            #   gamma_local * local
            # + gamma_global * global
            # =================================================

            mixed_w = self.blend(
                local_w,
                global_w,
            )

            self.set_shared(
                mixed_w
            )

            # =================================================
            # STEP 5: VALIDATE MIXED CANDIDATE
            # =================================================

            mixed_metrics = (
                self.evaluate(
                    self.X_val,
                    self.y_val,
                )
            )

            mixed_mf1 = float(
                mixed_metrics[
                    "macro_f1"
                ]
            )

            mix_eval_time = (
                time.perf_counter()
                - t1
            )

            # =================================================
            # STEP 6: VALIDATION GATE
            #
            # delta =
            #     F1_mixed - F1_local
            #
            # gate_margin =
            #     delta - EPS
            #
            # Accept iff:
            #     gate_margin >= 0
            #
            # Equivalent:
            #     mixed F1 >= local F1 + EPS
            # =================================================

            delta_f1 = float(
                mixed_mf1
                - local_mf1
            )

            gate_margin = float(
                delta_f1
                - EPS
            )

            switch_on = int(
                gate_margin
                >= 0.0
            )

            # =================================================
            # STEP 7: ADAPT GAMMA
            #
            # Unified adaptation signal:
            #     gate_margin
            # =================================================

            if ADAPT_GAMMA:

                step = float(
                    ETA
                    * np.tanh(
                        gate_margin
                        /
                        max(
                            float(TAU),
                            1e-8,
                        )
                    )
                )

                self.gamma_global = (
                    clip(
                        float(
                            self.gamma_global
                        )
                        + step,
                        GAMMA_MIN,
                        GAMMA_MAX,
                    )
                )

            self.gamma_local = (
                1.0
                - self.gamma_global
            )

            # =================================================
            # STEP 8: ACCEPT / REJECT CANDIDATE
            # =================================================

            if switch_on:

                accepted_w = mixed_w
                sent_type = "mixed"

                gate_accepts += 1

            else:

                # Restore local shared layer.

                self.set_shared(
                    local_w
                )

                accepted_w = local_w
                sent_type = "local"

                gate_rejects += 1

            print(
                f"[{CLIENT_ID}] "
                f"Local Val Macro-F1="
                f"{local_mf1:.6f} | "
                f"Mixed Val Macro-F1="
                f"{mixed_mf1:.6f}"
            )

            print(
                f"[{CLIENT_ID}] "
                f"Delta="
                f"{delta_f1:+.6f} | "
                f"Gate margin="
                f"{gate_margin:+.6f} | "
                f"Gate="
                f"{'ACCEPT' if switch_on else 'REJECT'}"
            )

            print(
                f"[{CLIENT_ID}] "
                f"Send={sent_type} | "
                f"gamma_local="
                f"{self.gamma_local:.4f} | "
                f"gamma_global="
                f"{self.gamma_global:.4f}"
            )

            # =================================================
            # STEP 9: CURVE LOG
            # =================================================

            with open(
                CURVE_CSV,
                "a",
                newline="",
            ) as f:

                csv.writer(
                    f
                ).writerow([
                    SEED,
                    round_id,

                    f"{local_mf1:.10f}",
                    f"{mixed_mf1:.10f}",

                    f"{delta_f1:+.10f}",
                    f"{gate_margin:+.10f}",

                    switch_on,

                    f"{self.gamma_global:.10f}",
                ])

            # =================================================
            # STEP 10: SEND SHARED LAYER
            # =================================================

            (
                ok,
                bytes_sent,
                rtt,
            ) = (
                self.send_update_retry_once(
                    accepted_w
                )
            )

            total_bytes_sent += int(
                bytes_sent
            )

            if not ok:

                print(
                    f"[{CLIENT_ID}] "
                    "WARNING: "
                    "SendSharedUpdate rejected "
                    "after retry."
                )

            # =================================================
            # STEP 11: STRICT BARRIER
            # =================================================

            target_round = (
                int(
                    self.current_round
                )
                + 1
            )

            (
                _new_global,
                new_server_round,
                barrier_wait,
            ) = (
                self.wait_for_server_round(
                    target_round
                )
            )

            if (
                int(
                    new_server_round
                )
                >= target_round
            ):

                self.current_round = int(
                    new_server_round
                )

                # IMPORTANT:
                # Keep this client's accepted personalized
                # shared layer in the model.
                #
                # The new server layer is only used as the
                # global candidate during the next round.

                print(
                    f"[{CLIENT_ID}] "
                    f"Barrier passed -> "
                    f"server_round="
                    f"{self.current_round} "
                    f"(waited "
                    f"{barrier_wait:.3f}s)"
                )

            else:

                raise TimeoutError(
                    f"[{CLIENT_ID}] "
                    "Barrier timeout: "
                    f"server_round="
                    f"{new_server_round}, "
                    f"expected >= "
                    f"{target_round}"
                )

            round_total_time = (
                time.perf_counter()
                - round_start
            )

            # =================================================
            # STEP 12: COMMUNICATION LOG
            # =================================================

            with open(
                COMM_LOG,
                "a",
                newline="",
            ) as f:

                csv.writer(
                    f
                ).writerow([
                    SEED,
                    round_id,
                    bytes_sent,
                    f"{rtt:.6f}",
                    f"{barrier_wait:.6f}",
                    now_str(),
                ])

            # =================================================
            # STEP 13: ROUND METRICS
            # =================================================

            with open(
                ROUND_LOG,
                "a",
                newline="",
            ) as f:

                csv.writer(
                    f
                ).writerow([
                    CLIENT_ID,
                    METHOD,
                    ARCHITECTURE,
                    SEED,
                    round_id,

                    f"{train_loss:.10f}",
                    f"{train_accuracy:.10f}",

                    f"{local_metrics['accuracy']:.10f}",
                    f"{local_metrics['macro_precision']:.10f}",
                    f"{local_metrics['macro_recall']:.10f}",
                    f"{local_metrics['macro_f1']:.10f}",

                    f"{mixed_metrics['accuracy']:.10f}",
                    f"{mixed_metrics['macro_precision']:.10f}",
                    f"{mixed_metrics['macro_recall']:.10f}",
                    f"{mixed_metrics['macro_f1']:.10f}",

                    f"{delta_f1:+.10f}",
                    f"{gate_margin:+.10f}",

                    switch_on,

                    f"{self.gamma_local:.10f}",
                    f"{self.gamma_global:.10f}",

                    sent_type,

                    f"{local_train_time:.6f}",
                    f"{mix_eval_time:.6f}",
                    f"{rtt:.6f}",
                    f"{barrier_wait:.6f}",
                    f"{round_total_time:.6f}",

                    bytes_sent,

                    now_str(),
                ])

        # ====================================================
        # END TRAINING
        # ====================================================

        total_pftl_time = (
            time.perf_counter()
            - pftl_start
        )

        # ====================================================
        # FINAL TEST EVALUATION
        # ====================================================

        print(
            "\n"
            + "=" * 80
        )

        print(
            "FINAL PFTL TEST EVALUATION"
        )

        print(
            "=" * 80
        )

        test_logits = (
            self.model.predict(
                self.X_test,
                batch_size=BATCH_SIZE,
                verbose=0,
            )
        )

        test_probabilities = (
            tf.nn.softmax(
                test_logits,
                axis=1,
            )
            .numpy()
        )

        test_metrics = (
            calculate_metrics(
                self.y_test,
                test_logits,
            )
        )

        y_pred = (
            test_metrics[
                "predictions"
            ]
        )

        # ====================================================
        # COMMUNICATION SUMMARY
        # ====================================================

        payload_per_round = (
            total_bytes_sent
            / NUM_ROUNDS
        )

        upload_bytes = int(
            total_bytes_sent
        )

        # We are explicitly measuring client-upload payload.
        # Do not claim total communication unless server
        # download bytes are measured separately.

        download_bytes = np.nan
        total_communication_bytes = np.nan

        # ====================================================
        # FINAL MASTER METRICS
        # ====================================================

        final_metrics = {

            "client_id":
                CLIENT_ID,

            "method":
                METHOD,

            "architecture":
                ARCHITECTURE,

            "seed":
                SEED,

            "samples_train":
                len(
                    self.y_train
                ),

            "samples_val":
                len(
                    self.y_val
                ),

            "samples_test":
                len(
                    self.y_test
                ),

            "input_features":
                self.input_features,

            "num_classes":
                NUM_CLASSES,

            "epochs":
                NUM_ROUNDS
                * EPOCHS_PER_ROUND,

            "batch_size":
                BATCH_SIZE,

            "learning_rate":
                LEARNING_RATE,

            "private_adapter_dim":
                PRIVATE_ADAPTER_DIM,

            "interface_dim":
                INTERFACE_DIM,

            "total_parameters":
                self.total_parameters,

            "training_time_sec":
                total_pftl_time,

            "communication_rounds":
                NUM_ROUNDS,

            "payload_per_round_bytes":
                payload_per_round,

            "upload_bytes":
                upload_bytes,

            "download_bytes":
                download_bytes,

            "total_communication_bytes":
                total_communication_bytes,

            "test_accuracy":
                test_metrics[
                    "accuracy"
                ],

            "test_macro_precision":
                test_metrics[
                    "macro_precision"
                ],

            "test_macro_recall":
                test_metrics[
                    "macro_recall"
                ],

            "test_macro_f1":
                test_metrics[
                    "macro_f1"
                ],

            "test_weighted_precision":
                test_metrics[
                    "weighted_precision"
                ],

            "test_weighted_recall":
                test_metrics[
                    "weighted_recall"
                ],

            "test_weighted_f1":
                test_metrics[
                    "weighted_f1"
                ],
        }

        final_df = pd.DataFrame(
            [
                final_metrics
            ]
        )

        final_df.to_csv(
            FINAL_METRICS_CSV,
            index=False,
        )

        # ====================================================
        # PER-CLASS FINAL TEST METRICS
        # ====================================================

        (
            precision_per_class,
            recall_per_class,
            f1_per_class,
            support,
        ) = (
            precision_recall_fscore_support(
                self.y_test,
                y_pred,
                labels=list(
                    range(
                        NUM_CLASSES
                    )
                ),
                average=None,
                zero_division=0,
            )
        )

        per_class_rows = []

        for class_id in range(
            NUM_CLASSES
        ):

            per_class_rows.append(
                {
                    "client_id":
                        CLIENT_ID,

                    "method":
                        METHOD,

                    "architecture":
                        ARCHITECTURE,

                    "seed":
                        SEED,

                    "local_class_id":
                        class_id,

                    "class_name":
                        LOCAL_TO_LABEL[
                            class_id
                        ],

                    "precision":
                        float(
                            precision_per_class[
                                class_id
                            ]
                        ),

                    "recall":
                        float(
                            recall_per_class[
                                class_id
                            ]
                        ),

                    "f1":
                        float(
                            f1_per_class[
                                class_id
                            ]
                        ),

                    "support":
                        int(
                            support[
                                class_id
                            ]
                        ),
                }
            )

        per_class_df = (
            pd.DataFrame(
                per_class_rows
            )
        )

        per_class_df.to_csv(
            PER_CLASS_CSV,
            index=False,
        )

        # ====================================================
        # CONFUSION MATRIX
        # ====================================================

        cm = confusion_matrix(
            self.y_test,
            y_pred,
            labels=list(
                range(
                    NUM_CLASSES
                )
            ),
        )

        cm_df = pd.DataFrame(
            cm,
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        )

        cm_df.to_csv(
            CONFUSION_CSV
        )

        # ====================================================
        # SAVE TEST PREDICTIONS
        # ====================================================

        predictions_df = pd.DataFrame(
            {
                "sample_index":
                    np.arange(
                        len(
                            self.y_test
                        )
                    ),

                "true_local_id":
                    self.y_test,

                "true_label":
                    [
                        LOCAL_TO_LABEL[
                            int(v)
                        ]
                        for v
                        in self.y_test
                    ],

                "predicted_local_id":
                    y_pred,

                "predicted_label":
                    [
                        LOCAL_TO_LABEL[
                            int(v)
                        ]
                        for v
                        in y_pred
                    ],

                "prob_BENIGN":
                    test_probabilities[
                        :, 0
                    ],

                "prob_DoS_GoldenEye":
                    test_probabilities[
                        :, 1
                    ],

                "prob_DoS_slowloris":
                    test_probabilities[
                        :, 2
                    ],
            }
        )

        predictions_df.to_csv(
            PREDICTIONS_CSV,
            index=False,
        )

        # ====================================================
        # SAVE FINAL MODEL
        # ====================================================

        self.model.save(
            MODEL_PATH
        )

        # ====================================================
        # SAVE RUN CONFIGURATION
        # ====================================================

        config = {

            "client_id":
                CLIENT_ID,

            "method":
                METHOD,

            "architecture":
                ARCHITECTURE,

            "seed":
                SEED,

            "dataset":
                DATA_PATH,

            "classes":
                CLASS_NAMES,

            "local_label_mapping":
                LABEL_TO_LOCAL,

            "global_semantic_mapping": {
                "BENIGN": 0,
                "DoS GoldenEye": 7,
                "DoS slowloris": 8,
            },

            "split": {
                "train": 0.70,
                "validation": 0.15,
                "test": 0.15,
            },

            "num_rounds":
                NUM_ROUNDS,

            "epochs_per_round":
                EPOCHS_PER_ROUND,

            "total_local_epochs":
                NUM_ROUNDS
                * EPOCHS_PER_ROUND,

            "batch_size":
                BATCH_SIZE,

            "learning_rate":
                LEARNING_RATE,

            "private_adapter_dim":
                PRIVATE_ADAPTER_DIM,

            "interface_dim":
                INTERFACE_DIM,

            "epsilon":
                EPS,

            "gamma_global_init":
                GAMMA_GLOBAL_INIT,

            "eta":
                ETA,

            "tau":
                TAU,

            "gamma_min":
                GAMMA_MIN,

            "gamma_max":
                GAMMA_MAX,

            "gate_accepts":
                gate_accepts,

            "gate_rejects":
                gate_rejects,

            "gate_acceptance_rate":
                (
                    gate_accepts
                    / NUM_ROUNDS
                ),

            "final_gamma_global":
                self.gamma_global,

            "transformer": {
                "d_model":
                    D_MODEL,

                "num_heads":
                    NUM_HEADS,

                "key_dim":
                    KEY_DIM,

                "ff_dim":
                    FF_DIM,

                "attention_dropout":
                    TRANSFORMER_DROPOUT,

                "num_blocks":
                    1,

                "feature_identity_embedding":
                    True,
            },

            "architecture_details": (
                "Projection(32)+FeatureIDEmbedding-"
                "TransformerBlock(4 heads,"
                "key_dim=8,FF=64)-"
                "GAP-Dense(32)-Dropout(0.25)-"
                "Adapter(8)-SharedDense(8)-"
                "Dense(3 logits)"
            ),

            "classifier":
                "Dense(3), logits",

            "loss": (
                "SparseCategoricalCrossentropy"
                "(from_logits=True)"
            ),

            "optimizer":
                "Adam",

            "clipnorm":
                1.0,

            "preprocessing": (
                "Train-only median imputation "
                "+ train-only StandardScaler"
            ),

            "communication_measurement": (
                "Serialized client-upload "
                "shared-layer payload only"
            ),
        }

        with open(
            CONFIG_JSON,
            "w",
        ) as f:

            json.dump(
                config,
                f,
                indent=4,
            )

        # ====================================================
        # FINAL SUMMARY
        # ====================================================

        print(
            "\n"
            + "=" * 80
        )

        print(
            "FINAL PFTL CLIENT 4 RESULTS"
        )

        print(
            "=" * 80
        )

        print(
            f"Test accuracy        : "
            f"{test_metrics['accuracy']:.6f}"
        )

        print(
            f"Test macro precision : "
            f"{test_metrics['macro_precision']:.6f}"
        )

        print(
            f"Test macro recall    : "
            f"{test_metrics['macro_recall']:.6f}"
        )

        print(
            f"Test macro F1        : "
            f"{test_metrics['macro_f1']:.6f}"
        )

        print(
            f"Test weighted F1     : "
            f"{test_metrics['weighted_f1']:.6f}"
        )

        print(
            "\nPer-class test results:"
        )

        print(
            per_class_df.to_string(
                index=False
            )
        )

        print(
            "\nGate summary:"
        )

        print(
            f"Accepted             : "
            f"{gate_accepts}/"
            f"{NUM_ROUNDS}"
        )

        print(
            f"Rejected             : "
            f"{gate_rejects}/"
            f"{NUM_ROUNDS}"
        )

        print(
            f"Acceptance rate      : "
            f"{100.0 * gate_accepts / NUM_ROUNDS:.2f}%"
        )

        print(
            f"Final gamma_global   : "
            f"{self.gamma_global:.6f}"
        )

        print(
            f"Final gamma_local    : "
            f"{self.gamma_local:.6f}"
        )

        print(
            "\nCommunication:"
        )

        print(
            f"Upload bytes         : "
            f"{upload_bytes}"
        )

        print(
            f"Mean upload/round    : "
            f"{payload_per_round:.2f} B"
        )

        print(
            "\nTiming:"
        )

        print(
            f"Local training time  : "
            f"{total_local_training_time:.3f} sec"
        )

        print(
            f"Total PFTL time      : "
            f"{total_pftl_time:.3f} sec"
        )

        print(
            "\nSaved:"
        )

        print(
            f"  {ROUND_LOG}"
        )

        print(
            f"  {CURVE_CSV}"
        )

        print(
            f"  {COMM_LOG}"
        )

        print(
            f"  {FINAL_METRICS_CSV}"
        )

        print(
            f"  {PER_CLASS_CSV}"
        )

        print(
            f"  {CONFUSION_CSV}"
        )

        print(
            f"  {PREDICTIONS_CSV}"
        )

        print(
            f"  {MODEL_PATH}"
        )

        print(
            f"  {CONFIG_JSON}"
        )

        print(
            "\nPFTL Client 4 "
            "completed successfully."
        )


# ============================================================
# 14. RUN
# ============================================================

if __name__ == "__main__":

    client = PFTLClient()

    client.run()