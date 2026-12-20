
#!/usr/bin/env python3.10
"""
PFTL Experiment 3 — Client 4 (Transformer)

Private:
    Feature projection
    Feature identity embeddings
    Multi-head self-attention
    Transformer feed-forward block
    Global average pooling
    Private dense layer
    Private adapter
    Private classifier

Shared:
    shared_dense (Dense(8))

All 30 seeds accumulate in six CSV files:
    final_test_all_seeds.csv
    round_metrics_all_seeds.csv
    communication_all_seeds.csv
    personalization_all_seeds.csv
    per_class_all_seeds.csv
    run_manifest.csv
"""

import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
import sys
import csv
import time
import uuid
import pickle
import random
import fcntl
import traceback
from pathlib import Path
from datetime import datetime, timezone

# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEEDS = fp.SEEDS

if "SEED" in os.environ:
    SEED = int(os.environ["SEED"])
else:
    SEED_INDEX = int(os.environ.get("SEED_INDEX", "0"))
    SEED = SEEDS[SEED_INDEX]

if SEED not in SEEDS:
    raise ValueError(f"Unsupported experiment seed: {SEED}")

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import grpc
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    log_loss,
)

from tensorflow.keras import layers, models, optimizers

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

CLIENT_ID = 'client4'
METHOD = "PFTL"
ARCHITECTURE = "Transformer"

SERVER_ADDRESS = os.getenv('SERVER_ADDRESS','127.0.0.1:50051')

NUM_ROUNDS = int(os.getenv('NUM_ROUNDS','50'))
EPOCHS_PER_ROUND = 1
BATCH_SIZE = 128
LR = float(os.environ.get("LR", "0.001"))

PRIVATE_DIM = 8
SHARED_DIM = 8

# Private Transformer settings
EMBED_DIM = 32
NUM_HEADS = 4
KEY_DIM = 8
FF_DIM = 64
PRIVATE_DENSE = 32
TRANSFORMER_DROPOUT = 0.10

PROJECT_ROOT = fp.EXP.parents[1]

METHOD_ROOT = (
    fp.EXP/'PFTL_exp3'
)

CSV_PATH = fp.dataset_path('client4')

OUT_DIR = fp.output_dir('PFTL','client4')
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COL = 'Attack'

CLASS_NAMES = fp.CLASSES
CLASS_TO_ID = {name:i for i,name in enumerate(fp.CLASSES)}

TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.17647058823529413

# ============================================================
# 3. PERSONALIZATION
# ============================================================

ADAPT_GAMMA = True
EPS = 0.001

GAMMA_GLOBAL_INIT = 0.50
ETA = 0.05
TAU = 0.05

GAMMA_MIN = 0.10
GAMMA_MAX = 0.90

# ============================================================
# 4. NETWORKING
# ============================================================

MAX_GRPC_MSG = 50 * 1024 * 1024

RPC_TIMEOUT_SEC = 120
WAIT_FOR_SERVER_MAX_SEC = 600
WAIT_FOR_SERVER_SLEEP_SEC = 2.0

BARRIER_TIMEOUT_SEC = 900
BARRIER_POLL_SEC = 1.0

RUN_ID = (
    f"{CLIENT_ID}_seed{SEED}_{uuid.uuid4().hex}"
)

# ============================================================
# 5. PROTOBUF
# ============================================================

# Uses generated protobuf files in the same directory.
# If your server uses another protobuf package, change
# these imports to match the server.

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import myproto_pb2
import myproto_pb2_grpc

# ============================================================
# 6. CSV OUTPUT FILES
# ============================================================

FINAL_CSV = OUT_DIR / "final_test_all_seeds.csv"
ROUND_CSV = OUT_DIR / "round_metrics_all_seeds.csv"
COMM_CSV = OUT_DIR / "communication_all_seeds.csv"
PERSONAL_CSV = OUT_DIR / "personalization_all_seeds.csv"
CLASS_CSV = OUT_DIR / "per_class_all_seeds.csv"
MANIFEST_CSV = OUT_DIR / "run_manifest.csv"

SCHEMAS = {
    FINAL_CSV: [
        "run_id", "seed", "client_id", "method",
        "architecture", "dataset", "rounds",
        "epochs_per_round", "batch_size", "learning_rate",
        "private_dim", "shared_dim", "num_classes",
        "num_features", "train_samples", "val_samples",
        "test_samples", "total_parameters",
        "test_accuracy", "test_macro_precision",
        "test_macro_recall", "test_macro_f1",
        "test_weighted_precision", "test_weighted_recall",
        "test_weighted_f1", "test_loss",
        "total_pftl_time_sec",
        "total_local_training_time_sec",
        "total_round_time_sec",
        "total_upload_bytes", "total_download_bytes",
        "total_communication_bytes",
        "total_upload_messages", "total_download_messages",
        "final_gamma_local", "final_gamma_global",
        "accepted_rounds", "rejected_rounds",
        "timestamp",
    ],

    ROUND_CSV: [
        "run_id", "seed", "client_id", "round",
        "server_round", "stage",
        "train_loss", "train_accuracy",
        "fit_val_loss", "fit_val_accuracy",
        "validation_loss", "validation_accuracy",
        "macro_precision", "macro_recall", "macro_f1",
        "weighted_precision", "weighted_recall",
        "weighted_f1",
        "local_training_time_sec",
        "mix_time_sec", "round_total_time_sec",
        "timestamp",
    ],

    COMM_CSV: [
        "run_id", "seed", "client_id", "round",
        "operation", "attempt", "request_bytes",
        "response_bytes", "upload_bytes",
        "download_bytes", "total_bytes",
        "duration_sec", "server_round",
        "success", "timestamp",
    ],

    PERSONAL_CSV: [
        "run_id", "seed", "client_id", "round",
        "local_macro_f1", "mixed_macro_f1",
        "delta_macro_f1", "gate_margin",
        "switch_on", "selected_model",
        "gamma_local_before", "gamma_global_before",
        "gamma_local_after", "gamma_global_after",
        "eps", "eta", "tau", "timestamp",
    ],

    CLASS_CSV: [
        "run_id", "seed", "client_id",
        "class_id", "class_name", "support",
        "precision", "recall", "f1", "timestamp",
    ],

    MANIFEST_CSV: [
        "run_id", "seed", "client_id", "method",
        "architecture", "dataset", "status",
        "rounds_completed", "start_timestamp",
        "end_timestamp", "error_message",
    ],
}


def now_str():
    return datetime.now(timezone.utc).isoformat()


def append_csv(path, row):
    """
    Append without overwriting previous seeds.
    Validate the existing CSV header.
    """
    fields = SCHEMAS[path]

    with open(
        path, "a+", newline="", encoding="utf-8"
    ) as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)

        try:
            f.seek(0, os.SEEK_END)
            empty = f.tell() == 0

            if not empty:
                f.seek(0)
                header = next(csv.reader(f), [])

                if header != fields:
                    raise RuntimeError(
                        f"CSV schema mismatch: {path}"
                    )

                f.seek(0, os.SEEK_END)

            writer = csv.DictWriter(
                f,
                fieldnames=fields,
                extrasaction="ignore",
            )

            if empty:
                writer.writeheader()

            writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())

        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def log_manifest(
    status, rounds_completed, started, error=""
):
    append_csv(MANIFEST_CSV, {
        "run_id": RUN_ID,
        "seed": SEED,
        "client_id": CLIENT_ID,
        "method": METHOD,
        "architecture": ARCHITECTURE,
        "dataset": str(CSV_PATH),
        "status": status,
        "rounds_completed": rounds_completed,
        "start_timestamp": started,
        "end_timestamp": now_str(),
        "error_message": str(error)[:2000],
    })


# ============================================================
# 7. METRICS
# ============================================================

def evaluate(model, X, y, num_classes):
    logits = model.predict(
        X, batch_size=1024, verbose=0
    )

    probs = tf.nn.softmax(
        logits, axis=1
    ).numpy()

    pred = np.argmax(probs, axis=1)
    labels = list(range(num_classes))

    mp, mr, mf1, _ = precision_recall_fscore_support(
        y, pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    wp, wr, wf1, _ = precision_recall_fscore_support(
        y, pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
        "loss": float(
            log_loss(y, probs, labels=labels)
        ),
        "predictions": pred,
    }


def update_gamma(
    gamma_global, local_f1, mixed_f1
):
    delta = mixed_f1 - local_f1
    margin = delta - EPS

    step = ETA * np.tanh(
        margin / max(TAU, 1e-8)
    )

    new_global = float(np.clip(
        gamma_global + step,
        GAMMA_MIN,
        GAMMA_MAX,
    ))

    return (
        1.0 - new_global,
        new_global,
    )


# ============================================================
# 8. PRIVATE TRANSFORMER ARCHITECTURE
# ============================================================

class FeatureIdentityEmbedding(layers.Layer):
    """Learned identity embedding for each IDS feature."""

    def __init__(
        self, num_features, embed_dim, **kwargs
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
        return inputs + self.feature_embeddings

    def get_config(self):
        return dict(super().get_config(),num_features=self.num_features,embed_dim=self.embed_dim)


def transformer_block(
    x, embed_dim, num_heads,
    key_dim, ff_dim, dropout_rate,
):
    attention_output = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout_rate,
        name="private_multihead_attention",
    )(x, x)

    attention_output = layers.Dropout(
        dropout_rate,
        name="private_attention_dropout",
    )(attention_output)

    x = layers.Add(
        name="private_attention_residual"
    )([x, attention_output])

    x = layers.LayerNormalization(
        epsilon=1e-6,
        name="private_attention_norm",
    )(x)

    ff_output = layers.Dense(
        ff_dim,
        activation="relu",
        name="private_transformer_ff1",
    )(x)

    ff_output = layers.Dropout(
        dropout_rate,
        name="private_transformer_ff_dropout",
    )(ff_output)

    ff_output = layers.Dense(
        embed_dim,
        activation=None,
        name="private_transformer_ff2",
    )(ff_output)

    x = layers.Add(
        name="private_ff_residual"
    )([x, ff_output])

    x = layers.LayerNormalization(
        epsilon=1e-6,
        name="private_ff_norm",
    )(x)

    return x


def build_transformer(input_shape, num_classes):
    inp = layers.Input(
        shape=input_shape,
        name="input",
    )

    # Private feature projection
    x = layers.Dense(
        EMBED_DIM,
        activation=None,
        name="private_feature_projection",
    )(inp)

    # Private feature identity
    x = FeatureIdentityEmbedding(
        num_features=input_shape[0],
        embed_dim=EMBED_DIM,
        name="private_feature_identity",
    )(x)

    # Private attention block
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
        name="private_transformer_dense",
    )(x)

    x = layers.Dropout(
        0.25,
        name="private_transformer_dropout",
    )(x)

    # Private adapter
    x = layers.Dense(
        PRIVATE_DIM,
        activation="relu",
        name="private_adapter",
    )(x)

    # The only federated layer
    x = layers.Dense(
        SHARED_DIM,
        activation="relu",
        name="shared_dense",
    )(x)

    # Private classifier
    out = layers.Dense(
        num_classes,
        activation=None,
        name="y_out",
    )(x)

    model = models.Model(
        inp,
        out,
        name=f"PFTL_{CLIENT_ID}_Transformer",
    )

    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=LR,
            clipnorm=1.0,
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        ),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


# ============================================================
# 9. CLIENT
# ============================================================

class PFTLClient4:

    def __init__(self):
        self.current_round = 0
        self.rounds_completed = 0

        self.gamma_global = GAMMA_GLOBAL_INIT
        self.gamma_local = 1.0 - self.gamma_global

        self.accepted_rounds = 0
        self.rejected_rounds = 0

        self.total_upload_bytes = 0
        self.total_download_bytes = 0

        self._accounted_global_rounds = set()
        self.upload_messages = 0
        self.download_messages = 0

        self.total_training_time = 0.0
        self.total_round_time = 0.0

        self.load_data()

        self.model = build_transformer(
            self.input_shape,
            self.num_classes,
        )

        self.channel = grpc.insecure_channel(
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

        self.stub = myproto_pb2_grpc.AggregatorStub(
            self.channel
        )

        self.model.summary()

        self.wait_for_server()

        _, server_round = self.pull_global(
            0, "initial_sync"
        )

        if server_round != 0:
            raise RuntimeError(
                "Expected a fresh server at round 0; "
                f"received round {server_round}"
            )

        self.current_round = server_round

    # ========================================================
    # DATA
    # ========================================================

    def load_data(self):
        fp.load_client(self,CLIENT_ID,OUT_DIR)
        print(CLIENT_ID,"split 42:",len(self.y_train),len(self.y_val),len(self.y_test),"shape:",self.input_shape,flush=True)

    # ========================================================
    # SHARED LAYER
    # ========================================================

    def get_shared(self):
        return self.model.get_layer(
            "shared_dense"
        ).get_weights()

    def set_shared(self, weights):
        if not isinstance(weights, (list, tuple)):
            raise ValueError(
                "Shared weights must be list or tuple"
            )

        expected = self.get_shared()

        if len(weights) != len(expected):
            raise ValueError(
                "Invalid shared-layer weight count"
            )

        for received, reference in zip(
            weights, expected
        ):
            if np.shape(received) != np.shape(reference):
                raise ValueError(
                    "Shared-layer shape mismatch: "
                    f"{np.shape(received)} versus "
                    f"{np.shape(reference)}"
                )

            if not np.isfinite(received).all():
                raise ValueError(
                    "Nonfinite shared weights"
                )

        self.model.get_layer(
            "shared_dense"
        ).set_weights(list(weights))

    def blend(self, local_w, global_w):
        return [
            self.gamma_local * l
            + self.gamma_global * g
            for l, g in zip(local_w, global_w)
        ]

    # ========================================================
    # COMMUNICATION LOGGING
    # ========================================================

    def log_communication(
        self,
        round_id,
        operation,
        request,
        response,
        duration,
        server_round,
        success,
        attempt=1,
    ):
        # Protobuf message sizes, excluding transport,
        # HTTP/2, TLS, and network framing overhead.
        # Application-level payload accounting (not protobuf envelope or RPC traffic).
        # PFTL uploads shared-layer parameters, unlike FedGH class means.
        upload_bytes = 0
        download_bytes = 0
        if operation == "send_update" and success and request is not None:
            upload_bytes = len(request.weights)
        elif (operation not in ("send_update", "server_reachability")
              and success and response is not None
              and getattr(response, "weights", b"")):
            # A new global round is counted once, even if polled repeatedly.
            version = int(server_round)
            if version not in self._accounted_global_rounds:
                download_bytes = len(response.weights)
                self._accounted_global_rounds.add(version)
        self.total_upload_bytes += upload_bytes
        self.total_download_bytes += download_bytes
        if upload_bytes:
            self.upload_messages += 1
        if download_bytes:
            self.download_messages += 1

        append_csv(COMM_CSV, {
            "run_id": RUN_ID,
            "seed": SEED,
            "client_id": CLIENT_ID,
            "round": round_id,
            "operation": operation,
            "attempt": attempt,
            "request_bytes": upload_bytes,
            "response_bytes": download_bytes,
            "upload_bytes": upload_bytes,
            "download_bytes": download_bytes,
            "total_bytes": upload_bytes + download_bytes,
            "duration_sec": duration,
            "server_round": server_round,
            "success": int(success),
            "timestamp": now_str(),
        })

    # ========================================================
    # SERVER COMMUNICATION
    # ========================================================

    def pull_global(
        self, round_id, operation="pull_global"
    ):
        request = myproto_pb2.EmptyRequest()

        response = None
        t0 = time.perf_counter()

        try:
            response = self.stub.GetSharedWeights(
                request,
                metadata=[("client_id", CLIENT_ID)],
                timeout=RPC_TIMEOUT_SEC,
            )

            duration = time.perf_counter() - t0
            server_round = int(response.round)

            self.log_communication(
                round_id,
                operation,
                request,
                response,
                duration,
                server_round,
                True,
            )

            try:
                weights = pickle.loads(
                    response.weights
                )
            except (
                pickle.UnpicklingError,
                EOFError,
                TypeError,
                ValueError,
            ):
                weights = None

            return weights, server_round

        except Exception:
            self.log_communication(
                round_id,
                operation,
                request,
                response,
                time.perf_counter() - t0,
                self.current_round,
                False,
            )
            raise

    def wait_for_server(self):
        start = time.perf_counter()

        while True:
            try:
                self.pull_global(
                    0, "server_reachability"
                )
                return

            except grpc.RpcError:
                if (
                    time.perf_counter() - start
                    > WAIT_FOR_SERVER_MAX_SEC
                ):
                    raise TimeoutError(
                        "Aggregator not reachable"
                    )

                time.sleep(
                    WAIT_FOR_SERVER_SLEEP_SEC
                )

    def send_update(
        self, weights, round_id, attempt=1
    ):
        payload = pickle.dumps(
            weights,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

        request = myproto_pb2.SharedUpdate(
            weights=payload,
            round=int(self.current_round),
            num_samples=int(len(self.X_train)),
        )

        response = None
        t0 = time.perf_counter()

        try:
            response = self.stub.SendSharedUpdate(
                request,
                metadata=[("client_id", CLIENT_ID)],
                timeout=RPC_TIMEOUT_SEC,
            )

            ok = bool(
                getattr(response, "ok", False)
            )

            self.log_communication(
                round_id,
                "send_update",
                request,
                response,
                time.perf_counter() - t0,
                self.current_round,
                ok,
                attempt,
            )

            return ok

        except Exception:
            self.log_communication(
                round_id,
                "send_update",
                request,
                response,
                time.perf_counter() - t0,
                self.current_round,
                False,
                attempt,
            )
            raise

    def send_update_retry_once(
        self, weights, round_id
    ):
        if self.send_update(
            weights, round_id, 1
        ):
            return True

        _, server_round = self.pull_global(
            round_id, "resync_after_reject"
        )

        if server_round != self.current_round:
            raise RuntimeError(
                "Server advanced after rejected update. "
                "Unsafe to retry this round."
            )

        return self.send_update(
            weights, round_id, 2
        )

    def wait_for_server_round(
        self, target_round, round_id
    ):
        start = time.perf_counter()

        while True:
            _, server_round = self.pull_global(
                round_id, "barrier_poll"
            )

            if server_round == target_round:
                return (
                    time.perf_counter() - start
                )

            if server_round > target_round:
                raise RuntimeError(
                    f"Server skipped expected round "
                    f"{target_round}; got {server_round}"
                )

            if (
                time.perf_counter() - start
                > BARRIER_TIMEOUT_SEC
            ):
                raise TimeoutError(
                    f"Barrier timeout: expected "
                    f"{target_round}, got {server_round}"
                )

            time.sleep(BARRIER_POLL_SEC)

    # ========================================================
    # TRAINING
    # ========================================================

    def train_one_round(self):
        history = self.model.fit(
            self.X_train,
            self.y_train,
            validation_data=(
                self.X_val,
                self.y_val,
            ),
            epochs=EPOCHS_PER_ROUND,
            batch_size=BATCH_SIZE,
            class_weight=self.class_weight,
            verbose=1,
        )

        h = history.history

        return {
            "train_loss": float(
                h["loss"][-1]
            ),
            "train_accuracy": float(
                h["accuracy"][-1]
            ),
            "fit_val_loss": float(
                h["val_loss"][-1]
            ),
            "fit_val_accuracy": float(
                h["val_accuracy"][-1]
            ),
        }

    def log_round(
        self,
        round_id,
        server_round,
        stage,
        training,
        metrics,
        train_time,
        mix_time,
        round_time,
    ):
        append_csv(ROUND_CSV, {
            "run_id": RUN_ID,
            "seed": SEED,
            "client_id": CLIENT_ID,
            "round": round_id,
            "server_round": server_round,
            "stage": stage,
            **training,
            "validation_loss": metrics["loss"],
            "validation_accuracy": metrics["accuracy"],
            "macro_precision":
                metrics["macro_precision"],
            "macro_recall":
                metrics["macro_recall"],
            "macro_f1":
                metrics["macro_f1"],
            "weighted_precision":
                metrics["weighted_precision"],
            "weighted_recall":
                metrics["weighted_recall"],
            "weighted_f1":
                metrics["weighted_f1"],
            "local_training_time_sec":
                train_time,
            "mix_time_sec":
                mix_time,
            "round_total_time_sec":
                round_time,
            "timestamp": now_str(),
        })

    # ========================================================
    # FEDERATED TRAINING
    # ========================================================

    def run(self):
        started = now_str()
        start = time.perf_counter()

        try:
            for round_id in range(
                1, NUM_ROUNDS + 1
            ):
                round_start = time.perf_counter()

                # Verify round synchronization.
                _, server_round = self.pull_global(
                    round_id, "round_start_sync"
                )

                if server_round != self.current_round:
                    raise RuntimeError(
                        f"Round mismatch: local="
                        f"{self.current_round}, "
                        f"server={server_round}"
                    )

                print(
                    f"\n[{CLIENT_ID}] "
                    f"Round {round_id}/{NUM_ROUNDS} "
                    f"| Seed={SEED}"
                )

                # ------------------------------------
                # 1. LOCAL TRAINING
                # ------------------------------------

                t0 = time.perf_counter()

                training = self.train_one_round()

                train_time = (
                    time.perf_counter() - t0
                )

                self.total_training_time += train_time

                local_weights = self.get_shared()

                local_metrics = evaluate(
                    self.model,
                    self.X_val,
                    self.y_val,
                    self.num_classes,
                )

                # ------------------------------------
                # 2. GLOBAL CANDIDATE
                # ------------------------------------

                t1 = time.perf_counter()

                global_weights, global_round = (
                    self.pull_global(
                        round_id,
                        "global_for_mixing",
                    )
                )

                if global_round != self.current_round:
                    raise RuntimeError(
                        "Server advanced during mixing"
                    )

                if global_weights is None:
                    global_weights = local_weights

                # Validate before blending.
                expected = local_weights

                if (
                    len(global_weights)
                    != len(expected)
                ):
                    raise ValueError(
                        "Global shared-layer weight count mismatch"
                    )

                for g, l in zip(
                    global_weights, expected
                ):
                    if np.shape(g) != np.shape(l):
                        raise ValueError(
                            "Global shared-layer shape mismatch"
                        )

                    if not np.isfinite(g).all():
                        raise ValueError(
                            "Nonfinite global shared weights"
                        )

                mixed_weights = self.blend(
                    local_weights,
                    global_weights,
                )

                self.set_shared(mixed_weights)

                mix_time = (
                    time.perf_counter() - t1
                )

                # ------------------------------------
                # 3. EVALUATE MIXED MODEL
                # ------------------------------------

                mixed_metrics = evaluate(
                    self.model,
                    self.X_val,
                    self.y_val,
                    self.num_classes,
                )

                local_f1 = local_metrics["macro_f1"]
                mixed_f1 = mixed_metrics["macro_f1"]

                delta = mixed_f1 - local_f1
                gate_margin = delta - EPS

                gamma_local_before = (
                    self.gamma_local
                )
                gamma_global_before = (
                    self.gamma_global
                )

                # ------------------------------------
                # 4. VALIDATION SAFETY GATE
                # ------------------------------------

                accepted = gate_margin >= 0.0

                if accepted:
                    selected = "mixed"
                    weights_to_send = mixed_weights
                    self.accepted_rounds += 1
                else:
                    self.set_shared(local_weights)
                    selected = "local"
                    weights_to_send = local_weights
                    self.rejected_rounds += 1

                # ------------------------------------
                # 5. ADAPTIVE GAMMA
                # ------------------------------------

                if ADAPT_GAMMA:
                    (
                        self.gamma_local,
                        self.gamma_global,
                    ) = update_gamma(
                        self.gamma_global,
                        local_f1,
                        mixed_f1,
                    )

                append_csv(PERSONAL_CSV, {
                    "run_id": RUN_ID,
                    "seed": SEED,
                    "client_id": CLIENT_ID,
                    "round": round_id,
                    "local_macro_f1": local_f1,
                    "mixed_macro_f1": mixed_f1,
                    "delta_macro_f1": delta,
                    "gate_margin": gate_margin,
                    "switch_on": int(accepted),
                    "selected_model": selected,
                    "gamma_local_before":
                        gamma_local_before,
                    "gamma_global_before":
                        gamma_global_before,
                    "gamma_local_after":
                        self.gamma_local,
                    "gamma_global_after":
                        self.gamma_global,
                    "eps": EPS,
                    "eta": ETA,
                    "tau": TAU,
                    "timestamp": now_str(),
                })

                print(
                    f"Local F1={local_f1:.6f} | "
                    f"Mixed F1={mixed_f1:.6f} | "
                    f"Selected={selected} | "
                    f"Gamma={self.gamma_global:.4f}"
                )

                # ------------------------------------
                # 6. SEND SELECTED SHARED LAYER
                # ------------------------------------

                ok = self.send_update_retry_once(
                    weights_to_send,
                    round_id,
                )

                if not ok:
                    raise RuntimeError(
                        f"Update rejected at round "
                        f"{round_id}"
                    )

                # ------------------------------------
                # 7. STRICT BARRIER
                # ------------------------------------

                target_round = (
                    self.current_round + 1
                )

                waited = self.wait_for_server_round(
                    target_round,
                    round_id,
                )

                self.current_round = target_round

                # Keep the personalized shared layer.
                # Do not install global weights here.

                round_time = (
                    time.perf_counter()
                    - round_start
                )

                self.total_round_time += round_time

                # ------------------------------------
                # 8. ROUND METRICS
                # ------------------------------------

                self.log_round(
                    round_id,
                    server_round,
                    "LOCAL",
                    training,
                    local_metrics,
                    train_time,
                    mix_time,
                    round_time,
                )

                self.log_round(
                    round_id,
                    server_round,
                    "MIXED",
                    training,
                    mixed_metrics,
                    train_time,
                    mix_time,
                    round_time,
                )

                self.rounds_completed += 1

                print(
                    f"Barrier passed | "
                    f"wait={waited:.3f}s | "
                    f"round_time={round_time:.3f}s"
                )

            # ----------------------------------------
            # FINAL TEST
            # ----------------------------------------

            total_pftl_time = (
                time.perf_counter() - start
            )

            self.final_test(
                total_pftl_time
            )

            log_manifest(
                "completed",
                self.rounds_completed,
                started,
            )

        except Exception:
            log_manifest(
                "failed",
                self.rounds_completed,
                started,
                traceback.format_exc(),
            )
            raise

        finally:
            self.channel.close()

    # ========================================================
    # FINAL HELD-OUT TEST
    # ========================================================

    def final_test(self, total_pftl_time):
        metrics = evaluate(
            self.model,
            self.X_test,
            self.y_test,
            self.num_classes,
        )

        pred = metrics["predictions"]
        labels = list(range(self.num_classes))

        p, r, f1, support = (
            precision_recall_fscore_support(
                self.y_test,
                pred,
                labels=labels,
                average=None,
                zero_division=0,
            )
        )

        # Per-class metrics
        for i, name in enumerate(CLASS_NAMES):
            append_csv(CLASS_CSV, {
                "run_id": RUN_ID,
                "seed": SEED,
                "client_id": CLIENT_ID,
                "class_id": i,
                "class_name": name,
                "support": int(support[i]),
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "timestamp": now_str(),
            })

        total_bytes = (
            self.total_upload_bytes
            + self.total_download_bytes
        )

        # One final-test row per completed run
        append_csv(FINAL_CSV, {
            "run_id": RUN_ID,
            "seed": SEED,
            "client_id": CLIENT_ID,
            "method": METHOD,
            "architecture": ARCHITECTURE,
            "dataset": str(CSV_PATH),
            "rounds": NUM_ROUNDS,
            "epochs_per_round": EPOCHS_PER_ROUND,
            "batch_size": BATCH_SIZE,
            "learning_rate": LR,
            "private_dim": PRIVATE_DIM,
            "shared_dim": SHARED_DIM,
            "num_classes": self.num_classes,
            "num_features": self.input_shape[0],
            "train_samples": len(self.X_train),
            "val_samples": len(self.X_val),
            "test_samples": len(self.X_test),
            "total_parameters":
                self.model.count_params(),
            "test_accuracy":
                metrics["accuracy"],
            "test_macro_precision":
                metrics["macro_precision"],
            "test_macro_recall":
                metrics["macro_recall"],
            "test_macro_f1":
                metrics["macro_f1"],
            "test_weighted_precision":
                metrics["weighted_precision"],
            "test_weighted_recall":
                metrics["weighted_recall"],
            "test_weighted_f1":
                metrics["weighted_f1"],
            "test_loss":
                metrics["loss"],
            "total_pftl_time_sec":
                total_pftl_time,
            "total_local_training_time_sec":
                self.total_training_time,
            "total_round_time_sec":
                self.total_round_time,
            "total_upload_bytes":
                self.total_upload_bytes,
            "total_download_bytes":
                self.total_download_bytes,
            "total_communication_bytes":
                total_bytes,
            "total_upload_messages":
                self.upload_messages,
            "total_download_messages":
                self.download_messages,
            "final_gamma_local":
                self.gamma_local,
            "final_gamma_global":
                self.gamma_global,
            "accepted_rounds":
                self.accepted_rounds,
            "rejected_rounds":
                self.rejected_rounds,
            "timestamp": now_str(),
        })

        print("\n===== CLIENT 4 FINAL TEST =====")
        print("Seed:", SEED)
        print("Run ID:", RUN_ID)
        print(
            f"Accuracy: "
            f"{metrics['accuracy']:.6f}"
        )
        print(
            f"Macro-F1: "
            f"{metrics['macro_f1']:.6f}"
        )
        print(
            f"Macro-Recall: "
            f"{metrics['macro_recall']:.6f}"
        )
        print(
            f"Macro-Precision: "
            f"{metrics['macro_precision']:.6f}"
        )
        print(
            f"Weighted-F1: "
            f"{metrics['weighted_f1']:.6f}"
        )
        print(
            f"Test Loss: "
            f"{metrics['loss']:.6f}"
        )
        print(
            f"Upload bytes: "
            f"{self.total_upload_bytes:,}"
        )
        print(
            f"Download bytes: "
            f"{self.total_download_bytes:,}"
        )
        print(
            f"Total time: "
            f"{total_pftl_time:.3f}s"
        )

        print("\nClassification report:")
        print(classification_report(
            self.y_test,
            pred,
            labels=labels,
            target_names=CLASS_NAMES,
            zero_division=0,
        ))

        print("\nConfusion matrix:")
        print(confusion_matrix(
            self.y_test,
            pred,
            labels=labels,
        ))

        print("\nSaved to:", OUT_DIR)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PFTL EXPERIMENT 3 — CLIENT 4 TRANSFORMER")
    print("Seed:", SEED)
    print("Server:", SERVER_ADDRESS)
    print("Dataset:", CSV_PATH)
    print("Results:", OUT_DIR)
    print("=" * 60)

    PFTLClient4().run()
