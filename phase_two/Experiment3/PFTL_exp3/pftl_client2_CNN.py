
#!/usr/bin/env python3.10
"""
PFTL Experiment 3 - Client 2 (1D-CNN)

- 30 seeds, one coordinated seed per process
- Per-client, append-only CSV files
- Training and validation metrics by round
- Local versus mixed validation metrics
- Adaptive gamma and safety-gate decisions
- Protobuf upload/download accounting
- Strict federated synchronization barrier
- Final held-out test and per-class metrics

Requires the compatible PFTL_Aggregator.py server.

Communication bytes represent serialized protobuf messages,
not actual network-wire bytes.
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
import traceback
import fcntl
from pathlib import Path
from datetime import datetime, timezone

# ============================================================
# SEEDS
# ============================================================

SEEDS = fp.SEEDS

if "SEED" in os.environ:
    SEED = int(os.environ["SEED"])
else:
    SEED_INDEX = int(os.environ.get("SEED_INDEX", "0"))
    if not 0 <= SEED_INDEX < len(SEEDS):
        raise ValueError("SEED_INDEX must be 0 through 29")
    SEED = SEEDS[SEED_INDEX]

if SEED not in SEEDS:
    raise ValueError(f"Seed {SEED} is not in the 30-seed list")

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
# EXPERIMENT CONFIGURATION
# ============================================================

CLIENT_ID = 'client2'
SERVER_ADDRESS = os.getenv('SERVER_ADDRESS','127.0.0.1:50051')

NUM_ROUNDS = int(os.getenv('NUM_ROUNDS','50'))
EPOCHS_PER_ROUND = 1
BATCH_SIZE = 128
LR = float(os.environ.get("LR", "0.001"))

PRIVATE_DIM = 8
SHARED_DIM = 8

PROJECT_ROOT = fp.EXP.parents[1]
EXPERIMENT_ROOT = (
    fp.EXP
)
METHOD_ROOT = fp.EXP/'PFTL_exp3'

CSV_PATH = fp.dataset_path('client2') 
OUT_DIR = fp.output_dir('PFTL','client2')
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COL = 'Attack'

CLASS_NAMES = fp.CLASSES

# Dataset-specific original CIC-IoT-2023 labels.
# Class IDs are determined deterministically from the dataset.
# This preserves the original multiclass classification task.
CLASS_NAMES = fp.CLASSES
CLASS_TO_ID = {name:i for i,name in enumerate(fp.CLASSES)}

TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.17647058823529413

# PFTL safety gate
ADAPT_GAMMA = True
EPS = 0.001

GAMMA_GLOBAL_INIT = 0.50
ETA = 0.05
TAU = 0.05
GAMMA_MIN = 0.10
GAMMA_MAX = 0.90

# Networking
MAX_GRPC_MSG = 50 * 1024 * 1024
RPC_TIMEOUT_SEC = 120
WAIT_FOR_SERVER_MAX_SEC = 600
WAIT_FOR_SERVER_SLEEP_SEC = 2.0
BARRIER_TIMEOUT_SEC = 900
BARRIER_POLL_SEC = 1.0

RUN_ID = (
    f"{CLIENT_ID}_seed{SEED}_"
    f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}_"
    f"{uuid.uuid4().hex[:8]}"
)

# ============================================================
# PROTOBUF IMPORTS
# ============================================================

# Generated protobuf files are beside this script.
# Also supports package-qualified imports if needed.

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import myproto_pb2
import myproto_pb2_grpc

# ============================================================
# OUTPUT FILES
# ============================================================

FINAL_TEST_CSV = OUT_DIR / "final_test_all_seeds.csv"
ROUND_CSV = OUT_DIR / "round_metrics_all_seeds.csv"
COMM_CSV = OUT_DIR / "communication_all_seeds.csv"
PERSONALIZATION_CSV = (
    OUT_DIR / "personalization_all_seeds.csv"
)
PER_CLASS_CSV = OUT_DIR / "per_class_all_seeds.csv"
MANIFEST_CSV = OUT_DIR / "run_manifest.csv"

CSV_FIELDS = {
    FINAL_TEST_CSV: [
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
        "timestamp"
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
        "timestamp"
    ],
    COMM_CSV: [
        "run_id", "seed", "client_id", "round",
        "operation", "attempt", "request_bytes",
        "response_bytes", "upload_bytes",
        "download_bytes", "total_bytes",
        "duration_sec", "server_round",
        "success", "timestamp"
    ],
    PERSONALIZATION_CSV: [
        "run_id", "seed", "client_id", "round",
        "local_macro_f1", "mixed_macro_f1",
        "delta_macro_f1", "gate_margin",
        "switch_on", "selected_model",
        "gamma_local_before", "gamma_global_before",
        "gamma_local_after", "gamma_global_after",
        "eps", "eta", "tau", "timestamp"
    ],
    PER_CLASS_CSV: [
        "run_id", "seed", "client_id",
        "class_id", "class_name", "support",
        "precision", "recall", "f1", "timestamp"
    ],
    MANIFEST_CSV: [
        "run_id", "seed", "client_id", "method",
        "architecture", "dataset", "status",
        "rounds_completed", "start_timestamp",
        "end_timestamp", "error_message"
    ],
}

# ============================================================
# CSV HELPERS
# ============================================================

def now_str():
    return datetime.now(timezone.utc).isoformat()


def append_csv(path, row):
    """
    Append without overwriting previous seeds or reruns.

    Each rerun has a unique run_id.
    Requires advisory file locking support on the filesystem.
    """
    path = Path(path)
    fields = CSV_FIELDS[path]
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a+", newline="", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0, os.SEEK_END)
            empty = f.tell() == 0

            writer = csv.DictWriter(
                f,
                fieldnames=fields,
                extrasaction="ignore"
            )

            if empty:
                writer.writeheader()
            else:
                f.seek(0)
                header = next(csv.reader(f), [])
                if header != fields:
                    raise RuntimeError(
                        f"CSV schema mismatch: {path}. "
                        "Back up or migrate existing logs "
                        "before appending."
                    )
                f.seek(0, os.SEEK_END)

            writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def log_manifest(status, rounds_completed, started, error=""):
    append_csv(MANIFEST_CSV, {
        "run_id": RUN_ID,
        "seed": SEED,
        "client_id": CLIENT_ID,
        "method": "PFTL",
        "architecture": "1D-CNN",
        "dataset": str(CSV_PATH),
        "status": status,
        "rounds_completed": rounds_completed,
        "start_timestamp": started,
        "end_timestamp": now_str(),
        "error_message": str(error)[:2000],
    })


# ============================================================
# METRIC HELPERS
# ============================================================

def clip(x, low, high):
    return float(max(low, min(high, x)))


def safe_unpickle_weights(payload):
    try:
        return pickle.loads(payload)
    except Exception:
        return None


def is_valid_shared(weights):
    return (
        isinstance(weights, (list, tuple))
        and len(weights) == 2
        and all(isinstance(w, np.ndarray) for w in weights)
        and all(np.isfinite(w).all() for w in weights)
    )


def predict_probabilities(model, X):
    logits = model.predict(
        X, batch_size=1024, verbose=0
    )
    return tf.nn.softmax(logits, axis=1).numpy()


def evaluate_model(model, X, y, num_classes):
    probs = predict_probabilities(model, X)
    predictions = np.argmax(probs, axis=1)
    labels = list(range(num_classes))

    mp, mr, mf1, _ = precision_recall_fscore_support(
        y, predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    wp, wr, wf1, _ = precision_recall_fscore_support(
        y, predictions,
        labels=labels,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
        "loss": float(
            log_loss(y, probs, labels=labels)
        ),
        "predictions": predictions,
    }


def update_gamma_global(gamma_global, f1_local, f1_mixed):
    delta = float(f1_mixed - f1_local)
    margin = float(delta - EPS)

    step = ETA * np.tanh(
        margin / max(TAU, 1e-8)
    )

    gamma_global = clip(
        gamma_global + step,
        GAMMA_MIN,
        GAMMA_MAX
    )

    gamma_local = 1.0 - gamma_global

    return (
        gamma_local,
        gamma_global,
        delta,
        margin
    )


# ============================================================
# CLIENT 2 CNN - ORIGINAL ARCHITECTURE
# ============================================================

def build_cnn(input_shape, num_classes):
    inp = layers.Input(
        shape=input_shape,
        name="input"
    )

    x = layers.Conv1D(
        32, 3,
        padding="valid",
        activation="relu",
        name="private_conv1"
    )(inp)

    x = layers.BatchNormalization(
        name="private_bn1"
    )(x)

    x = layers.MaxPooling1D(
        2,
        name="private_pool1"
    )(x)

    x = layers.Dropout(
        0.25,
        name="private_dropout1"
    )(x)

    x = layers.Conv1D(
        64, 3,
        padding="valid",
        activation="relu",
        name="private_conv2"
    )(x)

    x = layers.BatchNormalization(
        name="private_bn2"
    )(x)

    x = layers.GlobalAveragePooling1D(
        name="private_global_average_pool"
    )(x)

    x = layers.Dense(
        PRIVATE_DIM,
        activation="relu",
        name="private_dense"
    )(x)

    x = layers.Dense(
        SHARED_DIM,
        activation="relu",
        name="shared_dense"
    )(x)

    out = layers.Dense(
        num_classes,
        activation=None,
        name="y_out"
    )(x)

    model = models.Model(
        inp,
        out,
        name=f"PFTL_{CLIENT_ID}_CNN"
    )

    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=LR,
            clipnorm=1.0
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        ),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="accuracy"
            )
        ]
    )

    return model


# ============================================================
# PFTL CLIENT
# ============================================================

class PFTLClient:

    def __init__(self):
        self.current_round = 0
        self.rounds_completed = 0

        self.gamma_global = GAMMA_GLOBAL_INIT
        self.gamma_local = 1.0 - self.gamma_global

        self.total_upload_bytes = 0
        self.total_download_bytes = 0
        self._accounted_global_rounds = set()
        self.upload_messages = 0
        self.download_messages = 0

        self.accepted_rounds = 0
        self.rejected_rounds = 0

        self.total_training_time = 0.0
        self.total_round_time = 0.0

        self._load_data()

        self.model = build_cnn(
            self.input_shape,
            self.num_classes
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
            ]
        )

        self.stub = myproto_pb2_grpc.AggregatorStub(
            self.channel
        )

        self.model.summary()

        self.wait_for_server()

        # Synchronize only the server round.
        # Do not replace local initialization.
        _, server_round = self.pull_global_shared(
            0, "initial_sync"
        )

        self.current_round = server_round

        if self.current_round != 0:
            raise RuntimeError(
                "Expected a fresh server at round 0. "
                f"Received round {self.current_round}."
            )

    # ========================================================
    # DATA
    # ========================================================

    def _load_data(self):
        fp.load_client(self,CLIENT_ID,OUT_DIR)
        print(CLIENT_ID,"split 42:",len(self.y_train),len(self.y_val),len(self.y_test),"shape:",self.input_shape,flush=True)

    # ========================================================
    # COMMUNICATION
    # ========================================================

    def record_communication(
        self,
        round_id,
        operation,
        request,
        response,
        duration,
        server_round,
        success=True,
        attempt=1
    ):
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

    def pull_global_shared(
        self, round_id, operation="pull_global"
    ):
        req = myproto_pb2.EmptyRequest()

        t0 = time.perf_counter()
        response = None

        try:
            response = self.stub.GetSharedWeights(
                req,
                metadata=[("client_id", CLIENT_ID)],
                timeout=RPC_TIMEOUT_SEC
            )

            duration = time.perf_counter() - t0

            self.record_communication(
                round_id,
                operation,
                req,
                response,
                duration,
                int(response.round),
                True
            )

            weights = safe_unpickle_weights(
                response.weights
            )

            return weights, int(response.round)

        except Exception:
            duration = time.perf_counter() - t0

            self.record_communication(
                round_id,
                operation,
                req,
                response,
                duration,
                self.current_round,
                False
            )

            raise

    def send_shared_update(
        self,
        weights,
        num_samples,
        round_id,
        attempt=1
    ):
        payload = pickle.dumps(
            weights,
            protocol=pickle.HIGHEST_PROTOCOL
        )

        req = myproto_pb2.SharedUpdate(
            weights=payload,
            round=int(self.current_round),
            num_samples=int(num_samples)
        )

        t0 = time.perf_counter()
        ack = None

        try:
            ack = self.stub.SendSharedUpdate(
                req,
                metadata=[("client_id", CLIENT_ID)],
                timeout=RPC_TIMEOUT_SEC
            )

            duration = time.perf_counter() - t0
            ok = bool(getattr(ack, "ok", False))

            self.record_communication(
                round_id,
                "send_update",
                req,
                ack,
                duration,
                self.current_round,
                ok,
                attempt
            )

            return ok

        except Exception:
            duration = time.perf_counter() - t0

            self.record_communication(
                round_id,
                "send_update",
                req,
                ack,
                duration,
                self.current_round,
                False,
                attempt
            )

            raise

    def send_update_retry_once(
        self, weights, num_samples, round_id
    ):
        ok = self.send_shared_update(
            weights, num_samples, round_id, 1
        )

        if ok:
            return True

        _, server_round = self.pull_global_shared(
            round_id, "resync_after_reject"
        )

        if server_round != self.current_round:
            raise RuntimeError(
                "Server round changed after update rejection. "
                "Cannot safely retry the same update."
            )

        return self.send_shared_update(
            weights, num_samples, round_id, 2
        )

    def wait_for_server(self):
        t0 = time.perf_counter()

        while True:
            try:
                self.pull_global_shared(
                    0, "server_reachability"
                )
                return

            except grpc.RpcError:
                if (
                    time.perf_counter() - t0
                    > WAIT_FOR_SERVER_MAX_SEC
                ):
                    raise TimeoutError(
                        "PFTL aggregator not reachable"
                    )

                time.sleep(
                    WAIT_FOR_SERVER_SLEEP_SEC
                )

    def wait_for_server_round(
        self, target_round, round_id
    ):
        t0 = time.perf_counter()

        while True:
            weights, server_round = (
                self.pull_global_shared(
                    round_id, "barrier_poll"
                )
            )

            if server_round >= target_round:
                return (
                    weights,
                    server_round,
                    time.perf_counter() - t0
                )

            if (
                time.perf_counter() - t0
                > BARRIER_TIMEOUT_SEC
            ):
                raise TimeoutError(
                    f"Barrier timeout at round {round_id}. "
                    f"Expected {target_round}, "
                    f"received {server_round}."
                )

            time.sleep(BARRIER_POLL_SEC)

    # ========================================================
    # SHARED LAYER
    # ========================================================

    def get_shared(self):
        return self.model.get_layer(
            "shared_dense"
        ).get_weights()

    def set_shared(self, weights):
        if not is_valid_shared(weights):
            raise ValueError(
                "Invalid shared_dense weights"
            )

        self.model.get_layer(
            "shared_dense"
        ).set_weights(list(weights))

    def blend(self, local_weights, global_weights):
        return [
            self.gamma_local * local
            + self.gamma_global * global_
            for local, global_ in zip(
                local_weights, global_weights
            )
        ]

    # ========================================================
    # TRAINING
    # ========================================================

    def train_one_round(self):
        history = self.model.fit(
            self.X_train,
            self.y_train,
            validation_data=(
                self.X_val,
                self.y_val
            ),
            epochs=EPOCHS_PER_ROUND,
            batch_size=BATCH_SIZE,
            class_weight=self.class_weight,
            verbose=1
        )

        return {
            "train_loss": float(
                history.history["loss"][-1]
            ),
            "train_accuracy": float(
                history.history["accuracy"][-1]
            ),
            "fit_val_loss": float(
                history.history["val_loss"][-1]
            ),
            "fit_val_accuracy": float(
                history.history["val_accuracy"][-1]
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
        round_time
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
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "weighted_precision": metrics["weighted_precision"],
            "weighted_recall": metrics["weighted_recall"],
            "weighted_f1": metrics["weighted_f1"],
            "local_training_time_sec": train_time,
            "mix_time_sec": mix_time,
            "round_total_time_sec": round_time,
            "timestamp": now_str(),
        })

    # ========================================================
    # MAIN FEDERATED LOOP
    # ========================================================

    def run(self):
        start_timestamp = now_str()
        pftl_start = time.perf_counter()

        try:
            for round_id in range(
                1, NUM_ROUNDS + 1
            ):
                round_start = time.perf_counter()

                # Align round counter, preserve local state.
                _, server_round = (
                    self.pull_global_shared(
                        round_id, "round_start_sync"
                    )
                )

                if server_round != self.current_round:
                    raise RuntimeError(
                        f"Round mismatch: local "
                        f"{self.current_round}, "
                        f"server {server_round}"
                    )

                print(
                    f"\n[{CLIENT_ID}] "
                    f"Round {round_id}/{NUM_ROUNDS} "
                    f"| Seed {SEED}"
                )

                # --------------------------------------------
                # Local training
                # --------------------------------------------

                t0 = time.perf_counter()

                training = self.train_one_round()

                train_time = (
                    time.perf_counter() - t0
                )

                self.total_training_time += train_time

                local_weights = self.get_shared()

                local_metrics = evaluate_model(
                    self.model,
                    self.X_val,
                    self.y_val,
                    self.num_classes
                )

                # --------------------------------------------
                # Global shared layer and mixing
                # --------------------------------------------

                t1 = time.perf_counter()

                global_weights, global_round = (
                    self.pull_global_shared(
                        round_id, "global_for_mixing"
                    )
                )

                if global_round != self.current_round:
                    raise RuntimeError(
                        "Server advanced unexpectedly "
                        "during global mixing"
                    )

                if not is_valid_shared(global_weights):
                    global_weights = local_weights

                mixed_weights = self.blend(
                    local_weights,
                    global_weights
                )

                self.set_shared(mixed_weights)

                mix_time = (
                    time.perf_counter() - t1
                )

                mixed_metrics = evaluate_model(
                    self.model,
                    self.X_val,
                    self.y_val,
                    self.num_classes
                )

                # --------------------------------------------
                # Validation safety gate
                # --------------------------------------------

                gamma_local_before = self.gamma_local
                gamma_global_before = self.gamma_global

                local_f1 = local_metrics["macro_f1"]
                mixed_f1 = mixed_metrics["macro_f1"]

                delta_f1 = mixed_f1 - local_f1
                gate_margin = delta_f1 - EPS

                switch_on = int(
                    mixed_f1 >= local_f1 + EPS
                )

                if switch_on:
                    selected_model = "mixed"
                    weights_to_send = mixed_weights
                    self.accepted_rounds += 1
                else:
                    self.set_shared(local_weights)
                    selected_model = "local"
                    weights_to_send = local_weights
                    self.rejected_rounds += 1

                # Adapt gamma AFTER the gate decision.
                if ADAPT_GAMMA:
                    (
                        self.gamma_local,
                        self.gamma_global,
                        delta_f1,
                        gate_margin
                    ) = update_gamma_global(
                        self.gamma_global,
                        local_f1,
                        mixed_f1
                    )

                append_csv(PERSONALIZATION_CSV, {
                    "run_id": RUN_ID,
                    "seed": SEED,
                    "client_id": CLIENT_ID,
                    "round": round_id,
                    "local_macro_f1": local_f1,
                    "mixed_macro_f1": mixed_f1,
                    "delta_macro_f1": delta_f1,
                    "gate_margin": gate_margin,
                    "switch_on": switch_on,
                    "selected_model": selected_model,
                    "gamma_local_before": gamma_local_before,
                    "gamma_global_before": gamma_global_before,
                    "gamma_local_after": self.gamma_local,
                    "gamma_global_after": self.gamma_global,
                    "eps": EPS,
                    "eta": ETA,
                    "tau": TAU,
                    "timestamp": now_str(),
                })

                print(
                    f"Local F1={local_f1:.6f} | "
                    f"Mixed F1={mixed_f1:.6f} | "
                    f"Selected={selected_model} | "
                    f"Gamma global={self.gamma_global:.4f}"
                )

                # --------------------------------------------
                # Send shared update
                # --------------------------------------------

                ok = self.send_update_retry_once(
                    weights_to_send,
                    len(self.X_train),
                    round_id
                )

                if not ok:
                    raise RuntimeError(
                        f"Update rejected in round {round_id}"
                    )

                # --------------------------------------------
                # Strict barrier
                # --------------------------------------------

                target_round = self.current_round + 1

                _, new_round, barrier_wait = (
                    self.wait_for_server_round(
                        target_round,
                        round_id
                    )
                )

                if new_round != target_round:
                    raise RuntimeError(
                        f"Unexpected server round {new_round}; "
                        f"expected {target_round}"
                    )

                self.current_round = new_round

                # Keep the personalized model.
                # Do not install the barrier's global weights.

                round_time = (
                    time.perf_counter() - round_start
                )

                self.total_round_time += round_time

                # LOCAL and MIXED are validation candidates.
                self.log_round(
                    round_id,
                    server_round,
                    "LOCAL",
                    training,
                    local_metrics,
                    train_time,
                    mix_time,
                    round_time
                )

                self.log_round(
                    round_id,
                    server_round,
                    "MIXED",
                    training,
                    mixed_metrics,
                    train_time,
                    mix_time,
                    round_time
                )

                self.rounds_completed += 1

                print(
                    f"Barrier passed: {new_round} | "
                    f"Wait={barrier_wait:.3f}s | "
                    f"Round time={round_time:.3f}s"
                )

            total_pftl_time = (
                time.perf_counter() - pftl_start
            )

            # Held-out test is used only after training.
            self.final_test(total_pftl_time)

            log_manifest(
                "completed",
                self.rounds_completed,
                start_timestamp
            )

        except Exception:
            log_manifest(
                "failed",
                self.rounds_completed,
                start_timestamp,
                traceback.format_exc()
            )
            raise

        finally:
            self.channel.close()

    # ========================================================
    # FINAL TEST
    # ========================================================

    def final_test(self, total_pftl_time):
        print("\n===== CLIENT 2 FINAL TEST =====")

        metrics = evaluate_model(
            self.model,
            self.X_test,
            self.y_test,
            self.num_classes
        )

        predictions = metrics["predictions"]
        labels = list(range(self.num_classes))

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                self.y_test,
                predictions,
                labels=labels,
                average=None,
                zero_division=0
            )
        )

        for class_id, class_name in enumerate(self.class_names):
            append_csv(PER_CLASS_CSV, {
                "run_id": RUN_ID,
                "seed": SEED,
                "client_id": CLIENT_ID,
                "class_id": class_id,
                "class_name": class_name,
                "support": int(support[class_id]),
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1": float(f1[class_id]),
                "timestamp": now_str(),
            })

        total_bytes = (
            self.total_upload_bytes
            + self.total_download_bytes
        )

        append_csv(FINAL_TEST_CSV, {
            "run_id": RUN_ID,
            "seed": SEED,
            "client_id": CLIENT_ID,
            "method": "PFTL",
            "architecture": "1D-CNN",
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
            "total_parameters": self.model.count_params(),
            "test_accuracy": metrics["accuracy"],
            "test_macro_precision": metrics["macro_precision"],
            "test_macro_recall": metrics["macro_recall"],
            "test_macro_f1": metrics["macro_f1"],
            "test_weighted_precision": metrics["weighted_precision"],
            "test_weighted_recall": metrics["weighted_recall"],
            "test_weighted_f1": metrics["weighted_f1"],
            "test_loss": metrics["loss"],
            "total_pftl_time_sec": total_pftl_time,
            "total_local_training_time_sec":
                self.total_training_time,
            "total_round_time_sec": self.total_round_time,
            "total_upload_bytes": self.total_upload_bytes,
            "total_download_bytes": self.total_download_bytes,
            "total_communication_bytes": total_bytes,
            "total_upload_messages": self.upload_messages,
            "total_download_messages": self.download_messages,
            "final_gamma_local": self.gamma_local,
            "final_gamma_global": self.gamma_global,
            "accepted_rounds": self.accepted_rounds,
            "rejected_rounds": self.rejected_rounds,
            "timestamp": now_str(),
        })

        print(f"Seed: {SEED}")
        print(f"Run ID: {RUN_ID}")
        print(f"Accuracy: {metrics['accuracy']:.6f}")
        print(f"Macro-Precision: {metrics['macro_precision']:.6f}")
        print(f"Macro-Recall: {metrics['macro_recall']:.6f}")
        print(f"Macro-F1: {metrics['macro_f1']:.6f}")
        print(f"Weighted-F1: {metrics['weighted_f1']:.6f}")
        print(f"Test loss: {metrics['loss']:.6f}")

        print(
            f"Upload bytes: {self.total_upload_bytes:,}"
        )
        print(
            f"Download bytes: {self.total_download_bytes:,}"
        )
        print(f"Total bytes: {total_bytes:,}")
        print(
            f"Total PFTL time: {total_pftl_time:.3f}s"
        )

        print("\nClassification report:")
        print(classification_report(
            self.y_test,
            predictions,
            labels=labels,
            target_names=self.class_names,
            zero_division=0
        ))

        print("\nConfusion matrix:")
        print(confusion_matrix(
            self.y_test,
            predictions,
            labels=labels
        ))

        print("\nResults directory:", OUT_DIR)
        print("Final test CSV:", FINAL_TEST_CSV)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PFTL EXPERIMENT 3 - CLIENT 2 CNN")
    print("Seed:", SEED)
    print("Run ID:", RUN_ID)
    print("Server:", SERVER_ADDRESS)
    print("=" * 60)

    PFTLClient().run()
