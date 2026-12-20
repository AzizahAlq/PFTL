
#!/usr/bin/env python3.10

"""
PFTL Experiment 3 - Client 9 (MLP)

Architecture:
    Input
    -> Dense(64, relu)
    -> BatchNormalization
    -> Dropout(0.25)
    -> Dense(32, relu)
    -> Private Adapter(8)
    -> Shared Dense(8)
    -> Output(10 logits)

Only shared_dense is federated.

Experiment:
    30 independent seeds
    50 communication rounds
    1 local epoch per round
    70/15/15 stratified split
    Adaptive gamma
    Validation macro-F1 safety gate
    Strict synchronous barrier

Run one seed per process.
All participating clients and the aggregator must use
the same seed and a fresh server state.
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

SEED_INDEX = int(os.environ.get("SEED_INDEX", "0"))

if not 0 <= SEED_INDEX < len(SEEDS):
    raise ValueError("SEED_INDEX must be between 0 and 29")

SEED = int(os.getenv('SEED','32'))

if SEED not in SEEDS:
    raise ValueError(
        f"Seed {SEED} is not in the experiment seed list"
    )

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import grpc
import tensorflow as tf

from tensorflow.keras import layers, models, optimizers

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

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

# Generated protobuf modules
sys.path.insert(
    0,
    str(Path(__file__).resolve().parent)
)

import myproto_pb2
import myproto_pb2_grpc

# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

CLIENT_ID = 'client9'
METHOD = "PFTL"
ARCHITECTURE = "MLP"

SERVER_ADDRESS = os.getenv('SERVER_ADDRESS','127.0.0.1:50051')

NUM_ROUNDS = int(os.getenv('NUM_ROUNDS','50'))

EPOCHS_PER_ROUND = 1
BATCH_SIZE = 128
LR = 1e-3

PRIVATE_DIM = 8
SHARED_DIM = 8

# ============================================================
# 3. DATASET
# ============================================================

CSV_PATH = fp.dataset_path('client9')

LABEL_COL = 'Attack'

CLASS_NAMES = fp.CLASSES

CLASS_TO_ID = {name:i for i,name in enumerate(fp.CLASSES)}

TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.15 / 0.85

# ============================================================
# 4. PERSONALIZATION
# ============================================================

ADAPT_GAMMA = True

EPS = float(
    os.environ.get("EPS", "0.001")
)

GAMMA_GLOBAL_INIT = 0.50

ETA = 0.05
TAU = 0.05

GAMMA_MIN = 0.10
GAMMA_MAX = 0.90

# ============================================================
# 5. COMMUNICATION SETTINGS
# ============================================================

MAX_GRPC_MSG = 50 * 1024 * 1024

RPC_TIMEOUT_SEC = 120

WAIT_FOR_SERVER_MAX_SEC = 600
WAIT_FOR_SERVER_SLEEP_SEC = 2.0

BARRIER_TIMEOUT_SEC = 900
BARRIER_POLL_SEC = 1.0

# ============================================================
# 6. OUTPUT PATHS
# ============================================================

ROOT_DIR = fp.EXP / 'PFTL_exp3'

OUT_DIR = fp.output_dir('PFTL','client9')
OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FINAL_CSV = OUT_DIR / "final_test_all_seeds.csv"
ROUND_CSV = OUT_DIR / "round_metrics_all_seeds.csv"
COMM_CSV = OUT_DIR / "communication_all_seeds.csv"
PERSONAL_CSV = OUT_DIR / "personalization_all_seeds.csv"
CLASS_CSV = OUT_DIR / "per_class_all_seeds.csv"
MANIFEST_CSV = OUT_DIR / "run_manifest.csv"

RUN_ID = (
    f"{CLIENT_ID}_seed{SEED}_{uuid.uuid4().hex}"
)

# ============================================================
# 7. CSV SCHEMAS
# ============================================================

SCHEMAS = {

    FINAL_CSV: [
        "run_id",
        "seed",
        "client_id",
        "method",
        "architecture",
        "dataset",
        "rounds",
        "epochs_per_round",
        "batch_size",
        "learning_rate",
        "private_dim",
        "shared_dim",
        "num_classes",
        "num_features",
        "train_samples",
        "val_samples",
        "test_samples",
        "total_parameters",
        "test_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
        "test_weighted_precision",
        "test_weighted_recall",
        "test_weighted_f1",
        "test_loss",
        "total_pftl_time_sec",
        "total_local_training_time_sec",
        "total_round_time_sec",
        "total_upload_bytes",
        "total_download_bytes",
        "total_communication_bytes",
        "total_upload_messages",
        "total_download_messages",
        "final_gamma_local",
        "final_gamma_global",
        "accepted_rounds",
        "rejected_rounds",
        "timestamp",
    ],

    ROUND_CSV: [
        "run_id",
        "seed",
        "client_id",
        "round",
        "server_round",
        "stage",
        "train_loss",
        "train_accuracy",
        "fit_val_loss",
        "fit_val_accuracy",
        "validation_loss",
        "validation_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "local_training_time_sec",
        "mix_time_sec",
        "round_total_time_sec",
        "timestamp",
    ],

    COMM_CSV: [
        "run_id",
        "seed",
        "client_id",
        "round",
        "operation",
        "attempt",
        "request_bytes",
        "response_bytes",
        "upload_bytes",
        "download_bytes",
        "total_bytes",
        "duration_sec",
        "server_round",
        "success",
        "timestamp",
    ],

    PERSONAL_CSV: [
        "run_id",
        "seed",
        "client_id",
        "round",
        "local_macro_f1",
        "mixed_macro_f1",
        "delta_macro_f1",
        "gate_margin",
        "switch_on",
        "selected_model",
        "gamma_local_before",
        "gamma_global_before",
        "gamma_local_after",
        "gamma_global_after",
        "eps",
        "eta",
        "tau",
        "timestamp",
    ],

    CLASS_CSV: [
        "run_id",
        "seed",
        "client_id",
        "class_id",
        "class_name",
        "support",
        "precision",
        "recall",
        "f1",
        "timestamp",
    ],

    MANIFEST_CSV: [
        "run_id",
        "seed",
        "client_id",
        "method",
        "architecture",
        "dataset",
        "status",
        "rounds_completed",
        "start_timestamp",
        "end_timestamp",
        "error_message",
    ],
}


# ============================================================
# 8. CSV UTILITIES
# ============================================================

def now_str():
    return datetime.now(
        timezone.utc
    ).isoformat()


def append_csv(path, row):
    """
    Thread/process-safe CSV append on Unix/Linux
    using fcntl advisory file locks.

    Existing CSV headers are checked before writing.
    """

    fields = SCHEMAS[path]

    with open(
        path,
        "a+",
        newline="",
        encoding="utf-8"
    ) as f:

        fcntl.flock(
            f.fileno(),
            fcntl.LOCK_EX
        )

        try:

            f.seek(0, os.SEEK_END)

            empty = f.tell() == 0

            if not empty:

                f.seek(0)

                existing_header = next(
                    csv.reader(f),
                    []
                )

                if existing_header != fields:
                    raise RuntimeError(
                        f"CSV schema mismatch: {path}. "
                        "Use a new output directory."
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

            fcntl.flock(
                f.fileno(),
                fcntl.LOCK_UN
            )


def log_manifest(
    status,
    completed,
    started,
    error=""
):

    append_csv(MANIFEST_CSV, {
        "run_id": RUN_ID,
        "seed": SEED,
        "client_id": CLIENT_ID,
        "method": METHOD,
        "architecture": ARCHITECTURE,
        "dataset": str(CSV_PATH),
        "status": status,
        "rounds_completed": completed,
        "start_timestamp": started,
        "end_timestamp": now_str(),
        "error_message": str(error)[:2000],
    })


# ============================================================
# 9. EVALUATION
# ============================================================

def evaluate(
    model,
    X,
    y,
    num_classes
):

    logits = model.predict(
        X,
        batch_size=1024,
        verbose=0
    )

    probs = tf.nn.softmax(
        logits,
        axis=1
    ).numpy()

    predictions = np.argmax(
        probs,
        axis=1
    )

    labels = list(
        range(num_classes)
    )

    mp, mr, mf1, _ = (
        precision_recall_fscore_support(
            y,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0,
        )
    )

    wp, wr, wf1, _ = (
        precision_recall_fscore_support(
            y,
            predictions,
            labels=labels,
            average="weighted",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(
            accuracy_score(
                y,
                predictions
            )
        ),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
        "loss": float(
            log_loss(
                y,
                probs,
                labels=labels
            )
        ),
        "predictions": predictions,
    }


# ============================================================
# 10. ORIGINAL CLIENT 9 MLP ARCHITECTURE
# ============================================================

def build_mlp(
    input_shape,
    num_classes
):

    inp = layers.Input(
        shape=input_shape,
        name="input"
    )

    x = layers.Dense(
        64,
        activation="relu",
        name="private_mlp_dense1"
    )(inp)

    x = layers.BatchNormalization(
        name="private_mlp_bn1"
    )(x)

    x = layers.Dropout(
        0.25,
        name="private_mlp_dropout1"
    )(x)

    x = layers.Dense(
        32,
        activation="relu",
        name="private_mlp_dense2"
    )(x)

    x = layers.Dense(
        PRIVATE_DIM,
        activation="relu",
        name="private_adapter"
    )(x)

    # Only this layer is federated.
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
        name="PFTL_client9_MLP"
    )

    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=LR,
            clipnorm=1.0
        ),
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
        ]
    )

    return model


# ============================================================
# 11. PFTL CLIENT 9
# ============================================================

class PFTLClient9:

    def __init__(self):

        self.current_round = 0
        self.rounds_completed = 0

        self.gamma_global = (
            GAMMA_GLOBAL_INIT
        )

        self.gamma_local = (
            1.0 - self.gamma_global
        )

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

        self.model = build_mlp(
            self.input_shape,
            self.num_classes
        )

        print(
            "\n===== CLIENT 9 MODEL ====="
        )

        self.model.summary()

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

        self.stub = (
            myproto_pb2_grpc.AggregatorStub(
                self.channel
            )
        )

        self.wait_for_server()

        _, server_round = (
            self.pull_global(
                0,
                "initial_sync"
            )
        )

        if server_round != 0:
            raise RuntimeError(
                "Aggregator must start at round 0. "
                f"Received round {server_round}. "
                "Restart the aggregator for this seed."
            )

        self.current_round = 0

        print(
            f"[{CLIENT_ID}] Initial sync OK. "
            "Local initialization preserved."
        )

    # ========================================================
    # 12. DATA
    # ========================================================

    def load_data(self):
        fp.load_client(self,CLIENT_ID,OUT_DIR)
        print(CLIENT_ID,"split 42:",len(self.y_train),len(self.y_val),len(self.y_test),"shape:",self.input_shape,flush=True)

    # ========================================================
    # 13. SHARED LAYER
    # ========================================================

    def get_shared(self):

        return self.model.get_layer(
            "shared_dense"
        ).get_weights()

    def validate_shared(
        self,
        weights
    ):

        expected = self.get_shared()

        if not isinstance(
            weights,
            (list, tuple)
        ):
            raise ValueError(
                "Invalid shared weight container"
            )

        if len(weights) != 2:
            raise ValueError(
                "Shared weights must contain "
                "[kernel, bias]"
            )

        for received, reference in zip(
            weights,
            expected
        ):

            arr = np.asarray(
                received
            )

            if arr.shape != reference.shape:
                raise ValueError(
                    "Shared layer shape mismatch. "
                    f"Received={arr.shape}, "
                    f"Expected={reference.shape}"
                )

            if not np.isfinite(
                arr
            ).all():
                raise ValueError(
                    "Shared weights contain NaN/Inf"
                )

    def set_shared(
        self,
        weights
    ):

        self.validate_shared(
            weights
        )

        self.model.get_layer(
            "shared_dense"
        ).set_weights(
            list(weights)
        )

    def blend(
        self,
        local_weights,
        global_weights
    ):

        return [
            self.gamma_local * local
            + self.gamma_global * global_
            for local, global_ in zip(
                local_weights,
                global_weights
            )
        ]

    # ========================================================
    # 14. COMMUNICATION LOGGING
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
            "total_bytes":
                upload_bytes + download_bytes,
            "duration_sec": duration,
            "server_round": server_round,
            "success": int(success),
            "timestamp": now_str(),
        })

    # ========================================================
    # 15. PULL GLOBAL WEIGHTS
    # ========================================================

    def pull_global(
        self,
        round_id,
        operation="pull_global"
    ):

        request = (
            myproto_pb2.EmptyRequest()
        )

        response = None
        start = time.perf_counter()

        try:

            response = (
                self.stub.GetSharedWeights(
                    request,
                    metadata=[
                        ("client_id", CLIENT_ID)
                    ],
                    timeout=RPC_TIMEOUT_SEC
                )
            )

            server_round = int(
                response.round
            )

            weights = (
                pickle.loads(
                    response.weights
                )
                if response.weights
                else None
            )

            self.log_communication(
                round_id,
                operation,
                request,
                response,
                time.perf_counter() - start,
                server_round,
                True
            )

            return weights, server_round

        except Exception:

            self.log_communication(
                round_id,
                operation,
                request,
                response,
                time.perf_counter() - start,
                self.current_round,
                False
            )

            raise

    # ========================================================
    # 16. SERVER REACHABILITY
    # ========================================================

    def wait_for_server(self):

        start = time.perf_counter()

        print(
            f"[{CLIENT_ID}] Waiting for "
            f"aggregator at {SERVER_ADDRESS}"
        )

        while True:

            try:

                self.pull_global(
                    0,
                    "server_reachability"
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

    # ========================================================
    # 17. SEND UPDATE
    # ========================================================

    def send_update(
        self,
        weights,
        round_id,
        attempt=1
    ):

        self.validate_shared(
            weights
        )

        payload = pickle.dumps(
            weights,
            protocol=pickle.HIGHEST_PROTOCOL
        )

        request = (
            myproto_pb2.SharedUpdate(
                weights=payload,
                round=int(
                    self.current_round
                ),
                num_samples=int(
                    len(self.X_train)
                )
            )
        )

        response = None
        start = time.perf_counter()

        try:

            response = (
                self.stub.SendSharedUpdate(
                    request,
                    metadata=[
                        ("client_id", CLIENT_ID)
                    ],
                    timeout=RPC_TIMEOUT_SEC
                )
            )

            ok = bool(
                getattr(
                    response,
                    "ok",
                    False
                )
            )

            self.log_communication(
                round_id,
                "send_update",
                request,
                response,
                time.perf_counter() - start,
                self.current_round,
                ok,
                attempt
            )

            return ok

        except Exception:

            self.log_communication(
                round_id,
                "send_update",
                request,
                response,
                time.perf_counter() - start,
                self.current_round,
                False,
                attempt
            )

            raise

    # ========================================================
    # 18. SAFE RETRY
    # ========================================================

    def send_update_retry_once(
        self,
        weights,
        round_id
    ):

        ok = self.send_update(
            weights,
            round_id,
            attempt=1
        )

        if ok:
            return True

        _, server_round = (
            self.pull_global(
                round_id,
                "resync_after_reject"
            )
        )

        if (
            server_round
            != self.current_round
        ):
            raise RuntimeError(
                "Server round changed after "
                "update rejection. "
                "Unsafe to retry."
            )

        return self.send_update(
            weights,
            round_id,
            attempt=2
        )

    # ========================================================
    # 19. STRICT BARRIER
    # ========================================================

    def wait_for_server_round(
        self,
        target_round,
        round_id
    ):

        start = time.perf_counter()

        while True:

            _, server_round = (
                self.pull_global(
                    round_id,
                    "barrier_poll"
                )
            )

            if (
                server_round
                == target_round
            ):
                return (
                    time.perf_counter()
                    - start
                )

            if (
                server_round
                > target_round
            ):
                raise RuntimeError(
                    f"Server skipped round "
                    f"{target_round}. "
                    f"Current={server_round}"
                )

            if (
                time.perf_counter() - start
                > BARRIER_TIMEOUT_SEC
            ):
                raise TimeoutError(
                    f"Barrier timeout. "
                    f"Expected={target_round}, "
                    f"Current={server_round}"
                )

            time.sleep(
                BARRIER_POLL_SEC
            )

    # ========================================================
    # 20. LOCAL TRAINING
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
        ).history

        return {
            "train_loss": float(
                history["loss"][-1]
            ),
            "train_accuracy": float(
                history["accuracy"][-1]
            ),
            "fit_val_loss": float(
                history["val_loss"][-1]
            ),
            "fit_val_accuracy": float(
                history["val_accuracy"][-1]
            ),
        }

    # ========================================================
    # 21. ROUND METRICS
    # ========================================================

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
            "validation_loss":
                metrics["loss"],
            "validation_accuracy":
                metrics["accuracy"],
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
            "timestamp":
                now_str(),
        })

    # ========================================================
    # 22. MAIN TRAINING LOOP
    # ========================================================

    def run(self):

        started = now_str()
        start = time.perf_counter()

        try:

            for round_id in range(
                1,
                NUM_ROUNDS + 1
            ):

                round_start = (
                    time.perf_counter()
                )

                # Verify exact synchronization.
                _, server_round = (
                    self.pull_global(
                        round_id,
                        "round_start_sync"
                    )
                )

                if (
                    server_round
                    != self.current_round
                ):
                    raise RuntimeError(
                        "Server/client round mismatch. "
                        f"Client={self.current_round}, "
                        f"Server={server_round}"
                    )

                print(
                    f"\n[{CLIENT_ID}] "
                    f"Round {round_id}/{NUM_ROUNDS} "
                    f"Seed={SEED}"
                )

                # ------------------------------------
                # A. LOCAL TRAINING
                # ------------------------------------

                train_start = (
                    time.perf_counter()
                )

                training = (
                    self.train_one_round()
                )

                train_time = (
                    time.perf_counter()
                    - train_start
                )

                self.total_training_time += (
                    train_time
                )

                local_weights = (
                    self.get_shared()
                )

                local_metrics = evaluate(
                    self.model,
                    self.X_val,
                    self.y_val,
                    self.num_classes
                )

                # ------------------------------------
                # B. GLOBAL CANDIDATE
                # ------------------------------------

                mix_start = (
                    time.perf_counter()
                )

                global_weights, global_round = (
                    self.pull_global(
                        round_id,
                        "global_for_mixing"
                    )
                )

                if (
                    global_round
                    != self.current_round
                ):
                    raise RuntimeError(
                        "Server advanced unexpectedly "
                        "during candidate evaluation"
                    )

                if global_weights is None:
                    global_weights = (
                        local_weights
                    )

                self.validate_shared(
                    global_weights
                )

                mixed_weights = (
                    self.blend(
                        local_weights,
                        global_weights
                    )
                )

                self.set_shared(
                    mixed_weights
                )

                mixed_metrics = evaluate(
                    self.model,
                    self.X_val,
                    self.y_val,
                    self.num_classes
                )

                mix_time = (
                    time.perf_counter()
                    - mix_start
                )

                # ------------------------------------
                # C. SAFETY GATE
                # ------------------------------------

                local_f1 = (
                    local_metrics["macro_f1"]
                )

                mixed_f1 = (
                    mixed_metrics["macro_f1"]
                )

                delta = (
                    mixed_f1 - local_f1
                )

                gate_margin = (
                    delta - EPS
                )

                gamma_local_before = (
                    self.gamma_local
                )

                gamma_global_before = (
                    self.gamma_global
                )

                accepted = (
                    gate_margin >= 0.0
                )

                if accepted:

                    selected = "mixed"
                    weights_to_send = (
                        mixed_weights
                    )

                    self.accepted_rounds += 1

                else:

                    self.set_shared(
                        local_weights
                    )

                    selected = "local"
                    weights_to_send = (
                        local_weights
                    )

                    self.rejected_rounds += 1

                # ------------------------------------
                # D. ADAPT GAMMA
                # ------------------------------------

                if ADAPT_GAMMA:

                    step = ETA * np.tanh(
                        gate_margin
                        / max(TAU, 1e-8)
                    )

                    self.gamma_global = (
                        float(
                            np.clip(
                                self.gamma_global + step,
                                GAMMA_MIN,
                                GAMMA_MAX
                            )
                        )
                    )

                    self.gamma_local = (
                        1.0 - self.gamma_global
                    )

                append_csv(
                    PERSONAL_CSV,
                    {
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
                    }
                )

                print(
                    f"[{CLIENT_ID}] "
                    f"LOCAL F1={local_f1:.6f} | "
                    f"MIXED F1={mixed_f1:.6f} | "
                    f"Selected={selected} | "
                    f"Gamma={self.gamma_global:.4f}"
                )

                # ------------------------------------
                # E. SEND SHARED WEIGHTS
                # ------------------------------------

                ok = (
                    self.send_update_retry_once(
                        weights_to_send,
                        round_id
                    )
                )

                if not ok:
                    raise RuntimeError(
                        f"Update rejected at "
                        f"round {round_id}"
                    )

                # ------------------------------------
                # F. STRICT BARRIER
                # ------------------------------------

                waited = (
                    self.wait_for_server_round(
                        self.current_round + 1,
                        round_id
                    )
                )

                self.current_round += 1

                # Keep personalized weights.
                # Do not overwrite with global.

                round_time = (
                    time.perf_counter()
                    - round_start
                )

                self.total_round_time += (
                    round_time
                )

                # ------------------------------------
                # G. LOG LOCAL AND MIXED
                # ------------------------------------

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
                    f"[{CLIENT_ID}] "
                    f"Barrier passed. "
                    f"Server round={self.current_round}. "
                    f"Wait={waited:.2f}s"
                )

            # ========================================
            # FINAL TEST
            # ========================================

            total_time = (
                time.perf_counter()
                - start
            )

            self.final_test(
                total_time
            )

            log_manifest(
                "completed",
                self.rounds_completed,
                started
            )

        except Exception:

            log_manifest(
                "failed",
                self.rounds_completed,
                started,
                traceback.format_exc()
            )

            raise

        finally:

            self.channel.close()

    # ========================================================
    # 23. FINAL TEST
    # ========================================================

    def final_test(
        self,
        total_time
    ):

        metrics = evaluate(
            self.model,
            self.X_test,
            self.y_test,
            self.num_classes
        )

        predictions = (
            metrics["predictions"]
        )

        labels = list(
            range(self.num_classes)
        )

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                self.y_test,
                predictions,
                labels=labels,
                average=None,
                zero_division=0
            )
        )

        # ------------------------------------
        # PER-CLASS METRICS
        # ------------------------------------

        for i, class_name in enumerate(
            CLASS_NAMES
        ):

            append_csv(CLASS_CSV, {
                "run_id": RUN_ID,
                "seed": SEED,
                "client_id": CLIENT_ID,
                "class_id": i,
                "class_name": class_name,
                "support": int(
                    support[i]
                ),
                "precision": float(
                    precision[i]
                ),
                "recall": float(
                    recall[i]
                ),
                "f1": float(
                    f1[i]
                ),
                "timestamp": now_str(),
            })

        total_bytes = (
            self.total_upload_bytes
            + self.total_download_bytes
        )

        # ------------------------------------
        # FINAL METRICS
        # ------------------------------------

        append_csv(FINAL_CSV, {
            "run_id": RUN_ID,
            "seed": SEED,
            "client_id": CLIENT_ID,
            "method": METHOD,
            "architecture": ARCHITECTURE,
            "dataset": str(CSV_PATH),
            "rounds": NUM_ROUNDS,
            "epochs_per_round":
                EPOCHS_PER_ROUND,
            "batch_size": BATCH_SIZE,
            "learning_rate": LR,
            "private_dim": PRIVATE_DIM,
            "shared_dim": SHARED_DIM,
            "num_classes":
                self.num_classes,
            "num_features":
                self.input_shape[0],
            "train_samples":
                len(self.X_train),
            "val_samples":
                len(self.X_val),
            "test_samples":
                len(self.X_test),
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
                total_time,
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

        print(
            "\n===== CLIENT 9 FINAL TEST ====="
        )

        print("Seed:", SEED)
        print("Run ID:", RUN_ID)

        for key in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1",
            "loss",
        ]:

            print(
                f"{key}: "
                f"{metrics[key]:.6f}"
            )

        print(
            "\nClassification report:"
        )

        print(
            classification_report(
                self.y_test,
                predictions,
                labels=labels,
                target_names=CLASS_NAMES,
                zero_division=0
            )
        )

        print(
            "\nConfusion matrix:"
        )

        print(
            confusion_matrix(
                self.y_test,
                predictions,
                labels=labels
            )
        )

        print(
            "\nSaved results to:"
        )

        print(OUT_DIR)


# ============================================================
# 24. MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("PFTL EXPERIMENT 3 - CLIENT 9")
    print("Architecture: MLP")
    print("Seed:", SEED)
    print("Rounds:", NUM_ROUNDS)
    print("Server:", SERVER_ADDRESS)
    print("Dataset:", CSV_PATH)
    print("EPS:", EPS)
    print("Output:", OUT_DIR)
    print("=" * 60)

    PFTLClient9().run()
