import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
#!/usr/bin/env python3.10

# ============================================================

# FedProto - Client 1 (MLP)

# Shared-BENIGN / Disjoint Attack-Label Experiment

#

# Client 1:

#   BENIGN   -> global semantic ID 0

#   DDoS     -> global semantic ID 2

#   PortScan -> global semantic ID 8

#

# Architecture matched to Standalone/PFTL:

#

# Dense(64, ReLU)

# -> BatchNormalization

# -> Dropout(0.25)

# -> Dense(32, ReLU)

# -> private_adapter Dense(8, ReLU)

# -> representation Dense(8, ReLU)

# -> Dense(3), logits

#

# FedProto:

#   - Model parameters are NEVER exchanged.

#   - Only class prototypes are exchanged.

#   - Prototype dimension = 8.

#   - Local classifier IDs remain 0,1,2.

#   - Prototype dictionary keys use GLOBAL semantic IDs.

#

# Fixed computational budget:

#   30 rounds x 1 local epoch = 30 local epochs

#   Batch size = 128

#   LR = 1e-3

#

# IMPORTANT:

#   For this disjoint-attack experiment, only BENIGN has

#   semantic overlap across all clients.

# ============================================================

import os

import time

import json

import pickle

import random

from datetime import datetime

import numpy as np

import pandas as pd

import tensorflow as tf
import grpc

import myproto_pb2
import myproto_pb2_grpc

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (

    accuracy_score,

    precision_recall_fscore_support,

    confusion_matrix,

)

# ============================================================

# 1. CONFIGURATION

# ============================================================

CLIENT_ID = "client1"

METHOD = "FedProto"

ARCHITECTURE = "MLP"

SERVER_ADDRESS = os.environ.get("SERVER_ADDRESS", "localhost:50052")
MAX_GRPC_MSG = 50 * 1024 * 1024
RPC_TIMEOUT_SEC = 30.0
POLL_INTERVAL_SEC = 0.25

SEED = int(os.environ.get("SEED", "123"))
SPLIT_SEED = fp.SPLIT_SEED

DATA_PATH = str(fp.dataset_path(CLIENT_ID))

BASE_DIR = os.environ.get("EXP4_OUTPUT_ROOT", str(fp.OUTPUT))

OUT_DIR = os.environ.get("OUT_DIR", str(fp.OUTPUT/"direct"/METHOD/CLIENT_ID))

SEED_DIR = os.path.join(

    OUT_DIR,

    f"seed_{SEED}",

)

os.makedirs(SEED_DIR, exist_ok=True)

# ============================================================

# 2. TRAINING CONFIGURATION

# ============================================================

NUM_ROUNDS = int(os.environ.get("NUM_ROUNDS", "50"))

LOCAL_EPOCHS = 1

BATCH_SIZE = 128

LEARNING_RATE = 1e-3

PRIVATE_ADAPTER_DIM = 8

PROTOTYPE_DIM = 8

# FedProto prototype regularization coefficient.
# Keep fixed across all clients/seeds for the main experiment.

PROTO_LAMBDA = 1.0

# ============================================================

# 3. LABELS

# ============================================================

CLASS_NAMES = [

    "BENIGN",

    "DDoS",

    "PortScan",

]

NUM_CLASSES = len(CLASS_NAMES)

# ------------------------------------------------------------

# LOCAL classifier IDs.

# These are used ONLY by Client 1's private classifier.

# ------------------------------------------------------------

LABEL_TO_LOCAL = {

    "BENIGN": 0,

    "DDoS": 1,

    "PortScan": 2,

}

LOCAL_TO_LABEL = {

    value: key

    for key, value in LABEL_TO_LOCAL.items()

}

# ------------------------------------------------------------

# GLOBAL semantic prototype IDs.

#

# CRITICAL:

# FedProto aggregation MUST use these IDs.

# ------------------------------------------------------------

LABEL_TO_GLOBAL = fp.global_mapping(CLIENT_ID)

LOCAL_TO_GLOBAL = {

    LABEL_TO_LOCAL[label]: global_id

    for label, global_id in LABEL_TO_GLOBAL.items()

}

GLOBAL_TO_LABEL = {

    global_id: label

    for label, global_id in LABEL_TO_GLOBAL.items()

}

# ============================================================

# 4. REPRODUCIBILITY

# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

os.environ["TF_DETERMINISTIC_OPS"] = "1"

random.seed(SEED)

np.random.seed(SEED)

tf.random.set_seed(SEED)

try:

    tf.config.experimental.enable_op_determinism()

except Exception:

    pass

# ============================================================

# 5. OUTPUT FILES

# ============================================================

ROUND_METRICS_CSV = os.path.join(

    SEED_DIR,

    "round_metrics.csv",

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

LOCAL_PROTOTYPES_PKL = os.path.join(

    SEED_DIR,

    "final_local_prototypes.pkl",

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

# 6. LOAD DATA

# ============================================================

print("=" * 80)

print("FedProto Client 1 - MLP")

print("=" * 80)

print(f"Seed          : {SEED}")

print(f"Dataset       : {DATA_PATH}")

print(f"Output        : {SEED_DIR}")

print(f"Classes       : {CLASS_NAMES}")

print(f"Rounds        : {NUM_ROUNDS}")

print(f"Local epochs  : {LOCAL_EPOCHS}")

print(f"Batch size    : {BATCH_SIZE}")

print(f"Learning rate : {LEARNING_RATE}")

print(f"Proto lambda  : {PROTO_LAMBDA}")

X_train,X_val,X_test,y_train,y_val,y_test,scaler=fp.load_data(CLIENT_ID,SEED_DIR)
INPUT_FEATURES=X_train.shape[1]
label_to_local=fp.local_mapping(CLIENT_ID)
local_to_label={v:k for k,v in label_to_local.items()}
LABEL_TO_LOCAL=label_to_local
LOCAL_TO_LABEL=local_to_label
LABEL_TO_GLOBAL=fp.global_mapping(CLIENT_ID)
LOCAL_TO_GLOBAL={label_to_local[k]:v for k,v in LABEL_TO_GLOBAL.items()}
GLOBAL_TO_LABEL={v:k for k,v in LABEL_TO_GLOBAL.items()}

def print_distribution(

    name,

    labels,

):

    counts = (

        pd.Series(labels)

        .value_counts()

        .sort_index()

    )

    print(f"\n{name} distribution:")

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

# ============================================================

# 16. BUILD CLIENT 1 MLP

#

# IMPORTANT:

# representation = 8-dimensional vector used for prototypes.

# ============================================================

tf.keras.backend.clear_session()

inputs = tf.keras.Input(

    shape=(INPUT_FEATURES,),

    name="input",

)

# ------------------------------------------------------------

# Private feature extractor

# ------------------------------------------------------------

x = tf.keras.layers.Dense(

    64,

    activation="relu",

    name="private_dense_64",

)(inputs)

x = tf.keras.layers.BatchNormalization(

    name="private_bn",

)(x)

x = tf.keras.layers.Dropout(

    0.25,

    name="private_dropout",

)(x)

x = tf.keras.layers.Dense(

    32,

    activation="relu",

    name="private_dense_32",

)(x)

# ------------------------------------------------------------

# Private adapter

# ------------------------------------------------------------

x = tf.keras.layers.Dense(

    PRIVATE_ADAPTER_DIM,

    activation="relu",

    name="private_adapter",

)(x)

# ------------------------------------------------------------

# Prototype representation

#

# Same dimensional position as Standalone local_interface

# and PFTL shared_dense.

# ------------------------------------------------------------

representation = tf.keras.layers.Dense(

    PROTOTYPE_DIM,

    activation="relu",

    name="prototype_representation",

)(x)

# ------------------------------------------------------------

# Private classifier

# ------------------------------------------------------------

logits = tf.keras.layers.Dense(

    NUM_CLASSES,

    activation=None,

    name="clf",

)(representation)

model = tf.keras.Model(

    inputs=inputs,

    outputs=[

        logits,

        representation,

    ],

    name="fedproto_client1_mlp",

)

# Separate representation extractor for prototype computation.

representation_model = tf.keras.Model(

    inputs=model.input,

    outputs=model.get_layer(

        "prototype_representation"

    ).output,

    name="client1_representation_model",

)

optimizer = tf.keras.optimizers.Adam(

    learning_rate=LEARNING_RATE,

    clipnorm=1.0,

)

classification_loss_fn = (

    tf.keras.losses

    .SparseCategoricalCrossentropy(

        from_logits=True,

        reduction="none",

    )

)

TOTAL_PARAMETERS = model.count_params()

print("\nModel:")

model.summary()

print(

    f"\nTotal parameters: "

    f"{TOTAL_PARAMETERS:,}"

)

# ============================================================

# 17. METRICS

# ============================================================

def calculate_metrics(

    y_true,

    logits_array,

):

    y_pred = np.argmax(

        logits_array,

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

# 18. GLOBAL PROTOTYPE STORAGE

#

# This dictionary represents the prototypes received from

# the server at the beginning of each round.

#

# Keys = GLOBAL semantic IDs.

# ============================================================

global_prototypes = {}

# ============================================================
# 19. SERVER COMMUNICATION
# ============================================================

channel = grpc.insecure_channel(
    SERVER_ADDRESS,
    options=[
        ("grpc.max_send_message_length", MAX_GRPC_MSG),
        ("grpc.max_receive_message_length", MAX_GRPC_MSG),
    ],
)

stub = myproto_pb2_grpc.AggregatorStub(channel)

CLIENT_METADATA = (
    ("client_id", CLIENT_ID),
)


def _decode_server_prototypes(response):
    """Decode the corrected server's pickled prototype payload."""

    try:
        obj = pickle.loads(response.weights)
    except Exception as exc:
        raise RuntimeError(
            f"Could not decode server payload: {exc}"
        ) from exc

    if not isinstance(obj, dict):
        raise RuntimeError(
            "Server payload must be a dictionary."
        )

    server_round = int(
        obj.get("round", response.round)
    )

    proto_dim = int(
        obj.get("proto_dim", PROTOTYPE_DIM)
    )

    if proto_dim != PROTOTYPE_DIM:
        raise RuntimeError(
            f"Server proto_dim={proto_dim}; "
            f"expected {PROTOTYPE_DIM}."
        )

    raw = obj.get("prototypes", {})

    if not isinstance(raw, dict):
        raise RuntimeError(
            "Server 'prototypes' must be a dictionary."
        )

    decoded = {}

    for raw_global_id, entry in raw.items():

        global_id = int(raw_global_id)

        if isinstance(entry, dict):
            if "prototype" not in entry:
                raise RuntimeError(
                    f"Server class {global_id} has no prototype."
                )
            proto = entry["prototype"]
        else:
            proto = entry

        proto = np.asarray(
            proto,
            dtype=np.float32,
        ).reshape(-1)

        if proto.shape != (PROTOTYPE_DIM,):
            raise RuntimeError(
                f"Server prototype {global_id} has shape "
                f"{proto.shape}; expected ({PROTOTYPE_DIM},)."
            )

        if not np.all(np.isfinite(proto)):
            raise RuntimeError(
                f"Server prototype {global_id} contains NaN/Inf."
            )

        decoded[global_id] = proto

    return server_round, decoded


def get_global_prototypes_from_server(expected_server_round):
    """
    Strict-barrier pull.

    Round 0 returns no global prototypes.
    For later rounds, wait until all five clients have completed
    the preceding round and the server has advanced.
    """

    while True:

        try:
            response = stub.GetSharedWeights(
                myproto_pb2.EmptyRequest(),
                metadata=CLIENT_METADATA,
                timeout=RPC_TIMEOUT_SEC,
            )

        except grpc.RpcError as exc:
            print(
                "[CLIENT] GetSharedWeights failed: "
                f"{exc.code()} - {exc.details()}"
            )
            time.sleep(POLL_INTERVAL_SEC)
            continue

        server_round, decoded = _decode_server_prototypes(
            response
        )

        if server_round < expected_server_round:
            print(
                "[CLIENT] Waiting for strict barrier: "
                f"server_round={server_round}, "
                f"expected={expected_server_round}"
            )
            time.sleep(POLL_INTERVAL_SEC)
            continue

        if server_round > expected_server_round:
            raise RuntimeError(
                "Client/server round desynchronization: "
                f"server={server_round}, "
                f"client expected={expected_server_round}."
            )

        return decoded


def send_local_prototypes_to_server(
    local_proto_dict,
    local_count_dict,
    round_id,
):
    """
    Client 1 global semantic prototype IDs:
        0 = BENIGN
        2 = DDoS
        8 = PortScan
    """

    expected_ids = set(fp.GLOBAL_IDS[CLIENT_ID])
    proto_ids = {int(k) for k in local_proto_dict}
    count_ids = {int(k) for k in local_count_dict}

    if proto_ids != expected_ids:
        raise RuntimeError(
            f"Wrong Client 1 prototype IDs: "
            f"{sorted(proto_ids)}; expected "
            f"{sorted(expected_ids)}."
        )

    if count_ids != expected_ids:
        raise RuntimeError(
            f"Wrong Client 1 count IDs: "
            f"{sorted(count_ids)}; expected "
            f"{sorted(expected_ids)}."
        )

    payload_prototypes = {}

    for local_id in range(NUM_CLASSES):

        class_name = LOCAL_TO_LABEL[local_id]
        global_id = int(
            LABEL_TO_GLOBAL[class_name]
        )

        prototype = np.asarray(
            local_proto_dict[global_id],
            dtype=np.float32,
        ).reshape(-1)

        if prototype.shape != (PROTOTYPE_DIM,):
            raise RuntimeError(
                f"Prototype {global_id} shape "
                f"{prototype.shape}; expected "
                f"({PROTOTYPE_DIM},)."
            )

        count = int(
            local_count_dict[global_id]
        )

        if count <= 0:
            raise RuntimeError(
                f"Prototype {global_id} has invalid "
                f"count={count}."
            )

        payload_prototypes[global_id] = {
            "semantic_label": class_name,
            "prototype": prototype,
            "count": count,
            "local_id": int(local_id),
        }

    num_samples = int(
        sum(local_count_dict.values())
    )

    if num_samples != len(y_train):
        raise RuntimeError(
            "Prototype counts do not equal training size: "
            f"{num_samples} != {len(y_train)}."
        )

    payload_object = {
        "client_id": CLIENT_ID,
        "round": int(round_id),
        "proto_dim": PROTOTYPE_DIM,
        "prototypes": payload_prototypes,
    }

    serialized = pickle.dumps(
        payload_object,
        protocol=pickle.HIGHEST_PROTOCOL,
    )

    request = myproto_pb2.SharedUpdate(
        weights=serialized,
        round=int(round_id),
        num_samples=num_samples,
    )

    try:
        ack = stub.SendSharedUpdate(
            request,
            metadata=CLIENT_METADATA,
            timeout=RPC_TIMEOUT_SEC,
        )
    except grpc.RpcError as exc:
        raise RuntimeError(
            "SendSharedUpdate failed: "
            f"{exc.code()} - {exc.details()}"
        ) from exc

    if not bool(ack.ok):
        raise RuntimeError(
            f"Server rejected Client 1 round {round_id}."
        )

    return True, len(serialized)


# ============================================================

# 20. TRAINING DATASET

# ============================================================

train_dataset = (

    tf.data.Dataset

    .from_tensor_slices(

        (

            X_train,

            y_train,

        )

    )

    .shuffle(

        buffer_size=len(y_train),

        seed=SEED,

        reshuffle_each_iteration=True,

    )

    .batch(

        BATCH_SIZE

    )

)

# ============================================================

# 21. FEDPROTO TRAIN STEP

# ============================================================

@tf.function

def train_step(

    batch_x,

    batch_y,

    global_proto_matrix,

    global_proto_available,

):

    with tf.GradientTape() as tape:

        (

            batch_logits,

            batch_representation,

        ) = model(

            batch_x,

            training=True,

        )

        # ----------------------------------------------------

        # Classification loss

        # ----------------------------------------------------

        per_sample_cls_loss = (

            classification_loss_fn(

                batch_y,

                batch_logits,

            )

        )

        classification_loss = tf.reduce_mean(

            per_sample_cls_loss

        )

        # ----------------------------------------------------

        # Prototype regularization

        #

        # Each local sample is pulled toward the GLOBAL

        # prototype corresponding to its semantic class,

        # but ONLY when that prototype exists.

        # ----------------------------------------------------

        target_global_ids = tf.gather(

            tf.constant(

                [

                    LOCAL_TO_GLOBAL[i]

                    for i in range(

                        NUM_CLASSES

                    )

                ],

                dtype=tf.int32,

            ),

            batch_y,

        )

        target_prototypes = tf.gather(

            global_proto_matrix,

            target_global_ids,

        )

        available_mask = tf.gather(

            global_proto_available,

            target_global_ids,

        )

        available_mask_float = tf.cast(

            available_mask,

            tf.float32,

        )

        squared_distance = tf.reduce_mean(

            tf.square(

                batch_representation

                - target_prototypes

            ),

            axis=1,

        )

        proto_loss_sum = tf.reduce_sum(

            squared_distance

            * available_mask_float

        )

        proto_count = tf.reduce_sum(

            available_mask_float

        )

        prototype_loss = tf.math.divide_no_nan(
            proto_loss_sum,
            proto_count,
        )

        total_loss = (

            classification_loss

            +

            PROTO_LAMBDA

            * prototype_loss

        )

    gradients = tape.gradient(

        total_loss,

        model.trainable_variables,

    )

    optimizer.apply_gradients(

        zip(

            gradients,

            model.trainable_variables,

        )

    )

    return (

        total_loss,

        classification_loss,

        prototype_loss,

    )

# ============================================================

# 22. BUILD GLOBAL PROTOTYPE TENSORS

# ============================================================

TOTAL_GLOBAL_CLASSES = 11

def build_global_proto_tensors(

    proto_dict,

):

    matrix = np.zeros(

        (

            TOTAL_GLOBAL_CLASSES,

            PROTOTYPE_DIM,

        ),

        dtype=np.float32,

    )

    available = np.zeros(

        TOTAL_GLOBAL_CLASSES,

        dtype=bool,

    )

    for global_id, proto in (

        proto_dict.items()

    ):

        global_id = int(

            global_id

        )

        if (

            global_id < 0

            or

            global_id

            >= TOTAL_GLOBAL_CLASSES

        ):

            continue

        proto = np.asarray(

            proto,

            dtype=np.float32,

        ).reshape(-1)

        if len(proto) != PROTOTYPE_DIM:

            raise ValueError(

                f"Prototype {global_id} "

                f"has dimension "

                f"{len(proto)}, "

                f"expected "

                f"{PROTOTYPE_DIM}."

            )

        matrix[

            global_id

        ] = proto

        available[

            global_id

        ] = True

    return (

        tf.convert_to_tensor(

            matrix,

            dtype=tf.float32,

        ),

        tf.convert_to_tensor(

            available,

            dtype=tf.bool,

        ),

    )

# ============================================================

# 23. COMPUTE LOCAL PROTOTYPES

# ============================================================

def compute_local_prototypes():

    representations = (

        representation_model.predict(

            X_train,

            batch_size=BATCH_SIZE,

            verbose=0,

        )

    )

    local_proto_dict = {}

    local_count_dict = {}

    for local_id in range(

        NUM_CLASSES

    ):

        mask = (

            y_train

            == local_id

        )

        count = int(

            np.sum(mask)

        )

        if count == 0:

            continue

        class_representation = (

            representations[

                mask

            ]

        )

        prototype = np.mean(

            class_representation,

            axis=0,

        ).astype(

            np.float32

        )

        if not np.all(np.isfinite(prototype)):
            raise FloatingPointError(
                f"Client 1: non-finite prototype "
                f"for local class {local_id}, count={count}"
            )

        global_id = int(

            LOCAL_TO_GLOBAL[

                local_id

            ]

        )

        local_proto_dict[

            global_id

        ] = prototype

        local_count_dict[

            global_id

        ] = count

    return (

        local_proto_dict,

        local_count_dict,

    )

# ============================================================

# 24. PREDICTION

# ============================================================

def predict_logits(

    X_input,

):

    logits_array, _ = model.predict(

        X_input,

        batch_size=BATCH_SIZE,

        verbose=0,

    )

    return logits_array

# ============================================================

# 25. ROUND TRAINING

# ============================================================

round_records = []

training_start = time.perf_counter()

total_upload_bytes = 0

for round_id in range(NUM_ROUNDS):

    round_start = time.perf_counter()

    print(

        "\n"

        + "=" * 80

    )

    print(

        f"FEDPROTO ROUND "

        f"{round_id}/"

        f"{NUM_ROUNDS}"

    )

    print(

        "=" * 80

    )

    # --------------------------------------------------------

    # 1. Receive global prototypes.

    # --------------------------------------------------------

    received_global_prototypes = (
        get_global_prototypes_from_server(
            expected_server_round=round_id
        )
    )

    (

        global_proto_matrix,

        global_proto_available,

    ) = build_global_proto_tensors(

        received_global_prototypes

    )

    available_ids = sorted(

        received_global_prototypes.keys()

    )

    print(

        "Received global prototype IDs:",

        available_ids,

    )

    # --------------------------------------------------------

    # 2. One local epoch.

    # --------------------------------------------------------

    batch_total_losses = []

    batch_cls_losses = []

    batch_proto_losses = []

    local_train_start = (

        time.perf_counter()

    )

    for _ in range(

        LOCAL_EPOCHS

    ):

        for (

            batch_x,

            batch_y,

        ) in train_dataset:

            (

                total_loss,

                cls_loss,

                proto_loss,

            ) = train_step(

                batch_x,

                batch_y,

                global_proto_matrix,

                global_proto_available,

            )

            batch_total_losses.append(

                float(

                    total_loss.numpy()

                )

            )

            batch_cls_losses.append(

                float(

                    cls_loss.numpy()

                )

            )

            batch_proto_losses.append(

                float(

                    proto_loss.numpy()

                )

            )

    local_train_time = (

        time.perf_counter()

        - local_train_start

    )

    # --------------------------------------------------------

    # 3. Compute LOCAL class prototypes after local training.

    # --------------------------------------------------------

    (

        local_prototypes,

        local_counts,

    ) = compute_local_prototypes()

    # --------------------------------------------------------
    # 4. Upload local prototypes to the strict-barrier server.
    # --------------------------------------------------------

    communication_start = time.perf_counter()

    (
        send_ok,
        upload_bytes,
    ) = send_local_prototypes_to_server(
        local_prototypes,
        local_counts,
        round_id=round_id,
    )

    communication_time = (
        time.perf_counter()
        - communication_start
    )

    if not send_ok:
        raise RuntimeError(
            "Prototype upload failed."
        )

    total_upload_bytes += upload_bytes

    # --------------------------------------------------------

    # 6. Validation.

    # --------------------------------------------------------

    val_logits = predict_logits(

        X_val

    )

    val_metrics = calculate_metrics(

        y_val,

        val_logits,

    )

    round_time = (

        time.perf_counter()

        - round_start

    )

    mean_total_loss = float(

        np.mean(

            batch_total_losses

        )

    )

    mean_cls_loss = float(

        np.mean(

            batch_cls_losses

        )

    )

    mean_proto_loss = float(

        np.mean(

            batch_proto_losses

        )

    )

    print(

        f"Round {round_id + 1:02d} | "

        f"Loss={mean_total_loss:.6f} | "

        f"Cls={mean_cls_loss:.6f} | "

        f"Proto={mean_proto_loss:.6f} | "

        f"Val F1="

        f"{val_metrics['macro_f1']:.6f} | "

        f"Upload={upload_bytes} B"

    )

    round_records.append(

        {

            "client_id":

                CLIENT_ID,

            "method":

                METHOD,

            "architecture":

                ARCHITECTURE,

            "seed":

                SEED,

            "round":
                round_id + 1,

            "protocol_round":
                round_id,

            "train_total_loss":

                mean_total_loss,

            "train_classification_loss":

                mean_cls_loss,

            "train_prototype_loss":

                mean_proto_loss,

            "val_accuracy":

                val_metrics[

                    "accuracy"

                ],

            "val_macro_precision":

                val_metrics[

                    "macro_precision"

                ],

            "val_macro_recall":

                val_metrics[

                    "macro_recall"

                ],

            "val_macro_f1":

                val_metrics[

                    "macro_f1"

                ],

            "received_global_proto_ids":

                ",".join(

                    map(

                        str,

                        available_ids,

                    )

                ),

            "local_proto_ids":

                ",".join(

                    map(

                        str,

                        sorted(

                            local_prototypes

                            .keys()

                        ),

                    )

                ),

            "local_train_time_sec":

                local_train_time,

            "communication_time_sec":

                communication_time,

            "round_time_sec":

                round_time,

            "upload_bytes":

                upload_bytes,

        }

    )

    # Save/update the round log immediately so completed rounds are
    # preserved even if the job stops before all 30 rounds finish.
    pd.DataFrame(round_records).to_csv(
        ROUND_METRICS_CSV,
        index=False,
    )

    print(f"Round log saved : {ROUND_METRICS_CSV}")

training_time_sec = (

    time.perf_counter()

    - training_start

)

# ============================================================

# 26. SAVE ROUND METRICS

# ============================================================

round_df = pd.DataFrame(

    round_records

)

round_df.to_csv(

    ROUND_METRICS_CSV,

    index=False,

)

# ============================================================

# 27. FINAL LOCAL PROTOTYPES

# ============================================================

(

    final_local_prototypes,

    final_local_counts,

) = compute_local_prototypes()

with open(

    LOCAL_PROTOTYPES_PKL,

    "wb",

) as f:

    pickle.dump(

        {

            "prototypes":

                final_local_prototypes,

            "counts":

                final_local_counts,

        },

        f,

    )

# ============================================================

# 28. FINAL TEST

# ============================================================

test_logits = predict_logits(

    X_test

)

test_probabilities = (

    tf.nn.softmax(

        test_logits,

        axis=1,

    )

    .numpy()

)

test_metrics = calculate_metrics(

    y_test,

    test_logits,

)

y_pred = (

    test_metrics[

        "predictions"

    ]

)

print(

    "\n"

    + "=" * 80

)

print(

    "FINAL FEDPROTO TEST RESULTS"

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

# ============================================================

# 29. FINAL METRICS

# ============================================================

payload_per_round = (

    total_upload_bytes

    / NUM_ROUNDS

)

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

        len(y_train),

    "samples_val":

        len(y_val),

    "samples_test":

        len(y_test),

    "input_features":

        INPUT_FEATURES,

    "num_classes":

        NUM_CLASSES,

    "epochs":

        NUM_ROUNDS

        * LOCAL_EPOCHS,

    "batch_size":

        BATCH_SIZE,

    "learning_rate":

        LEARNING_RATE,

    "private_adapter_dim":

        PRIVATE_ADAPTER_DIM,

    "interface_dim":

        PROTOTYPE_DIM,

    "total_parameters":

        TOTAL_PARAMETERS,

    "training_time_sec":

        training_time_sec,

    "communication_rounds":

        NUM_ROUNDS,

    "payload_per_round_bytes":

        payload_per_round,

    "upload_bytes":

        total_upload_bytes,

    # Not measured by this client script.

    "download_bytes":

        np.nan,

    "total_communication_bytes":

        np.nan,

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

    [final_metrics]

)

final_df.to_csv(

    FINAL_METRICS_CSV,

    index=False,

)

# ============================================================

# 30. PER-CLASS TEST METRICS

# ============================================================

(

    precision_per_class,

    recall_per_class,

    f1_per_class,

    support,

) = precision_recall_fscore_support(

    y_test,

    y_pred,

    labels=list(

        range(

            NUM_CLASSES

        )

    ),

    average=None,

    zero_division=0,

)

per_class_rows = []

for local_id in range(

    NUM_CLASSES

):

    class_name = (

        LOCAL_TO_LABEL[

            local_id

        ]

    )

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

                local_id,

            "global_semantic_id":

                LABEL_TO_GLOBAL[

                    class_name

                ],

            "class_name":

                class_name,

            "precision":

                float(

                    precision_per_class[

                        local_id

                    ]

                ),

            "recall":

                float(

                    recall_per_class[

                        local_id

                    ]

                ),

            "f1":

                float(

                    f1_per_class[

                        local_id

                    ]

                ),

            "support":

                int(

                    support[

                        local_id

                    ]

                ),

        }

    )

per_class_df = pd.DataFrame(

    per_class_rows

)

per_class_df.to_csv(

    PER_CLASS_CSV,

    index=False,

)

# ============================================================

# 31. CONFUSION MATRIX

# ============================================================

cm = confusion_matrix(

    y_test,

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

# ============================================================

# 32. PREDICTIONS

# ============================================================

predictions_df = pd.DataFrame(

    {

        "sample_index":

            np.arange(

                len(y_test)

            ),

        "true_local_id":

            y_test,

        "true_global_id":

            [

                LOCAL_TO_GLOBAL[

                    int(v)

                ]

                for v in y_test

            ],

        "true_label":

            [

                LOCAL_TO_LABEL[

                    int(v)

                ]

                for v in y_test

            ],

        "predicted_local_id":

            y_pred,

        "predicted_global_id":

            [

                LOCAL_TO_GLOBAL[

                    int(v)

                ]

                for v in y_pred

            ],

        "predicted_label":

            [

                LOCAL_TO_LABEL[

                    int(v)

                ]

                for v in y_pred

            ],

        "prob_BENIGN":

            test_probabilities[

                :, 0

            ],

        "prob_DDoS":

            test_probabilities[

                :, 1

            ],

        "prob_PortScan":

            test_probabilities[

                :, 2

            ],

    }

)

predictions_df.to_csv(

    PREDICTIONS_CSV,

    index=False,

)

# ============================================================

# 33. SAVE MODEL

# ============================================================

# Save classifier model with a single output for easier reuse.

classifier_model = tf.keras.Model(

    inputs=model.input,

    outputs=model.outputs[0],

    name="fedproto_client1_classifier",

)

try:
    classifier_model.save(MODEL_PATH)
    print(f"Model saved: {MODEL_PATH}")
except ValueError as exc:
    if "NoneType copy mode not allowed" in str(exc):
        print(f"WARNING: Model saving failed: {exc}")
    else:
        raise

# ============================================================

# 34. CONFIG

# ============================================================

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

    "local_classifier_mapping":

        LABEL_TO_LOCAL,

    "global_prototype_mapping":

        LABEL_TO_GLOBAL,

    "split": {

        "train": 0.70,

        "validation": 0.15,

        "test": 0.15,

    },

    "rounds":

        NUM_ROUNDS,

    "local_epochs_per_round":

        LOCAL_EPOCHS,

    "total_local_epochs":

        NUM_ROUNDS

        * LOCAL_EPOCHS,

    "batch_size":

        BATCH_SIZE,

    "learning_rate":

        LEARNING_RATE,

    "private_adapter_dim":

        PRIVATE_ADAPTER_DIM,

    "prototype_dim":

        PROTOTYPE_DIM,

    "prototype_lambda":

        PROTO_LAMBDA,

    "classifier":

        "Dense(3), logits",

    "classification_loss":

        (

            "SparseCategoricalCrossentropy"

            "(from_logits=True)"

        ),

    "prototype_loss":

        "Mean squared Euclidean distance",

    "optimizer":

        "Adam",

    "clipnorm":

        1.0,

    "preprocessing":

        (

            "Train-only median imputation "

            "+ train-only StandardScaler"

        ),

    "semantic_overlap":

        (

            "BENIGN shared across clients; "

            "attack classes disjoint"

        ),

    "communication":

        "Class prototypes only",

    "communication_rounds":

        NUM_ROUNDS,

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

# ============================================================

# 35. SUMMARY

# ============================================================

print(

    "\nPer-class test results:"

)

print(

    per_class_df.to_string(

        index=False

    )

)

print(

    "\nCommunication:"

)

print(

    f"Total prototype upload : "

    f"{total_upload_bytes} B"

)

print(

    f"Mean upload / round    : "

    f"{payload_per_round:.2f} B"

)

print(

    f"\nTotal training time    : "

    f"{training_time_sec:.3f} sec"

)

print(

    "\nSaved:"

)

print(

    f"  {ROUND_METRICS_CSV}"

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

    f"  {LOCAL_PROTOTYPES_PKL}"

)

print(

    f"  {MODEL_PATH}"

)

print(

    f"  {CONFIG_JSON}"

)

print(

    "\nFedProto Client 1 completed successfully."

)