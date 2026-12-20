import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
# ============================================================
# FedProto - Client 4 (Transformer)
# Shared-BENIGN / Disjoint Attack-Label Experiment
#
# Client 4:
#   BENIGN
#   DoS GoldenEye
#   DoS slowloris
#
# Architecture:
#   Feature projection Dense(32)
#   + Feature-ID embedding
#   -> Transformer block:
#        MultiHeadAttention(num_heads=4, key_dim=8)
#        Residual + LayerNorm
#        FFN Dense(64) -> Dense(32)
#        Residual + LayerNorm
#   -> GlobalAveragePooling1D
#   -> Dense(32, ReLU)
#   -> Dropout(0.25)
#   -> private_adapter Dense(8, ReLU)
#   -> local_interface Dense(8, ReLU)
#   -> Dense(3), logits
#
# Fixed budget:
#   30 rounds x 1 local epoch
#   Batch = 128
#   LR = 1e-3
#   70/15/15 stratified split
# ============================================================
import os
import time
import random
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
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
CLIENT_ID = "client4"
METHOD = "FedProto"
ARCHITECTURE = "Transformer"
NUM_ROUNDS = int(os.environ.get("NUM_ROUNDS", "50"))
LOCAL_EPOCHS = 1
PROTOTYPE_DIM = 8
PROTO_LAMBDA = 1.0
SERVER_ADDRESS = os.environ.get("SERVER_ADDRESS", "localhost:50052")
MAX_GRPC_MSG = 50 * 1024 * 1024
RPC_TIMEOUT_SEC = 30.0
POLL_INTERVAL_SEC = 0.25
SEED = int(os.environ.get("SEED", "123"))
SPLIT_SEED = fp.SPLIT_SEED
DATA_PATH = str(fp.dataset_path(CLIENT_ID))
OUT_DIR = os.environ.get("OUT_DIR", str(fp.OUTPUT/"direct"/METHOD/CLIENT_ID))
SEED_DIR = os.path.join(OUT_DIR, f"seed_{SEED}")
os.makedirs(SEED_DIR, exist_ok=True)
EPOCHS = NUM_ROUNDS
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
PRIVATE_ADAPTER_DIM = 8
INTERFACE_DIM = 8
VAL_SIZE = 0.15
TEST_SIZE = 0.15
# Transformer configuration
D_MODEL = 32
NUM_HEADS = 4
KEY_DIM = 8
FF_DIM = 64
TRANSFORMER_DROPOUT = 0.10
CLASS_NAMES = [
    "BENIGN",
    "DoS GoldenEye",
    "DoS slowloris",
]
NUM_CLASSES = len(CLASS_NAMES)
# ============================================================
# 2. REPRODUCIBILITY
# ============================================================
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass
print("=" * 80)
print("FedProto Client 4 - Transformer")
print("=" * 80)
print(f"Seed          : {SEED}")
print(f"Dataset       : {DATA_PATH}")
print(f"Output        : {SEED_DIR}")
print(f"Classes       : {CLASS_NAMES}")
print(f"Epochs        : {EPOCHS}")
print(f"Batch size    : {BATCH_SIZE}")
print(f"Learning rate : {LEARNING_RATE}")
print("=" * 80)
# ============================================================
# 3. LOAD DATA
# ============================================================
X_train,X_val,X_test,y_train,y_val,y_test,scaler=fp.load_data(CLIENT_ID,SEED_DIR)
INPUT_FEATURES=X_train.shape[1]
label_to_local=fp.local_mapping(CLIENT_ID)
local_to_label={v:k for k,v in label_to_local.items()}
LABEL_TO_LOCAL=label_to_local
LOCAL_TO_LABEL=local_to_label
LABEL_TO_GLOBAL=fp.global_mapping(CLIENT_ID)
LOCAL_TO_GLOBAL={label_to_local[k]:v for k,v in LABEL_TO_GLOBAL.items()}
GLOBAL_TO_LABEL={v:k for k,v in LABEL_TO_GLOBAL.items()}

def print_distribution(name, labels):
    counts = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
    )
    print(f"\n{name} distribution:")
    for class_id in range(NUM_CLASSES):
        count = int(
            counts.get(class_id, 0)
        )
        print(
            f"  {class_id} "
            f"({local_to_label[class_id]}): "
            f"{count}"
        )
print_distribution("TRAIN", y_train)
print_distribution("VALIDATION", y_val)
print_distribution("TEST", y_test)
# ============================================================
# 10. RESHAPE FOR TRANSFORMER
# ============================================================
# Each numeric network-flow feature is treated as one token.
#
# (samples, features)
#       ->
# (samples, features, 1)
X_train_tf = np.expand_dims(
    X_train,
    axis=-1,
)
X_val_tf = np.expand_dims(
    X_val,
    axis=-1,
)
X_test_tf = np.expand_dims(
    X_test,
    axis=-1,
)
print("\nTransformer input shapes:")
print("Train:", X_train_tf.shape)
print("Val  :", X_val_tf.shape)
print("Test :", X_test_tf.shape)
# ============================================================
# 11. FEATURE-ID EMBEDDING LAYER
# ============================================================
class FeatureIdentityEmbedding(tf.keras.layers.Layer):
    def __init__(
        self,
        num_features,
        embedding_dim,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_features = num_features
        self.embedding_dim = embedding_dim
        self.embedding = tf.keras.layers.Embedding(
            input_dim=num_features,
            output_dim=embedding_dim,
            name="feature_id_embedding_table",
        )
    def call(self, inputs):
        feature_ids = tf.range(
            start=0,
            limit=self.num_features,
            delta=1,
        )
        feature_embeddings = self.embedding(
            feature_ids
        )
        feature_embeddings = tf.expand_dims(
            feature_embeddings,
            axis=0,
        )
        return inputs + feature_embeddings
    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_features": self.num_features,
                "embedding_dim": self.embedding_dim,
            }
        )
        return config
# ============================================================
# 12. BUILD CLIENT 4 FEDPROTO TRANSFORMER
# ============================================================
tf.keras.backend.clear_session()

inputs = tf.keras.Input(
    shape=(INPUT_FEATURES, 1),
    name="input",
)

# Exact Standalone feature projection.
x = tf.keras.layers.Dense(
    D_MODEL,
    activation=None,
    name="feature_projection",
)(inputs)

# Exact Standalone feature-ID embedding.
x = FeatureIdentityEmbedding(
    num_features=INPUT_FEATURES,
    embedding_dim=D_MODEL,
    name="feature_identity_embedding",
)(x)

# Exact Standalone Transformer block.
attention_output = tf.keras.layers.MultiHeadAttention(
    num_heads=NUM_HEADS,
    key_dim=KEY_DIM,
    dropout=TRANSFORMER_DROPOUT,
    name="private_mha",
)(
    query=x,
    value=x,
    key=x,
)

attention_output = tf.keras.layers.Dropout(
    TRANSFORMER_DROPOUT,
    name="private_attention_dropout",
)(attention_output)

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

x = tf.keras.layers.GlobalAveragePooling1D(
    name="private_gap",
)(x)

x = tf.keras.layers.Dense(
    32,
    activation="relu",
    name="private_dense_32",
)(x)

x = tf.keras.layers.Dropout(
    0.25,
    name="private_dropout",
)(x)

x = tf.keras.layers.Dense(
    PRIVATE_ADAPTER_DIM,
    activation="relu",
    name="private_adapter",
)(x)

# Same location/dimension as Standalone local_interface.
prototype_representation = tf.keras.layers.Dense(
    PROTOTYPE_DIM,
    activation="relu",
    name="prototype_representation",
)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation=None,
    name="clf",
)(prototype_representation)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="fedproto_client4_transformer",
)

representation_model = tf.keras.Model(
    inputs=inputs,
    outputs=prototype_representation,
    name="client4_representation_model",
)

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE,
    clipnorm=1.0,
)

classification_loss_fn = (
    tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True,
        reduction=tf.keras.losses.Reduction.NONE,
    )
)

model.summary()
TOTAL_PARAMETERS = model.count_params()
print(f"\nTotal parameters: {TOTAL_PARAMETERS:,}")

# ============================================================
# 13. METRIC FUNCTION
# ============================================================
def calculate_metrics(y_true, logits):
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
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "predictions": y_pred,
    }
# ============================================================
# 14. FEDPROTO TRAINING + STRICT-BARRIER COMMUNICATION
# ============================================================

def build_proto_targets(y_batch, global_prototypes):
    targets = np.zeros(
        (len(y_batch), PROTOTYPE_DIM),
        dtype=np.float32,
    )
    mask = np.zeros(len(y_batch), dtype=np.float32)

    for i, local_id in enumerate(np.asarray(y_batch, dtype=int)):
        class_name = local_to_label[int(local_id)]
        global_id = LABEL_TO_GLOBAL[class_name]

        # Only semantically matching prototypes are used.
        if global_id in global_prototypes:
            targets[i] = global_prototypes[global_id]
            mask[i] = 1.0

    return targets, mask


def compute_local_prototypes():
    representations = representation_model.predict(
        X_train_tf,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    prototypes = {}
    counts = {}

    for local_id in range(NUM_CLASSES):
        class_name = local_to_label[local_id]
        global_id = LABEL_TO_GLOBAL[class_name]
        indices = np.where(y_train == local_id)[0]

        if len(indices) == 0:
            continue

        prototypes[global_id] = np.mean(
            representations[indices],
            axis=0,
        ).astype(np.float32)

        counts[global_id] = int(len(indices))

    return prototypes, counts


channel = grpc.insecure_channel(
    SERVER_ADDRESS,
    options=[
        ("grpc.max_send_message_length", MAX_GRPC_MSG),
        ("grpc.max_receive_message_length", MAX_GRPC_MSG),
    ],
)
stub = myproto_pb2_grpc.AggregatorStub(channel)
CLIENT_METADATA = (("client_id", CLIENT_ID),)


def decode_server_response(response):
    payload = pickle.loads(response.weights)

    if not isinstance(payload, dict):
        raise RuntimeError("Server payload must be a dictionary.")

    server_round = int(payload.get("round", response.round))
    proto_dim = int(payload.get("proto_dim", PROTOTYPE_DIM))

    if proto_dim != PROTOTYPE_DIM:
        raise RuntimeError(
            f"Server proto_dim={proto_dim}; expected {PROTOTYPE_DIM}."
        )

    decoded = {}

    for raw_id, entry in payload.get("prototypes", {}).items():
        global_id = int(raw_id)
        vector = entry["prototype"] if isinstance(entry, dict) else entry
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)

        if vector.shape != (PROTOTYPE_DIM,):
            raise RuntimeError(
                f"Prototype {global_id} shape={vector.shape}; "
                f"expected ({PROTOTYPE_DIM},)."
            )

        if not np.all(np.isfinite(vector)):
            raise RuntimeError(
                f"Prototype {global_id} contains NaN/Inf."
            )

        decoded[global_id] = vector

    return server_round, decoded


def get_global_prototypes_from_server(expected_server_round):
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

        server_round, prototypes = decode_server_response(response)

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
                f"server={server_round}, expected={expected_server_round}."
            )

        return prototypes


def send_local_prototypes_to_server(
    local_prototypes,
    local_counts,
    round_id,
):
    expected_ids = set(fp.GLOBAL_IDS[CLIENT_ID])

    if {int(k) for k in local_prototypes} != expected_ids:
        raise RuntimeError(
            f"{CLIENT_ID} must send global IDs {sorted(expected_ids)}."
        )

    if {int(k) for k in local_counts} != expected_ids:
        raise RuntimeError(
            "Client 4 count IDs must be [0, 3, 6]."
        )

    entries = {}

    for local_id in range(NUM_CLASSES):
        class_name = local_to_label[local_id]
        global_id = LABEL_TO_GLOBAL[class_name]

        vector = np.asarray(
            local_prototypes[global_id],
            dtype=np.float32,
        ).reshape(-1)

        count = int(local_counts[global_id])

        if vector.shape != (PROTOTYPE_DIM,):
            raise RuntimeError(
                f"Local prototype {global_id} has wrong shape."
            )

        if count <= 0:
            raise RuntimeError(
                f"Local prototype {global_id} has invalid count."
            )

        entries[global_id] = {
            "semantic_label": class_name,
            "prototype": vector,
            "count": count,
            "local_id": int(local_id),
        }

    num_samples = int(sum(local_counts.values()))

    if num_samples != len(y_train):
        raise RuntimeError(
            f"Prototype counts={num_samples}, train size={len(y_train)}."
        )

    payload = {
        "client_id": CLIENT_ID,
        "round": int(round_id),
        "proto_dim": PROTOTYPE_DIM,
        "prototypes": entries,
    }

    serialized = pickle.dumps(
        payload,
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
            f"Server rejected Client 4 protocol round {round_id}."
        )

    return len(serialized)


epoch_records = []
total_upload_bytes = 0
total_download_bytes = 0
training_start = time.perf_counter()

joint_model = tf.keras.Model(model.input, [representation_model.output, model.output])
for round_id in range(NUM_ROUNDS):
    round_start = time.perf_counter()

    global_prototypes = get_global_prototypes_from_server(
        expected_server_round=round_id
    )

    dataset = tf.data.Dataset.from_tensor_slices(
        (X_train_tf, y_train)
    ).shuffle(
        len(y_train),
        seed=SEED + round_id,
        reshuffle_each_iteration=False,
    ).batch(BATCH_SIZE)

    total_losses = []
    class_losses = []
    proto_losses = []

    for xb, yb in dataset:
        target_np, mask_np = build_proto_targets(
            yb.numpy(),
            global_prototypes,
        )

        targets = tf.convert_to_tensor(
            target_np,
            dtype=tf.float32,
        )
        mask = tf.convert_to_tensor(
            mask_np,
            dtype=tf.float32,
        )

        with tf.GradientTape() as tape:
            reps, logits = joint_model(xb, training=True)

            class_loss = tf.reduce_mean(
                classification_loss_fn(yb, logits)
            )

            sample_proto_loss = tf.reduce_mean(
                tf.square(reps - targets),
                axis=1,
            )

            proto_loss = (
                tf.reduce_sum(sample_proto_loss * mask)
                / tf.maximum(tf.reduce_sum(mask), 1.0)
            )

            total_loss = (
                class_loss
                + PROTO_LAMBDA * proto_loss
            )

        grads = tape.gradient(
            total_loss,
            model.trainable_variables,
        )

        optimizer.apply_gradients(
            zip(grads, model.trainable_variables)
        )

        total_losses.append(float(total_loss.numpy()))
        class_losses.append(float(class_loss.numpy()))
        proto_losses.append(float(proto_loss.numpy()))

    local_prototypes, local_counts = compute_local_prototypes()

    communication_start = time.perf_counter()

    upload_bytes = send_local_prototypes_to_server(
        local_prototypes,
        local_counts,
        round_id=round_id,
    )

    communication_time = time.perf_counter() - communication_start
    total_upload_bytes += upload_bytes

    train_logits = model.predict(
        X_train_tf,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    val_logits = model.predict(
        X_val_tf,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    train_metrics = calculate_metrics(y_train, train_logits)
    val_metrics = calculate_metrics(y_val, val_logits)
    round_time = time.perf_counter() - round_start

    record = {
        "client_id": CLIENT_ID,
        "method": METHOD,
        "architecture": ARCHITECTURE,
        "seed": SEED,
        "round": round_id + 1,
        "protocol_round": round_id,
        "train_loss": float(np.mean(total_losses)),
        "classification_loss": float(np.mean(class_losses)),
        "prototype_loss": float(np.mean(proto_losses)),
        "train_accuracy": float(train_metrics["accuracy"]),
        "train_macro_precision": float(train_metrics["macro_precision"]),
        "train_macro_recall": float(train_metrics["macro_recall"]),
        "train_macro_f1": float(train_metrics["macro_f1"]),
        "val_accuracy": float(val_metrics["accuracy"]),
        "val_macro_precision": float(val_metrics["macro_precision"]),
        "val_macro_recall": float(val_metrics["macro_recall"]),
        "val_macro_f1": float(val_metrics["macro_f1"]),
        "global_prototypes_received": len(global_prototypes),
        "upload_bytes": int(upload_bytes),
        "communication_time_sec": float(communication_time),
        "round_time_sec": float(round_time),
    }

    epoch_records.append(record)

    print(
        f"Round {round_id + 1:02d}/{NUM_ROUNDS} | "
        f"Loss={record['train_loss']:.4f} | "
        f"ProtoLoss={record['prototype_loss']:.4f} | "
        f"Train F1={record['train_macro_f1']:.4f} | "
        f"Val F1={record['val_macro_f1']:.4f} | "
        f"GlobalProto={len(global_prototypes)} | "
        f"Upload={upload_bytes} B | "
        f"Time={round_time:.3f}s"
    )

training_time_sec = time.perf_counter() - training_start

epoch_df = pd.DataFrame(epoch_records)
epoch_metrics_path = os.path.join(
    SEED_DIR,
    "epoch_metrics.csv",
)
epoch_df.to_csv(epoch_metrics_path, index=False)

# ============================================================
# 15. FINAL TEST EVALUATION
# ============================================================
test_logits = model.predict(
    X_test_tf,
    batch_size=BATCH_SIZE,
    verbose=0,
)

test_loss = float(
    tf.reduce_mean(
        classification_loss_fn(
            y_test,
            test_logits,
        )
    ).numpy()
)

test_probabilities = tf.nn.softmax(
    test_logits,
    axis=1,
).numpy()
test_metrics = calculate_metrics(
    y_test,
    test_logits,
)
y_pred = test_metrics["predictions"]
print("\n" + "=" * 80)
print("FINAL TEST RESULTS")
print("=" * 80)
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
    f"Training time        : "
    f"{training_time_sec:.3f} sec"
)
# ============================================================
# 16. FINAL METRICS - MASTER SCHEMA
# ============================================================
final_metrics = {
    "client_id": CLIENT_ID,
    "method": METHOD,
    "architecture": ARCHITECTURE,
    "seed": SEED,
    "samples_train": len(y_train),
    "samples_val": len(y_val),
    "samples_test": len(y_test),
    "input_features": INPUT_FEATURES,
    "num_classes": NUM_CLASSES,
    "epochs": NUM_ROUNDS * LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "private_adapter_dim":
        PRIVATE_ADAPTER_DIM,
    "interface_dim":
        INTERFACE_DIM,
    "total_parameters":
        TOTAL_PARAMETERS,
    "training_time_sec":
        training_time_sec,
    # FedProto prototype communication.
    "communication_rounds": NUM_ROUNDS,
    "payload_per_round_bytes": total_upload_bytes / NUM_ROUNDS,
    "upload_bytes": total_upload_bytes,
    "download_bytes": total_download_bytes,
    "total_communication_bytes":
        total_upload_bytes + total_download_bytes,
    "test_accuracy":
        test_metrics["accuracy"],
    "test_macro_precision":
        test_metrics["macro_precision"],
    "test_macro_recall":
        test_metrics["macro_recall"],
    "test_macro_f1":
        test_metrics["macro_f1"],
    "test_weighted_precision":
        test_metrics["weighted_precision"],
    "test_weighted_recall":
        test_metrics["weighted_recall"],
    "test_weighted_f1":
        test_metrics["weighted_f1"],
}
final_df = pd.DataFrame(
    [final_metrics]
)
final_metrics_path = os.path.join(
    SEED_DIR,
    "final_metrics.csv",
)
final_df.to_csv(
    final_metrics_path,
    index=False,
)
# ============================================================
# 17. PER-CLASS FINAL TEST METRICS
# ============================================================
(
    precision_per_class,
    recall_per_class,
    f1_per_class,
    support,
) = precision_recall_fscore_support(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    average=None,
    zero_division=0,
)
per_class_rows = []
for class_id in range(NUM_CLASSES):
    per_class_rows.append(
        {
            "client_id": CLIENT_ID,
            "method": METHOD,
            "architecture": ARCHITECTURE,
            "seed": SEED,
            "local_class_id":
                class_id,
            "class_name":
                local_to_label[class_id],
            "precision":
                precision_per_class[class_id],
            "recall":
                recall_per_class[class_id],
            "f1":
                f1_per_class[class_id],
            "support":
                int(support[class_id]),
        }
    )
per_class_df = pd.DataFrame(
    per_class_rows
)
per_class_path = os.path.join(
    SEED_DIR,
    "per_class_test_metrics.csv",
)
per_class_df.to_csv(
    per_class_path,
    index=False,
)
# ============================================================
# 18. CONFUSION MATRIX
# ============================================================
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
)
cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
)
cm_path = os.path.join(
    SEED_DIR,
    "confusion_matrix.csv",
)
cm_df.to_csv(cm_path)
# ============================================================
# 19. SAVE TEST PREDICTIONS
# ============================================================
predictions_df = pd.DataFrame(
    {
        "sample_index":
            np.arange(len(y_test)),
        "true_local_id":
            y_test,
        "true_label":
            [
                local_to_label[int(v)]
                for v in y_test
            ],
        "predicted_local_id":
            y_pred,
        "predicted_label":
            [
                local_to_label[int(v)]
                for v in y_pred
            ],
        "prob_BENIGN":
            test_probabilities[:, 0],
        "prob_DoS_GoldenEye":
            test_probabilities[:, 1],
        "prob_DoS_slowloris":
            test_probabilities[:, 2],
    }
)
predictions_path = os.path.join(
    SEED_DIR,
    "predictions.csv",
)
predictions_df.to_csv(
    predictions_path,
    index=False,
)
# ============================================================
# 20. SAVE FINAL MODEL
# ============================================================
model_path = os.path.join(
    SEED_DIR,
    "final_model.keras",
)
# NumPy 1.26 / Keras serialization compatibility
try:
    model.save(model_path)
    print(f"Model saved: {model_path}")
except ValueError as exc:
    if "NoneType copy mode not allowed" in str(exc):
        print(f"WARNING: Model saving failed: {exc}")
        print("Final evaluation files have already been saved.")
    else:
        raise
# ============================================================
# 21. SAVE RUN CONFIGURATION
# ============================================================
config = {
    "client_id": CLIENT_ID,
    "method": METHOD,
    "architecture": ARCHITECTURE,
    "seed": SEED,
    "dataset": DATA_PATH,
    "classes": CLASS_NAMES,
    "label_mapping": label_to_local,
    "split": {
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15,
    },
    "epochs": NUM_ROUNDS * LOCAL_EPOCHS,
    "rounds": NUM_ROUNDS,
    "local_epochs": LOCAL_EPOCHS,
    "prototype_dim": PROTOTYPE_DIM,
    "proto_lambda": PROTO_LAMBDA,
    "server_address": SERVER_ADDRESS,
    "global_semantic_mapping": LABEL_TO_GLOBAL,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "private_adapter_dim":
        PRIVATE_ADAPTER_DIM,
    "interface_dim":
        INTERFACE_DIM,
    "transformer": {
        "d_model": D_MODEL,
        "num_heads": NUM_HEADS,
        "key_dim": KEY_DIM,
        "ff_dim": FF_DIM,
        "attention_dropout": TRANSFORMER_DROPOUT,
        "num_blocks": 1,
        "feature_identity_embedding": True,
    },
    "architecture_details": (
        "Projection(32)+FeatureIDEmbedding-"
        "TransformerBlock(4 heads,key_dim=8,FF=64)-"
        "GAP-Dense(32)-Dropout(0.25)-"
        "Adapter(8)-PrototypeRep(8)-Dense(3 logits)"
    ),
    "classifier":
        "Dense(3), logits",
    "loss":
        "SparseCategoricalCrossentropy(from_logits=True)",
    "optimizer":
        "Adam",
    "clipnorm": 1.0,
    "preprocessing": (
        "Train-only median imputation + "
        "train-only StandardScaler"
    ),
    "communication_rounds": NUM_ROUNDS,
}
config_path = os.path.join(
    SEED_DIR,
    "run_config.json",
)
with open(config_path, "w") as f:
    json.dump(
        config,
        f,
        indent=4,
    )
# ============================================================
# 22. SUMMARY
# ============================================================
print("\nSaved:")
print(f"  {epoch_metrics_path}")
print(f"  {final_metrics_path}")
print(f"  {per_class_path}")
print(f"  {cm_path}")
print(f"  {predictions_path}")
print(f"  {model_path}")
print(f"  {config_path}")
print("\nFinal metrics row:")
print(
    final_df.to_string(
        index=False
    )
)
print("\nPer-class test results:")
print(
    per_class_df.to_string(
        index=False
    )
)
print(
    "\nStandalone Client 4 "
    "completed successfully."
)