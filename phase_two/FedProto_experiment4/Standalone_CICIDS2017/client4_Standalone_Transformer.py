# ============================================================
# Standalone - Client 4 (Transformer)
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
#   30 epochs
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
METHOD = "Standalone"
ARCHITECTURE = "Transformer"

SEED = 17

DATA_PATH = (
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT/datasets/client04.csv"
)

OUT_DIR = (
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT/"
    "standalone_logs/client4_transformer"
)

SEED_DIR = os.path.join(OUT_DIR, f"seed_{SEED}")
os.makedirs(SEED_DIR, exist_ok=True)

EPOCHS = 30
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
print("Standalone Client 4 - Transformer")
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

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)

possible_label_columns = [
    "Label",
    "label",
    "LABEL",
    "Class",
    "class",
    "target",
    "Target",
]

LABEL_COL = None

for col in possible_label_columns:
    if col in df.columns:
        LABEL_COL = col
        break

if LABEL_COL is None:
    raise ValueError(
        "Could not identify label column. "
        f"Available columns: {df.columns.tolist()}"
    )

print(f"\nDetected label column: {LABEL_COL}")

df[LABEL_COL] = (
    df[LABEL_COL]
    .astype(str)
    .str.strip()
)

print("\nRaw label distribution:")
print(df[LABEL_COL].value_counts())

# ============================================================
# 4. VERIFY LABELS
# ============================================================

observed_labels = set(df[LABEL_COL].unique())
expected_labels = set(CLASS_NAMES)

if observed_labels != expected_labels:
    raise ValueError(
        "\nUnexpected Client 4 labels.\n"
        f"Expected: {sorted(expected_labels)}\n"
        f"Observed: {sorted(observed_labels)}"
    )

# Local classifier IDs.
label_to_local = {
    "BENIGN": 0,
    "DoS GoldenEye": 1,
    "DoS slowloris": 2,
}

local_to_label = {
    value: key
    for key, value in label_to_local.items()
}

df["_local_label"] = df[LABEL_COL].map(label_to_local)

if df["_local_label"].isna().any():
    raise ValueError(
        "Some labels could not be mapped to local IDs."
    )

df["_local_label"] = df["_local_label"].astype(int)

print("\nLocal label mapping:")
print(label_to_local)

print("\nEncoded distribution:")
print(
    df["_local_label"]
    .value_counts()
    .sort_index()
)

with open(
    os.path.join(SEED_DIR, "label_mapping.json"),
    "w",
) as f:
    json.dump(
        {
            "client_id": CLIENT_ID,
            "local_mapping": label_to_local,
        },
        f,
        indent=4,
    )

# ============================================================
# 5. PREPARE FEATURES
# ============================================================

feature_df = df.drop(
    columns=[LABEL_COL, "_local_label"],
    errors="ignore",
).copy()

feature_df = feature_df.select_dtypes(
    include=[np.number]
).copy()

if feature_df.shape[1] == 0:
    raise ValueError(
        "No numeric input features were found."
    )

feature_df = feature_df.replace(
    [np.inf, -np.inf],
    np.nan,
)

X = feature_df.to_numpy(dtype=np.float32)
y = df["_local_label"].to_numpy(dtype=np.int32)

INPUT_FEATURES = X.shape[1]

print(f"\nInput features: {INPUT_FEATURES}")
print(f"Total samples : {len(y)}")

# ============================================================
# 6. STRATIFIED 70/15/15 SPLIT
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=(VAL_SIZE + TEST_SIZE),
    random_state=SEED,
    stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=SEED,
    stratify=y_temp,
)

print("\nSplit sizes:")
print(f"Train: {len(y_train)}")
print(f"Val  : {len(y_val)}")
print(f"Test : {len(y_test)}")

# ============================================================
# 7. TRAIN-ONLY IMPUTATION
# ============================================================

train_medians = np.nanmedian(
    X_train,
    axis=0,
)

train_medians = np.where(
    np.isnan(train_medians),
    0.0,
    train_medians,
)


def impute_with_train_medians(X_input, medians):
    X_output = X_input.copy()

    rows, cols = np.where(
        np.isnan(X_output)
    )

    if len(rows) > 0:
        X_output[rows, cols] = medians[cols]

    return X_output


X_train = impute_with_train_medians(
    X_train,
    train_medians,
)

X_val = impute_with_train_medians(
    X_val,
    train_medians,
)

X_test = impute_with_train_medians(
    X_test,
    train_medians,
)

# ============================================================
# 8. TRAIN-ONLY STANDARDIZATION
# ============================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
).astype(np.float32)

X_val = scaler.transform(
    X_val
).astype(np.float32)

X_test = scaler.transform(
    X_test
).astype(np.float32)

# ============================================================
# 9. VERIFY SPLITS
# ============================================================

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
# 12. BUILD CLIENT 4 TRANSFORMER
# ============================================================

tf.keras.backend.clear_session()

inputs = tf.keras.Input(
    shape=(INPUT_FEATURES, 1),
    name="input",
)

# ------------------------------------------------------------
# Scalar feature -> D_MODEL-dimensional token representation
# ------------------------------------------------------------

x = tf.keras.layers.Dense(
    D_MODEL,
    activation=None,
    name="feature_projection",
)(inputs)

# ------------------------------------------------------------
# Add feature identity information.
#
# This lets the Transformer distinguish, for example,
# feature 1 from feature 20 even when scalar values are similar.
# ------------------------------------------------------------

x = FeatureIdentityEmbedding(
    num_features=INPUT_FEATURES,
    embedding_dim=D_MODEL,
    name="feature_identity_embedding",
)(x)

# ============================================================
# Transformer block
# ============================================================

# ------------------------------------------------------------
# Multi-head self-attention
# ------------------------------------------------------------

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

# Residual connection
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

# ------------------------------------------------------------
# Feed-forward network
# ------------------------------------------------------------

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

# Residual connection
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

# ============================================================
# Pool feature tokens
# ============================================================

x = tf.keras.layers.GlobalAveragePooling1D(
    name="private_gap",
)(x)

# ============================================================
# Private dense representation
# ============================================================

x = tf.keras.layers.Dense(
    32,
    activation="relu",
    name="private_dense_32",
)(x)

x = tf.keras.layers.Dropout(
    0.25,
    name="private_dropout",
)(x)

# ============================================================
# Private adapter
# ============================================================

x = tf.keras.layers.Dense(
    PRIVATE_ADAPTER_DIM,
    activation="relu",
    name="private_adapter",
)(x)

# ============================================================
# Local interface
#
# This is the Standalone counterpart of the PFTL
# shared_dense layer.
# ============================================================

x = tf.keras.layers.Dense(
    INTERFACE_DIM,
    activation="relu",
    name="local_interface",
)(x)

# ============================================================
# Private classifier - LOGITS
# ============================================================

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation=None,
    name="clf",
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="standalone_client4_transformer",
)

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE,
    clipnorm=1.0,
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
        tf.keras.metrics.SparseCategoricalAccuracy(
            name="accuracy"
        )
    ],
)

model.summary()

TOTAL_PARAMETERS = model.count_params()

print(
    f"\nTotal parameters: "
    f"{TOTAL_PARAMETERS:,}"
)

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
# 14. TRAIN FOR EXACTLY 30 EPOCHS
# ============================================================

epoch_records = []

training_start = time.perf_counter()

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.perf_counter()

    history = model.fit(
        X_train_tf,
        y_train,
        validation_data=(
            X_val_tf,
            y_val,
        ),
        epochs=1,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=0,
    )

    epoch_time = (
        time.perf_counter()
        - epoch_start
    )

    # --------------------------------------------------------
    # TRAIN metrics
    # --------------------------------------------------------

    train_logits = model.predict(
        X_train_tf,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    train_metrics = calculate_metrics(
        y_train,
        train_logits,
    )

    # --------------------------------------------------------
    # VALIDATION metrics
    # --------------------------------------------------------

    val_logits = model.predict(
        X_val_tf,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    val_metrics = calculate_metrics(
        y_val,
        val_logits,
    )

    record = {
        "client_id": CLIENT_ID,
        "method": METHOD,
        "architecture": ARCHITECTURE,
        "seed": SEED,
        "epoch": epoch,

        "train_loss":
            float(history.history["loss"][0]),

        "train_accuracy":
            float(train_metrics["accuracy"]),

        "train_macro_precision":
            float(train_metrics["macro_precision"]),

        "train_macro_recall":
            float(train_metrics["macro_recall"]),

        "train_macro_f1":
            float(train_metrics["macro_f1"]),

        "val_loss":
            float(history.history["val_loss"][0]),

        "val_accuracy":
            float(val_metrics["accuracy"]),

        "val_macro_precision":
            float(val_metrics["macro_precision"]),

        "val_macro_recall":
            float(val_metrics["macro_recall"]),

        "val_macro_f1":
            float(val_metrics["macro_f1"]),

        "epoch_time_sec":
            float(epoch_time),
    }

    epoch_records.append(record)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss={record['train_loss']:.4f} | "
        f"Train F1={record['train_macro_f1']:.4f} | "
        f"Val Loss={record['val_loss']:.4f} | "
        f"Val F1={record['val_macro_f1']:.4f} | "
        f"Time={epoch_time:.3f}s"
    )

training_time_sec = (
    time.perf_counter()
    - training_start
)

epoch_df = pd.DataFrame(
    epoch_records
)

epoch_metrics_path = os.path.join(
    SEED_DIR,
    "epoch_metrics.csv",
)

epoch_df.to_csv(
    epoch_metrics_path,
    index=False,
)

# ============================================================
# 15. FINAL TEST EVALUATION
# ============================================================

test_loss = float(
    model.evaluate(
        X_test_tf,
        y_test,
        batch_size=BATCH_SIZE,
        verbose=0,
    )[0]
)

test_logits = model.predict(
    X_test_tf,
    batch_size=BATCH_SIZE,
    verbose=0,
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

    "epochs": EPOCHS,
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

    # Standalone = no communication.
    "communication_rounds": 0,
    "payload_per_round_bytes": 0,
    "upload_bytes": 0,
    "download_bytes": 0,
    "total_communication_bytes": 0,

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

model.save(model_path)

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

    "epochs": EPOCHS,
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
        "Adapter(8)-Interface(8)-Dense(3 logits)"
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

    "communication_rounds": 0,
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