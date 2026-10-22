#!/usr/bin/env python3.10

"""
Standalone Client 8 — Transformer
=================================

Private Transformer Encoder
    -> Private Dense(32)
    -> Private Adapter Dense(8)
    -> Local Interface Dense(8)
    -> Private Classifier

Saves:
1. Final test metrics
2. Total training time
3. Epoch-by-epoch training/validation log

IMPORTANT:
The training log is written after every epoch using CSVLogger.
Therefore, if the job stops before epoch 50, completed epoch logs
are still preserved.
"""

import os
import random
import time
from pathlib import Path


# ============================================================
# Reproducibility
# ============================================================

SEED = 101

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import pandas as pd
import tensorflow as tf

tf.random.set_seed(SEED)

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)

from tensorflow.keras import layers, models, optimizers


# ============================================================
# Settings
# ============================================================

CLIENT_ID = "client8"
ARCHITECTURE = "Transformer"

NUM_EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.001

PRIVATE_DIM = 8
HIDDEN_DIM = 8

CLIP_NORM = 1.0

TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.15 / (1.0 - TEST_SIZE)


# ============================================================
# Transformer settings
# ============================================================

EMBED_DIM = 32
NUM_HEADS = 4
KEY_DIM = 8
FF_DIM = 64
TRANSFORMER_DROPOUT = 0.10
NUM_TRANSFORMER_BLOCKS = 1


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/PFTL_Multi_Models"
)

DATA_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/FedProtoVsPFTL"
)

CSV_PATH = (
    DATA_DIR
    / "Multi_class_Datasets"
    / "ton_iot_10_virtual_clients"
    / "ton_iot_client08.csv"
)

OUT_DIR = (
    BASE_DIR
    / "standalone_logs"
    / "client8_transformer"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Seed-specific output files
# ============================================================

FINAL_RESULTS = (
    OUT_DIR
    / f"client8_standalone_final_metrics_seed{SEED}.csv"
)

TRAINING_LOG = (
    OUT_DIR
    / f"client8_standalone_training_log_seed{SEED}.csv"
)


# ============================================================
# Labels
# ============================================================

LABEL_COL = "Attack"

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
    name: i
    for i, name in enumerate(CLASS_NAMES)
}


# ============================================================
# Data
# ============================================================

def load_data():

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {CSV_PATH}"
        )

    print(f"Dataset: {CSV_PATH}")

    df = pd.read_csv(
        CSV_PATH,
        low_memory=False,
    )

    # --------------------------------------------------------
    # Clean column names
    # --------------------------------------------------------

    df.columns = (
        df.columns
        .astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Label column '{LABEL_COL}' not found."
        )

    # --------------------------------------------------------
    # Clean labels
    # --------------------------------------------------------

    labels = (
        df[LABEL_COL]
        .astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.replace("�", "-", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    unknown = sorted(
        set(labels.unique()) - set(CLASS_NAMES)
    )

    if unknown:
        raise ValueError(
            f"Unexpected labels: {unknown}"
        )

    missing = sorted(
        set(CLASS_NAMES) - set(labels.unique())
    )

    if missing:
        raise ValueError(
            f"Missing classes: {missing}"
        )

    y = (
        labels
        .map(CLASS_TO_ID)
        .astype(np.int32)
        .to_numpy()
    )

    # --------------------------------------------------------
    # Remove label-related columns
    # --------------------------------------------------------

    excluded = {
        LABEL_COL,
        "source_row_id",
        "Label",
        "binary_label",
        "local_label_id",
        "semantic_label",
        "original_label",
    }

    Xdf = (
        df.drop(
            columns=[
                c for c in excluded
                if c in df.columns
            ],
            errors="ignore",
        )
        .select_dtypes(include=[np.number])
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    if Xdf.shape[1] == 0:
        raise ValueError(
            "No numeric features remained."
        )

    X = Xdf.to_numpy(
        dtype=np.float32
    )

    idx = np.arange(
        len(y),
        dtype=np.int64,
    )

    # ========================================================
    # Train / test split
    # ========================================================

    train_idx, test_idx = train_test_split(
        idx,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )

    # ========================================================
    # Train / validation split
    # ========================================================

    train_idx, val_idx = train_test_split(
        train_idx,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=SEED,
        stratify=y[train_idx],
    )

    # ========================================================
    # Standardization
    #
    # Fit ONLY on training data.
    # ========================================================

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X[train_idx]
    )

    X_val = scaler.transform(
        X[val_idx]
    )

    X_test = scaler.transform(
        X[test_idx]
    )

    # ========================================================
    # Transformer input
    #
    # Each feature is treated as one token.
    #
    # Original:
    #     (samples, features)
    #
    # Transformer:
    #     (samples, features, 1)
    # ========================================================

    X_train = (
        X_train[..., np.newaxis]
        .astype(np.float32)
    )

    X_val = (
        X_val[..., np.newaxis]
        .astype(np.float32)
    )

    X_test = (
        X_test[..., np.newaxis]
        .astype(np.float32)
    )

    y_train = y[train_idx].astype(np.int32)
    y_val = y[val_idx].astype(np.int32)
    y_test = y[test_idx].astype(np.int32)

    # ========================================================
    # Class weights
    # ========================================================

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    class_weight = {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }

    print(
        f"Train={len(y_train)}, "
        f"Val={len(y_val)}, "
        f"Test={len(y_test)}"
    )

    print(
        f"Input shape: {X_train.shape}"
    )

    print(
        f"Number of features: {X_train.shape[1]}"
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        class_weight,
    )


# ============================================================
# Feature identity embedding
# ============================================================

class FeatureIdentityEmbedding(layers.Layer):
    """
    Learned identity vector for each fixed IDS feature.
    """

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


# ============================================================
# Transformer block
# ============================================================

def transformer_block(
    x,
    block_id,
):

    # --------------------------------------------------------
    # Multi-head self-attention
    # --------------------------------------------------------

    attention = layers.MultiHeadAttention(
        num_heads=NUM_HEADS,
        key_dim=KEY_DIM,
        dropout=TRANSFORMER_DROPOUT,
        name=f"private_multihead_attention_{block_id}",
    )(
        x,
        x,
    )

    attention = layers.Dropout(
        TRANSFORMER_DROPOUT,
        name=f"private_attention_dropout_{block_id}",
    )(attention)

    # --------------------------------------------------------
    # Attention residual connection
    # --------------------------------------------------------

    x = layers.Add(
        name=f"private_attention_residual_{block_id}"
    )(
        [
            x,
            attention,
        ]
    )

    x = layers.LayerNormalization(
        epsilon=1e-6,
        name=f"private_attention_norm_{block_id}",
    )(x)

    # --------------------------------------------------------
    # Feed-forward network
    # --------------------------------------------------------

    ff = layers.Dense(
        FF_DIM,
        activation="gelu",
        name=f"private_transformer_ff1_{block_id}",
    )(x)

    ff = layers.Dropout(
        TRANSFORMER_DROPOUT,
        name=f"private_transformer_ff_dropout_{block_id}",
    )(ff)

    ff = layers.Dense(
        EMBED_DIM,
        activation=None,
        name=f"private_transformer_ff2_{block_id}",
    )(ff)

    # --------------------------------------------------------
    # FF residual connection
    # --------------------------------------------------------

    x = layers.Add(
        name=f"private_ff_residual_{block_id}"
    )(
        [
            x,
            ff,
        ]
    )

    x = layers.LayerNormalization(
        epsilon=1e-6,
        name=f"private_ff_norm_{block_id}",
    )(x)

    return x


# ============================================================
# Transformer model
# ============================================================

def build_model(
    input_shape,
    num_classes,
):

    inputs = layers.Input(
        shape=input_shape,
        name="input",
    )

    # ========================================================
    # Feature projection
    #
    # Each scalar IDS feature becomes a 32-D token.
    # ========================================================

    x = layers.Dense(
        EMBED_DIM,
        activation=None,
        name="private_feature_projection",
    )(inputs)

    # ========================================================
    # Feature identity
    # ========================================================

    x = FeatureIdentityEmbedding(
        num_features=input_shape[0],
        embed_dim=EMBED_DIM,
        name="private_feature_identity",
    )(x)

    # ========================================================
    # Private Transformer encoder
    # ========================================================

    for block_id in range(
        1,
        NUM_TRANSFORMER_BLOCKS + 1,
    ):

        x = transformer_block(
            x,
            block_id,
        )

    # ========================================================
    # Pool Transformer tokens
    # ========================================================

    x = layers.GlobalAveragePooling1D(
        name="private_transformer_pool"
    )(x)

    # ========================================================
    # Private representation
    # ========================================================

    x = layers.Dense(
        32,
        activation="relu",
        name="private_transformer_dense",
    )(x)

    x = layers.Dropout(
        0.25,
        name="private_transformer_dropout",
    )(x)

    # ========================================================
    # Private adapter
    # ========================================================

    x = layers.Dense(
        PRIVATE_DIM,
        activation="relu",
        name="private_adapter",
    )(x)

    # ========================================================
    # Interface
    #
    # Standalone:
    #     local only
    #
    # PFTL:
    #     this Dense(8) becomes the shared interface
    # ========================================================

    x = layers.Dense(
        HIDDEN_DIM,
        activation="relu",
        name="shared_interface",
    )(x)

    # ========================================================
    # Private classifier
    # ========================================================

    logits = layers.Dense(
        num_classes,
        activation=None,
        name="local_classifier_logits",
    )(x)

    return models.Model(
        inputs=inputs,
        outputs=logits,
        name="Standalone_Client8_Transformer",
    )


# ============================================================
# Test evaluation
# ============================================================

def evaluate_test(
    model,
    X_test,
    y_test,
):

    logits = model.predict(
        X_test,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    pred = np.argmax(
        logits,
        axis=1,
    )

    accuracy = accuracy_score(
        y_test,
        pred,
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
        y_test,
        pred,
        average="macro",
        zero_division=0,
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        y_test,
        pred,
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
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("CLIENT 8 — STANDALONE TRANSFORMER")
    print("=" * 70)

    print(
        "Architecture: "
        "Projection(32) + Feature-ID -> "
        "Transformer x1 (4 heads, FF64) -> "
        "Dense(32) -> "
        "Adapter(8) -> "
        "Interface(8) -> "
        "Classifier"
    )

    print(
        f"Seed={SEED}, "
        f"Epochs={NUM_EPOCHS}, "
        f"Batch={BATCH_SIZE}, "
        f"LR={LEARNING_RATE}"
    )

    print(
        f"Training log: {TRAINING_LOG}"
    )

    print(
        f"Final results: {FINAL_RESULTS}"
    )

    print("=" * 70)

    # ========================================================
    # Load data
    # ========================================================

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        class_weight,
    ) = load_data()

    # ========================================================
    # Build model
    # ========================================================

    model = build_model(
        input_shape=(
            X_train.shape[1],
            X_train.shape[2],
        ),
        num_classes=len(CLASS_NAMES),
    )

    # ========================================================
    # Compile
    # ========================================================

    model.compile(

        optimizer=optimizers.Adam(
            learning_rate=LEARNING_RATE,
            clipnorm=CLIP_NORM,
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

    model.summary()

    print()

    print(
        f"Parameters: "
        f"{model.count_params():,}"
    )

    print()

    # ========================================================
    # CSV LOGGER
    #
    # IMPORTANT:
    # Writes the log after EVERY epoch.
    # ========================================================

    csv_logger = tf.keras.callbacks.CSVLogger(
        filename=str(TRAINING_LOG),
        separator=",",
        append=False,
    )

    # ========================================================
    # Train
    # ========================================================

    print("=" * 70)
    print("START TRAINING")
    print("=" * 70)

    start_time = time.perf_counter()

    history = model.fit(

        X_train,
        y_train,

        validation_data=(
            X_val,
            y_val,
        ),

        epochs=NUM_EPOCHS,

        batch_size=BATCH_SIZE,

        class_weight=class_weight,

        shuffle=True,

        callbacks=[
            csv_logger,
        ],

        verbose=2,
    )

    training_time = (
        time.perf_counter()
        - start_time
    )

    # ========================================================
    # Verify training log
    # ========================================================

    print()
    print("=" * 70)
    print("TRAINING LOG CHECK")
    print("=" * 70)

    if TRAINING_LOG.exists():

        log_df = pd.read_csv(
            TRAINING_LOG
        )

        print(
            f"Training log exists: YES"
        )

        print(
            f"Path: {TRAINING_LOG}"
        )

        print(
            f"Epochs saved: "
            f"{len(log_df)}"
        )

        print(
            f"Columns: "
            f"{list(log_df.columns)}"
        )

    else:

        print(
            "WARNING: Training log was not created."
        )

    # ========================================================
    # Final test
    # ========================================================

    test_metrics = evaluate_test(
        model,
        X_test,
        y_test,
    )

    # ========================================================
    # Save final results
    # ========================================================

    result = {

        "client_id":
            CLIENT_ID,

        "architecture":
            ARCHITECTURE,

        "seed":
            SEED,

        "train_samples":
            len(y_train),

        "val_samples":
            len(y_val),

        "test_samples":
            len(y_test),

        "epochs":
            NUM_EPOCHS,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "transformer_embed_dim":
            EMBED_DIM,

        "transformer_heads":
            NUM_HEADS,

        "transformer_key_dim":
            KEY_DIM,

        "transformer_ff_dim":
            FF_DIM,

        "transformer_blocks":
            NUM_TRANSFORMER_BLOCKS,

        "transformer_dropout":
            TRANSFORMER_DROPOUT,

        "private_adapter_dim":
            PRIVATE_DIM,

        "interface_dim":
            HIDDEN_DIM,

        "parameters":
            model.count_params(),

        "training_time_sec":
            float(training_time),

        "training_time_min":
            float(training_time / 60.0),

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

    pd.DataFrame(
        [result]
    ).to_csv(
        FINAL_RESULTS,
        index=False,
    )

    # ========================================================
    # Final output
    # ========================================================

    print()
    print("=" * 70)
    print("FINAL TEST RESULTS")
    print("=" * 70)

    print(
        f"Client:               "
        f"{CLIENT_ID}"
    )

    print(
        f"Architecture:         "
        f"{ARCHITECTURE}"
    )

    print(
        f"Seed:                 "
        f"{SEED}"
    )

    print(
        f"Accuracy:             "
        f"{test_metrics['accuracy']:.6f}"
    )

    print(
        f"Macro-Precision:      "
        f"{test_metrics['macro_precision']:.6f}"
    )

    print(
        f"Macro-Recall:         "
        f"{test_metrics['macro_recall']:.6f}"
    )

    print(
        f"Macro-F1:             "
        f"{test_metrics['macro_f1']:.6f}"
    )

    print(
        f"Weighted-Precision:   "
        f"{test_metrics['weighted_precision']:.6f}"
    )

    print(
        f"Weighted-Recall:      "
        f"{test_metrics['weighted_recall']:.6f}"
    )

    print(
        f"Weighted-F1:          "
        f"{test_metrics['weighted_f1']:.6f}"
    )

    print(
        f"Training time:        "
        f"{training_time:.2f} seconds"
    )

    print(
        f"Training time:        "
        f"{training_time / 60.0:.2f} minutes"
    )

    print(
        f"Parameters:           "
        f"{model.count_params():,}"
    )

    print("=" * 70)

    print(
        f"Final metrics saved: "
        f"{FINAL_RESULTS}"
    )

    print(
        f"Training log saved:  "
        f"{TRAINING_LOG}"
    )

    # ========================================================
    # Final verification
    # ========================================================

    print()
    print("=" * 70)
    print("FILES")
    print("=" * 70)

    print(
        f"Metrics exists: "
        f"{FINAL_RESULTS.exists()}"
    )

    print(
        f"Log exists:     "
        f"{TRAINING_LOG.exists()}"
    )

    if TRAINING_LOG.exists():

        final_log = pd.read_csv(
            TRAINING_LOG
        )

        print(
            f"Logged epochs:  "
            f"{len(final_log)} / {NUM_EPOCHS}"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()