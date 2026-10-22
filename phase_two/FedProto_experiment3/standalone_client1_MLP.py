#!/usr/bin/env python3.10

"""
Standalone Client 1 — MLP
=========================

Architectural Heterogeneity Experiment

Architecture:
    Private MLP Encoder
        -> Private Adapter Dense(8)
        -> Local Interface Dense(8)
        -> Private Classifier

Standalone baseline:
    - No server communication
    - No federated aggregation
    - No gamma blending
    - No validation gate
    - No prototype sharing

The local Interface Dense(8) occupies the same architectural
position that becomes the federated shared layer in PFTL.

This lightweight version saves:
    1. Final test metrics
    2. Training time
    3. Model parameter count
    4. Communication/payload information
    5. Seed information
"""

# ============================================================
# Imports
# ============================================================

import os
import random
import time
from pathlib import Path


# ============================================================
# Reproducibility
# ============================================================

SEED = 45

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
# Experiment settings
# ============================================================

CLIENT_ID = "client1"
METHOD = "Standalone"
ARCHITECTURE = "MLP"

NUM_EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.001

PRIVATE_DIM = 8
HIDDEN_DIM = 8

CLIP_NORM = 1.0

TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.15 / (1.0 - TEST_SIZE)


# ============================================================
# Communication settings
#
# Standalone has NO communication.
# These columns are included so the output format matches
# the future PFTL/FedGH/AlignFed experiments.
# ============================================================

NUM_COMMUNICATION_ROUNDS = 0

PAYLOAD_PER_ROUND_BYTES = 0

UPLOAD_BYTES = 0
DOWNLOAD_BYTES = 0

TOTAL_COMMUNICATION_BYTES = 0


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
    / "ton_iot_client01.csv"
)


# ============================================================
# Output directory
# ============================================================

OUT_DIR = (
    BASE_DIR
    / "standalone_logs"
    / "client1_mlp"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Seed-specific output file
#
# IMPORTANT:
# Seed 124 will not overwrite seed 123.
# ============================================================

FINAL_METRICS_CSV = (
    OUT_DIR
    / f"{CLIENT_ID}_standalone_seed_{SEED}_final_metrics.csv"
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
    name: idx
    for idx, name in enumerate(CLASS_NAMES)
}


# ============================================================
# Load data
# ============================================================

def load_data():

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {CSV_PATH}"
        )

    print()
    print(f"Loading dataset: {CSV_PATH}")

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

    # --------------------------------------------------------
    # Check label column
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Check unexpected labels
    # --------------------------------------------------------

    unknown = sorted(
        set(labels.unique())
        - set(CLASS_NAMES)
    )

    if unknown:
        raise ValueError(
            f"Unexpected labels: {unknown}"
        )

    # --------------------------------------------------------
    # Require aligned 10-class label space
    # --------------------------------------------------------

    missing = sorted(
        set(CLASS_NAMES)
        - set(labels.unique())
    )

    if missing:
        raise ValueError(
            "Aligned-label experiment requires "
            f"all 10 classes. Missing: {missing}"
        )

    # --------------------------------------------------------
    # Convert labels to IDs
    # --------------------------------------------------------

    y = (
        labels
        .map(CLASS_TO_ID)
        .astype(np.int32)
        .to_numpy()
    )

    # --------------------------------------------------------
    # Remove metadata/non-predictive columns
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
                c
                for c in excluded
                if c in df.columns
            ],
            errors="ignore",
        )
        .select_dtypes(include=[np.number])
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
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

    print()
    print("Dataset information")
    print("-" * 70)

    print(
        f"Samples:  {len(y)}"
    )

    print(
        f"Features: {X.shape[1]}"
    )

    print(
        f"Classes:  {len(np.unique(y))}"
    )

    print()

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
    # Fit only on training data.
    # ========================================================

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X[train_idx]
    ).astype(np.float32)

    X_val = scaler.transform(
        X[val_idx]
    ).astype(np.float32)

    X_test = scaler.transform(
        X[test_idx]
    ).astype(np.float32)

    # --------------------------------------------------------
    # MLP uses 2-D input:
    #
    # (samples, features)
    #
    # No np.newaxis.
    # --------------------------------------------------------

    y_train = (
        y[train_idx]
        .astype(np.int32)
    )

    y_val = (
        y[val_idx]
        .astype(np.int32)
    )

    y_test = (
        y[test_idx]
        .astype(np.int32)
    )

    # ========================================================
    # Class weights
    # ========================================================

    classes = np.unique(
        y_train
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    class_weight = {
        int(c): float(w)
        for c, w in zip(
            classes,
            weights,
        )
    }

    print("Split information")
    print("-" * 70)

    print(
        f"Train: {len(y_train)}"
    )

    print(
        f"Val:   {len(y_val)}"
    )

    print(
        f"Test:  {len(y_test)}"
    )

    print(
        f"Input shape: {X_train.shape}"
    )

    print()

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
# Client 1 MLP model
# ============================================================

def build_model(
    input_shape,
    num_classes,
):

    """
    Client 1:

        Input
          ↓
        Private Dense(64)
          ↓
        BatchNorm
          ↓
        Dropout
          ↓
        Private Dense(32)
          ↓
        Private Adapter Dense(8)
          ↓
        Local Interface Dense(8)
          ↓
        Private Classifier

    In PFTL, only the Interface Dense(8) position
    becomes federated.
    """

    inputs = layers.Input(
        shape=input_shape,
        name="input",
    )

    # ========================================================
    # Private MLP encoder
    # ========================================================

    x = layers.Dense(
        64,
        activation="relu",
        name="private_mlp_dense1",
    )(inputs)

    x = layers.BatchNormalization(
        name="private_mlp_bn1",
    )(x)

    x = layers.Dropout(
        0.25,
        name="private_mlp_dropout1",
    )(x)

    x = layers.Dense(
        32,
        activation="relu",
        name="private_mlp_dense2",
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
    # Common interface
    #
    # Standalone:
    #     local
    #
    # PFTL:
    #     federated/shared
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

    model = models.Model(
        inputs=inputs,
        outputs=logits,
        name="Standalone_Client1_MLP",
    )

    return model


# ============================================================
# Final test evaluation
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

    predictions = np.argmax(
        logits,
        axis=1,
    )

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    # --------------------------------------------------------
    # Macro metrics
    # --------------------------------------------------------

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    # --------------------------------------------------------
    # Weighted metrics
    # --------------------------------------------------------

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        y_test,
        predictions,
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

    print()
    print("=" * 80)

    print(
        "CLIENT 1 — STANDALONE MLP"
    )

    print("=" * 80)

    print(
        f"Method:       {METHOD}"
    )

    print(
        f"Client:       {CLIENT_ID}"
    )

    print(
        f"Architecture: {ARCHITECTURE}"
    )

    print(
        f"Seed:         {SEED}"
    )

    print(
        f"Epochs:       {NUM_EPOCHS}"
    )

    print(
        f"Batch size:   {BATCH_SIZE}"
    )

    print(
        f"LR:           {LEARNING_RATE}"
    )

    print()

    print(
        "Architecture: "
        "Dense(64) -> "
        "Dense(32) -> "
        "Private Adapter(8) -> "
        "Interface(8) -> "
        "Private Classifier"
    )

    print("=" * 80)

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
        ),
        num_classes=len(
            CLASS_NAMES
        ),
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

    # ========================================================
    # Model information
    # ========================================================

    model.summary()

    TOTAL_PARAMETERS = int(
        model.count_params()
    )

    print()
    print(
        f"Total parameters: {TOTAL_PARAMETERS:,}"
    )
    print()

    # ========================================================
    # TRAINING TIME
    #
    # Only model.fit() is timed.
    #
    # Data loading, preprocessing and final test evaluation
    # are not included.
    # ========================================================

    print("=" * 80)
    print("START TRAINING")
    print("=" * 80)

    start_time = time.perf_counter()

    model.fit(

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

        verbose=2,
    )

    training_time_sec = (
        time.perf_counter()
        - start_time
    )

    # ========================================================
    # Final test evaluation
    # ========================================================

    print()
    print("=" * 80)
    print("FINAL TEST EVALUATION")
    print("=" * 80)

    test_metrics = evaluate_test(
        model,
        X_test,
        y_test,
    )

    # ========================================================
    # Final result for this seed
    # ========================================================

    final_row = {

        # ----------------------------------------------------
        # Identity
        # ----------------------------------------------------

        "client_id":
            CLIENT_ID,

        "method":
            METHOD,

        "architecture":
            ARCHITECTURE,

        "seed":
            SEED,

        # ----------------------------------------------------
        # Dataset
        # ----------------------------------------------------

        "samples_train":
            len(y_train),

        "samples_val":
            len(y_val),

        "samples_test":
            len(y_test),

        "input_features":
            int(X_train.shape[1]),

        "num_classes":
            len(CLASS_NAMES),

        # ----------------------------------------------------
        # Training configuration
        # ----------------------------------------------------

        "epochs":
            NUM_EPOCHS,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        # ----------------------------------------------------
        # Architecture
        # ----------------------------------------------------

        "private_adapter_dim":
            PRIVATE_DIM,

        "interface_dim":
            HIDDEN_DIM,

        "total_parameters":
            TOTAL_PARAMETERS,

        # ----------------------------------------------------
        # Time
        # ----------------------------------------------------

        "training_time_sec":
            float(training_time_sec),

        # ----------------------------------------------------
        # Communication / payload
        #
        # Standalone = 0
        # ----------------------------------------------------

        "communication_rounds":
            NUM_COMMUNICATION_ROUNDS,

        "payload_per_round_bytes":
            PAYLOAD_PER_ROUND_BYTES,

        "upload_bytes":
            UPLOAD_BYTES,

        "download_bytes":
            DOWNLOAD_BYTES,

        "total_communication_bytes":
            TOTAL_COMMUNICATION_BYTES,

        # ----------------------------------------------------
        # Final test metrics
        # ----------------------------------------------------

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

    # ========================================================
    # Save
    # ========================================================

    pd.DataFrame(
        [final_row]
    ).to_csv(
        FINAL_METRICS_CSV,
        index=False,
    )

    # ========================================================
    # Print final results
    # ========================================================

    print()
    print("=" * 80)
    print("FINAL STANDALONE RESULTS")
    print("=" * 80)

    print(
        f"Client:                  {CLIENT_ID}"
    )

    print(
        f"Method:                  {METHOD}"
    )

    print(
        f"Architecture:            {ARCHITECTURE}"
    )

    print(
        f"Seed:                    {SEED}"
    )

    print("-" * 80)

    print(
        f"Test Accuracy:           "
        f"{test_metrics['accuracy']:.6f}"
    )

    print(
        f"Test Macro-Precision:    "
        f"{test_metrics['macro_precision']:.6f}"
    )

    print(
        f"Test Macro-Recall:       "
        f"{test_metrics['macro_recall']:.6f}"
    )

    print(
        f"Test Macro-F1:           "
        f"{test_metrics['macro_f1']:.6f}"
    )

    print(
        f"Test Weighted-Precision: "
        f"{test_metrics['weighted_precision']:.6f}"
    )

    print(
        f"Test Weighted-Recall:    "
        f"{test_metrics['weighted_recall']:.6f}"
    )

    print(
        f"Test Weighted-F1:        "
        f"{test_metrics['weighted_f1']:.6f}"
    )

    print("-" * 80)

    print(
        f"Training time:           "
        f"{training_time_sec:.2f} sec"
    )

    print(
        f"Total parameters:        "
        f"{TOTAL_PARAMETERS:,}"
    )

    print("-" * 80)

    print(
        f"Communication rounds:    "
        f"{NUM_COMMUNICATION_ROUNDS}"
    )

    print(
        f"Payload per round:       "
        f"{PAYLOAD_PER_ROUND_BYTES} bytes"
    )

    print(
        f"Upload:                  "
        f"{UPLOAD_BYTES} bytes"
    )

    print(
        f"Download:                "
        f"{DOWNLOAD_BYTES} bytes"
    )

    print(
        f"Total communication:     "
        f"{TOTAL_COMMUNICATION_BYTES} bytes"
    )

    print("=" * 80)

    print(
        f"Saved to:\n{FINAL_METRICS_CSV}"
    )

    print("=" * 80)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()