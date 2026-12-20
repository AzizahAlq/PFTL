#!/usr/bin/env python3.10

"""
Standalone Client 2 — 1D-CNN
=============================

Architecture:
    Conv1D(32)
        -> BatchNormalization
        -> MaxPooling1D
        -> Dropout
        -> Conv1D(64)
        -> BatchNormalization
        -> GlobalAveragePooling1D
        -> Private Adapter Dense(8)
        -> Local Interface Dense(8)
        -> Private Classifier

Standalone:
    - No server communication
    - No federated aggregation
    - No validation gate
    - No gamma blending
    - No prototype sharing

IMPORTANT:
    All seeds are saved in ONE CSV:

    client2_standalone_final_metrics.csv

    Each seed = one row.

    If the same seed is run again, the old row for that seed
    is replaced by the new result instead of duplicated.
"""

# ============================================================
# Imports
# ============================================================

import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
import random
import time
from pathlib import Path


# ============================================================
# Reproducibility
# ============================================================

SEEDS = fp.SEEDS
SEED = int(os.getenv('SEED','32'))

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

random.seed(SEED)

import numpy as np

np.random.seed(SEED)

import pandas as pd
import tensorflow as tf

tf.keras.utils.set_random_seed(SEED)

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

CLIENT_ID = 'client2'
ARCHITECTURE = "1D-CNN"

NUM_EPOCHS = int(os.getenv('NUM_ROUNDS','50'))
BATCH_SIZE = 128
LEARNING_RATE = 0.001

PRIVATE_DIM = 8
INTERFACE_DIM = 8

CLIP_NORM = 1.0

TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.15 / (1.0 - TEST_SIZE)


# ============================================================
# Paths
# ============================================================

BASE_DIR = fp.EXP

DATA_DIR = fp.DATA

CSV_PATH = (
    fp.dataset_path('client2')
)


# ============================================================
# Output
# ============================================================

OUT_DIR = fp.output_dir('Standalone','client2')

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# ONE CSV FOR ALL SEEDS
# ============================================================

FINAL_METRICS_CSV = (
    OUT_DIR/'final_test_all_seeds.csv'
)


# ============================================================
# Labels
# ============================================================

LABEL_COL = 'Attack'

CLASS_NAMES = fp.CLASSES

CLASS_TO_ID = {name:i for i,name in enumerate(fp.CLASSES)}


# ============================================================
# Load data
# ============================================================

def load_data():
    a=fp.load_data(CLIENT_ID,OUT_DIR)
    return (*a[:6],a[7])


# ============================================================
# Client 2 — CNN
# ============================================================

def build_model(
    input_shape,
    num_classes,
):

    """
    Client 2:

    Input
      ↓
    Conv1D(32)
      ↓
    BatchNorm
      ↓
    MaxPooling
      ↓
    Dropout
      ↓
    Conv1D(64)
      ↓
    BatchNorm
      ↓
    GlobalAveragePooling
      ↓
    Private Adapter Dense(8)
      ↓
    Interface Dense(8)
      ↓
    Private Classifier

    Standalone:
        Interface is local.

    PFTL:
        Same interface position becomes shared.
    """

    inputs = layers.Input(
        shape=input_shape,
        name="input",
    )

    # ========================================================
    # Private CNN encoder — layer 1
    # ========================================================

    x = layers.Conv1D(

        filters=32,

        kernel_size=3,

        padding="valid",

        activation="relu",

        name="private_conv1",

    )(inputs)

    x = layers.BatchNormalization(
        name="private_bn1"
    )(x)

    x = layers.MaxPooling1D(

        pool_size=2,

        name="private_pool1",

    )(x)

    x = layers.Dropout(

        0.25,

        name="private_dropout1",

    )(x)

    # ========================================================
    # Private CNN encoder — layer 2
    # ========================================================

    x = layers.Conv1D(

        filters=64,

        kernel_size=3,

        padding="valid",

        activation="relu",

        name="private_conv2",

    )(x)

    x = layers.BatchNormalization(
        name="private_bn2"
    )(x)

    x = layers.GlobalAveragePooling1D(
        name="private_global_average_pool"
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
    # Interface Dense(8)
    #
    # Local in Standalone
    # Shared in PFTL
    # ========================================================

    x = layers.Dense(

        INTERFACE_DIM,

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

        name="Standalone_Client2_CNN",
    )

    return model


# ============================================================
# Evaluation
# ============================================================

def evaluate(
    model,
    X,
    y,
):

    logits = model.predict(

        X,

        batch_size=BATCH_SIZE,

        verbose=0,
    )

    predictions = np.argmax(
        logits,
        axis=1,
    )

    # ========================================================
    # Accuracy
    # ========================================================

    accuracy = accuracy_score(
        y,
        predictions,
    )

    # ========================================================
    # Macro metrics
    # ========================================================

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(

        y,

        predictions,

        average="macro",

        zero_division=0,
    )

    # ========================================================
    # Weighted metrics
    # ========================================================

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(

        y,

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
# Save result
#
# All seeds go into ONE CSV.
#
# If the same seed already exists, replace it.
# ============================================================

def save_result(
    final_row,
):

    new_result = pd.DataFrame(
        [final_row]
    )

    # --------------------------------------------------------
    # Existing file
    # --------------------------------------------------------

    if FINAL_METRICS_CSV.exists():

        existing = pd.read_csv(
            FINAL_METRICS_CSV
        )

        # ----------------------------------------------------
        # Remove same seed if it already exists
        #
        # This prevents:
        #
        # 123
        # 308
        # 308  <- duplicate
        #
        # Instead the latest seed-308 result replaces the old.
        # ----------------------------------------------------

        if "seed" in existing.columns:

            existing = existing[
                existing["seed"] != SEED
            ].copy()

        # ----------------------------------------------------
        # Combine
        # ----------------------------------------------------

        combined = pd.concat(
            [
                existing,
                new_result,
            ],
            ignore_index=True,
        )

    else:

        combined = new_result

    # --------------------------------------------------------
    # Sort seeds
    # --------------------------------------------------------

    if "seed" in combined.columns:

        combined = combined.sort_values(
            by="seed"
        ).reset_index(
            drop=True
        )

    # --------------------------------------------------------
    # Save ONE CSV
    # --------------------------------------------------------

    temp_path = FINAL_METRICS_CSV.with_suffix(".tmp")
    combined.to_csv(temp_path, index=False)
    os.replace(temp_path, FINAL_METRICS_CSV)

    return combined


# ============================================================
# Main
# ============================================================

def main():

    print()
    print("=" * 80)
    print("CLIENT 2 — STANDALONE 1D-CNN")
    print("=" * 80)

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
        "Conv1D(32) -> "
        "Conv1D(64) -> "
        "Private Adapter(8) -> "
        "Interface(8) -> "
        "Classifier"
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
            X_train.shape[2],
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

            learning_rate=
                LEARNING_RATE,

            clipnorm=
                CLIP_NORM,
        ),

        loss=
            tf.keras.losses
            .SparseCategoricalCrossentropy(
                from_logits=True
            ),

        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    # ========================================================
    # Model summary
    # ========================================================

    model.summary()

    TOTAL_PARAMETERS = int(
        model.count_params()
    )

    print()
    print(
        f"Total parameters: "
        f"{TOTAL_PARAMETERS:,}"
    )

    print()

    # ========================================================
    # Training
    #
    # Time ONLY model.fit()
    # ========================================================

    print("=" * 80)
    print("START TRAINING")
    print("=" * 80)

    start_time = (
        time.perf_counter()
    )

    model.fit(

        X_train,

        y_train,

        validation_data=(
            X_val,
            y_val,
        ),

        epochs=
            NUM_EPOCHS,

        batch_size=
            BATCH_SIZE,

        class_weight=
            class_weight,

        shuffle=True,

        verbose=2,
    )

    total_training_time_sec = (
        time.perf_counter()
        - start_time
    )

    # ========================================================
    # Validation metrics
    # ========================================================

    print()
    print("=" * 80)
    print("FINAL VALIDATION EVALUATION")
    print("=" * 80)

    val_metrics = evaluate(
        model,
        X_val,
        y_val,
    )

    # ========================================================
    # Test metrics
    # ========================================================

    print()
    print("=" * 80)
    print("FINAL TEST EVALUATION")
    print("=" * 80)

    test_metrics = evaluate(
        model,
        X_test,
        y_test,
    )

    # ========================================================
    # Final row
    #
    # Same overall format as Client 1.
    #
    # Only architecture-specific fields differ:
    #
    # Client 1:
    #     encoder_dense1
    #     encoder_dense2
    #
    # Client 2:
    #     conv1_filters
    #     conv2_filters
    # ========================================================

    final_row = {

        "client_id":
            CLIENT_ID,

        "method": "Standalone",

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
            int(
                X_train.shape[1]
            ),

        # ----------------------------------------------------
        # CNN encoder
        # ----------------------------------------------------

        "conv1_filters":
            32,

        "conv2_filters":
            64,

        # ----------------------------------------------------
        # Adapter / interface
        # ----------------------------------------------------

        "private_adapter_dim":
            PRIVATE_DIM,

        "interface_dim":
            INTERFACE_DIM,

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

        "total_parameters":
            TOTAL_PARAMETERS,

        "communication_rounds": 0,
        "payload_per_round_bytes": 0,
        "upload_bytes": 0,
        "download_bytes": 0,
        "total_communication_bytes": 0,

        "total_training_time_sec":
            float(
                total_training_time_sec
            ),

        # ====================================================
        # Validation metrics
        # ====================================================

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

        "val_weighted_precision":
            val_metrics[
                "weighted_precision"
            ],

        "val_weighted_recall":
            val_metrics[
                "weighted_recall"
            ],

        "val_weighted_f1":
            val_metrics[
                "weighted_f1"
            ],

        # ====================================================
        # Test metrics
        # ====================================================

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

    # ========================================================
    # Save
    # ========================================================

    all_results = save_result(
        final_row
    )

    # ========================================================
    # Print current seed result
    # ========================================================

    print()
    print("=" * 80)
    print("FINAL STANDALONE RESULTS")
    print("=" * 80)

    print(
        f"Client:                  "
        f"{CLIENT_ID}"
    )

    print(
        f"Architecture:            "
        f"{ARCHITECTURE}"
    )

    print(
        f"Seed:                    "
        f"{SEED}"
    )

    print("-" * 80)

    print("VALIDATION")

    print(
        f"Accuracy:                "
        f"{val_metrics['accuracy']:.6f}"
    )

    print(
        f"Macro-Precision:         "
        f"{val_metrics['macro_precision']:.6f}"
    )

    print(
        f"Macro-Recall:            "
        f"{val_metrics['macro_recall']:.6f}"
    )

    print(
        f"Macro-F1:                "
        f"{val_metrics['macro_f1']:.6f}"
    )

    print(
        f"Weighted-Precision:      "
        f"{val_metrics['weighted_precision']:.6f}"
    )

    print(
        f"Weighted-Recall:         "
        f"{val_metrics['weighted_recall']:.6f}"
    )

    print(
        f"Weighted-F1:             "
        f"{val_metrics['weighted_f1']:.6f}"
    )

    print("-" * 80)

    print("TEST")

    print(
        f"Accuracy:                "
        f"{test_metrics['accuracy']:.6f}"
    )

    print(
        f"Macro-Precision:         "
        f"{test_metrics['macro_precision']:.6f}"
    )

    print(
        f"Macro-Recall:            "
        f"{test_metrics['macro_recall']:.6f}"
    )

    print(
        f"Macro-F1:                "
        f"{test_metrics['macro_f1']:.6f}"
    )

    print(
        f"Weighted-Precision:      "
        f"{test_metrics['weighted_precision']:.6f}"
    )

    print(
        f"Weighted-Recall:         "
        f"{test_metrics['weighted_recall']:.6f}"
    )

    print(
        f"Weighted-F1:             "
        f"{test_metrics['weighted_f1']:.6f}"
    )

    print("-" * 80)

    print(
        f"Training time:           "
        f"{total_training_time_sec:.6f} sec"
    )

    print(
        f"Total parameters:        "
        f"{TOTAL_PARAMETERS:,}"
    )

    print(
        f"Seeds currently saved:   "
        f"{len(all_results)}"
    )

    print("=" * 80)

    print(
        f"All seed results saved to:\n"
        f"{FINAL_METRICS_CSV}"
    )

    print("=" * 80)


# ============================================================
# Entry
# ============================================================

if __name__ == '__main__':
    tf.keras.utils.set_random_seed(SEED)
    main()