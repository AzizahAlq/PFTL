import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
# ============================================================
# Standalone - Client 5 (MLP)
# Shared-BENIGN / Disjoint Attack-Label Experiment
#
# Client 5:
#   BENIGN
#   DoS Slowhttptest
#   Web Attack - Brute Force
#
# Architecture:
#   Dense(64, ReLU)
#   -> BatchNormalization
#   -> Dropout(0.25)
#   -> Dense(32, ReLU)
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

CLIENT_ID = "client5"
METHOD = "Standalone"
ARCHITECTURE = "MLP"

SEED = int(os.environ.get("SEED", "123"))
SPLIT_SEED = fp.SPLIT_SEED

DATA_PATH = str(fp.dataset_path(CLIENT_ID))

OUT_DIR = os.environ.get("OUT_DIR", str(fp.OUTPUT/"direct"/METHOD/CLIENT_ID))

SEED_DIR = os.path.join(
    OUT_DIR,
    f"seed_{SEED}"
)

os.makedirs(
    SEED_DIR,
    exist_ok=True
)

EPOCHS = int(os.environ.get("EPOCHS", "50"))
BATCH_SIZE = 128
LEARNING_RATE = 1e-3

PRIVATE_ADAPTER_DIM = 8
INTERFACE_DIM = 8

VAL_SIZE = 0.15
TEST_SIZE = 0.15

CLASS_NAMES = [
    "BENIGN",
    "DoS Slowhttptest",
    "Web Attack - Brute Force",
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
print("Standalone Client 5 - MLP")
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

def print_distribution(
    name,
    labels,
):
    counts = (
        pd.Series(labels)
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
                0
            )
        )

        print(
            f"  {class_id} "
            f"({local_to_label[class_id]}): "
            f"{count}"
        )


print_distribution(
    "TRAIN",
    y_train
)

print_distribution(
    "VALIDATION",
    y_val
)

print_distribution(
    "TEST",
    y_test
)

# ============================================================
# 10. BUILD CLIENT 5 MLP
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
# Local interface
#
# Standalone counterpart of PFTL shared_dense.
# ------------------------------------------------------------

x = tf.keras.layers.Dense(
    INTERFACE_DIM,
    activation="relu",
    name="local_interface",
)(x)

# ------------------------------------------------------------
# Private classifier
# IMPORTANT: logits, not softmax.
# ------------------------------------------------------------

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation=None,
    name="clf",
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="standalone_client5_mlp",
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
        tf.keras.metrics
        .SparseCategoricalAccuracy(
            name="accuracy"
        )
    ],
)

model.summary()

TOTAL_PARAMETERS = (
    model.count_params()
)

print(
    f"\nTotal parameters: "
    f"{TOTAL_PARAMETERS:,}"
)

# ============================================================
# 11. METRIC FUNCTION
# ============================================================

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
            accuracy,

        "macro_precision":
            macro_precision,

        "macro_recall":
            macro_recall,

        "macro_f1":
            macro_f1,

        "weighted_precision":
            weighted_precision,

        "weighted_recall":
            weighted_recall,

        "weighted_f1":
            weighted_f1,

        "predictions":
            y_pred,
    }

# ============================================================
# 12. TRAIN FOR EXACTLY 30 EPOCHS
# ============================================================

epoch_records = []

training_start = (
    time.perf_counter()
)

for epoch in range(
    1,
    EPOCHS + 1
):
    epoch_start = (
        time.perf_counter()
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(
            X_val,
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
    # TRAIN METRICS
    # --------------------------------------------------------

    train_logits = model.predict(
        X_train,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    train_metrics = (
        calculate_metrics(
            y_train,
            train_logits,
        )
    )

    # --------------------------------------------------------
    # VALIDATION METRICS
    # --------------------------------------------------------

    val_logits = model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    val_metrics = (
        calculate_metrics(
            y_val,
            val_logits,
        )
    )

    record = {
        "client_id":
            CLIENT_ID,

        "method":
            METHOD,

        "architecture":
            ARCHITECTURE,

        "seed":
            SEED,

        "epoch":
            epoch,

        "train_loss":
            float(
                history.history[
                    "loss"
                ][0]
            ),

        "train_accuracy":
            float(
                train_metrics[
                    "accuracy"
                ]
            ),

        "train_macro_precision":
            float(
                train_metrics[
                    "macro_precision"
                ]
            ),

        "train_macro_recall":
            float(
                train_metrics[
                    "macro_recall"
                ]
            ),

        "train_macro_f1":
            float(
                train_metrics[
                    "macro_f1"
                ]
            ),

        "val_loss":
            float(
                history.history[
                    "val_loss"
                ][0]
            ),

        "val_accuracy":
            float(
                val_metrics[
                    "accuracy"
                ]
            ),

        "val_macro_precision":
            float(
                val_metrics[
                    "macro_precision"
                ]
            ),

        "val_macro_recall":
            float(
                val_metrics[
                    "macro_recall"
                ]
            ),

        "val_macro_f1":
            float(
                val_metrics[
                    "macro_f1"
                ]
            ),

        "epoch_time_sec":
            float(
                epoch_time
            ),
    }

    epoch_records.append(
        record
    )

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss="
        f"{record['train_loss']:.4f} | "
        f"Train F1="
        f"{record['train_macro_f1']:.4f} | "
        f"Val Loss="
        f"{record['val_loss']:.4f} | "
        f"Val F1="
        f"{record['val_macro_f1']:.4f} | "
        f"Time="
        f"{epoch_time:.3f}s"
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
# 13. FINAL TEST EVALUATION
# ============================================================

test_loss = float(
    model.evaluate(
        X_test,
        y_test,
        batch_size=BATCH_SIZE,
        verbose=0,
    )[0]
)

test_logits = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=0,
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
    "\n" + "=" * 80
)

print(
    "FINAL TEST RESULTS"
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
    f"Training time        : "
    f"{training_time_sec:.3f} sec"
)

# ============================================================
# 14. FINAL METRICS - MASTER SCHEMA
# ============================================================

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
        EPOCHS,

    "batch_size":
        BATCH_SIZE,

    "learning_rate":
        LEARNING_RATE,

    "private_adapter_dim":
        PRIVATE_ADAPTER_DIM,

    "interface_dim":
        INTERFACE_DIM,

    "total_parameters":
        TOTAL_PARAMETERS,

    "training_time_sec":
        training_time_sec,

    # Standalone = no federated communication.
    "communication_rounds":
        0,

    "payload_per_round_bytes":
        0,

    "upload_bytes":
        0,

    "download_bytes":
        0,

    "total_communication_bytes":
        0,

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

final_metrics_path = os.path.join(
    SEED_DIR,
    "final_metrics.csv",
)

final_df.to_csv(
    final_metrics_path,
    index=False,
)

# ============================================================
# 15. PER-CLASS FINAL TEST METRICS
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
        range(NUM_CLASSES)
    ),
    average=None,
    zero_division=0,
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
                local_to_label[
                    class_id
                ],

            "precision":
                precision_per_class[
                    class_id
                ],

            "recall":
                recall_per_class[
                    class_id
                ],

            "f1":
                f1_per_class[
                    class_id
                ],

            "support":
                int(
                    support[
                        class_id
                    ]
                ),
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
# 16. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(
        range(NUM_CLASSES)
    ),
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

cm_df.to_csv(
    cm_path
)

# ============================================================
# 17. SAVE TEST PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame(
    {
        "sample_index":
            np.arange(
                len(y_test)
            ),

        "true_local_id":
            y_test,

        "true_label":
            [
                local_to_label[
                    int(v)
                ]
                for v in y_test
            ],

        "predicted_local_id":
            y_pred,

        "predicted_label":
            [
                local_to_label[
                    int(v)
                ]
                for v in y_pred
            ],

        "prob_BENIGN":
            test_probabilities[
                :, 0
            ],

        "prob_DoS_Slowhttptest":
            test_probabilities[
                :, 1
            ],

        "prob_Web_Attack_Brute_Force":
            test_probabilities[
                :, 2
            ],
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
# 18. SAVE FINAL MODEL
# ============================================================

model_path = os.path.join(
    SEED_DIR,
    "final_model.keras",
)

try:
    model.save(model_path)
    print(f"Model saved: {model_path}")
except ValueError as exc:
    if "NoneType copy mode not allowed" in str(exc):
        print(f"WARNING: Model saving failed: {exc}")
    else:
        raise

# ============================================================
# 19. SAVE RUN CONFIGURATION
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

    "label_mapping":
        label_to_local,

    "global_semantic_mapping": {
        "BENIGN": 0,
        "DoS Slowhttptest": 9,
        "Web Attack - Brute Force": 10,
    },

    "split": {
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15,
    },

    "epochs":
        EPOCHS,

    "batch_size":
        BATCH_SIZE,

    "learning_rate":
        LEARNING_RATE,

    "private_adapter_dim":
        PRIVATE_ADAPTER_DIM,

    "interface_dim":
        INTERFACE_DIM,

    "architecture_details": (
        "Dense(64)-BN-Dropout(0.25)-"
        "Dense(32)-Adapter(8)-Interface(8)-"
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
        "Train-only median imputation + "
        "train-only StandardScaler"
    ),

    "communication_rounds":
        0,
}

config_path = os.path.join(
    SEED_DIR,
    "run_config.json",
)

with open(
    config_path,
    "w"
) as f:
    json.dump(
        config,
        f,
        indent=4,
    )

# ============================================================
# 20. SUMMARY
# ============================================================

print("\nSaved:")
print(
    f"  {epoch_metrics_path}"
)
print(
    f"  {final_metrics_path}"
)
print(
    f"  {per_class_path}"
)
print(
    f"  {cm_path}"
)
print(
    f"  {predictions_path}"
)
print(
    f"  {model_path}"
)
print(
    f"  {config_path}"
)

print(
    "\nFinal metrics row:"
)

print(
    final_df.to_string(
        index=False
    )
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
    "\nStandalone Client 5 "
    "completed successfully."
)