
#!/usr/bin/env python3
"""
Phase One Standalone Baseline — Client 4 (TON-IoT)

No aggregation, gRPC, or shared-weight exchange.
Preserves the CNN architecture and local training settings.

Outputs FINAL_RESULT_JSON for the 30-seed runner.
"""

import os
import random
import time
import json

# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = int(os.environ.get("SEED", "190"))
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from tensorflow.keras import (
    models,
    layers,
    initializers,
    optimizers,
)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

# ============================================================
# CONFIGURATION
# ============================================================

CLIENT_ID = "client4"
DATASET_NAME = "TON-IoT Network"



DATA_PATH = "/Users/azizahalq/Desktop/PFTL/datasets/phase_one_datasets/client4_Balanced_TON_IOT.csv"
DATA_PATH = os.environ.get("CSV_PATH_CLIENT4", DATA_PATH)

LABEL_COL = "binary_label"

TEST_SIZE = 0.15
VAL_SIZE = 0.15

CONV_FILTERS = 4
PRIVATE_DIM = 4
SHARED_DIM = 4
SHARED_LAYER_NAME = "shared_dense"

LR = 1e-3
BATCH_SIZE = 256

LOCAL_EPOCHS = 1
NUM_ROUNDS = 8

# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset():

    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(
            f"[{CLIENT_ID}] Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        encoding="ISO-8859-1",
        low_memory=False,
    )

    df.columns = df.columns.astype(str).str.strip()

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"[{CLIENT_ID}] Missing label column '{LABEL_COL}'. "
            f"Available columns: {df.columns.tolist()}"
        )

    # Match the FedProx Phase One label-validation protocol
    numeric_labels = pd.to_numeric(
        df[LABEL_COL],
        errors="coerce",
    )

    valid = (
        numeric_labels.notna()
        & np.isfinite(numeric_labels)
        & numeric_labels.isin([0, 1])
    )

    invalid_count = int((~valid).sum())

    print(
        f"[{CLIENT_ID}] Dropping {invalid_count} "
        "records with invalid binary labels",
        flush=True,
    )

    df = df.loc[valid].copy()
    y = numeric_labels.loc[valid].astype(int)

    if y.nunique() != 2:
        raise ValueError(
            f"[{CLIENT_ID}] Expected labels 0 and 1. "
            f"Found: {sorted(y.unique().tolist())}"
        )

    print(
        f"[{CLIENT_ID}] Retained {len(df)} records",
        flush=True,
    )

    print(
        f"[{CLIENT_ID}] Class distribution: "
        f"{y.value_counts().to_dict()}",
        flush=True,
    )

    # Numeric feature preprocessing
    X = df.drop(columns=[LABEL_COL])

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # --------------------------------------------------------
    # 70% training / 15% validation / 15% testing
    # --------------------------------------------------------

    X_train_full, X_test, y_train_full, y_test = (
        train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=SPLIT_SEED,
            stratify=y,
        )
    )

    val_fraction = VAL_SIZE / (1.0 - TEST_SIZE)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_fraction,
        random_state=SPLIT_SEED,
        stratify=y_train_full,
    )

    # Standardization fitted only on training data
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    n_features = X_train.shape[1]

    X_train = X_train.reshape(
        -1, n_features, 1
    ).astype("float32")

    X_val = X_val.reshape(
        -1, n_features, 1
    ).astype("float32")

    X_test = X_test.reshape(
        -1, n_features, 1
    ).astype("float32")

    print(
        f"[{CLIENT_ID}] Train={len(y_train)}, "
        f"Val={len(y_val)}, Test={len(y_test)}",
        flush=True,
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train.to_numpy(),
        y_val.to_numpy(),
        y_test.to_numpy(),
        n_features,
    )


# ============================================================
# CNN ARCHITECTURE
# ============================================================

def build_model(input_steps):

    ki = initializers.GlorotUniform(seed=SEED)
    bi = initializers.Zeros()

    model = models.Sequential([
        layers.Input(shape=(input_steps, 1)),

        layers.Conv1D(
            CONV_FILTERS,
            5,
            activation="relu",
            padding="same",
            kernel_initializer=ki,
            bias_initializer=bi,
            name="input_adapter",
        ),

        layers.MaxPooling1D(
            pool_size=2,
            name="pool",
        ),

        layers.GlobalAveragePooling1D(
            name="gap",
        ),

        layers.Dense(
            PRIVATE_DIM,
            activation="relu",
            kernel_initializer=ki,
            bias_initializer=bi,
            name="feat1",
        ),

        layers.Dense(
            SHARED_DIM,
            activation="relu",
            name=SHARED_LAYER_NAME,
            kernel_initializer=ki,
            bias_initializer=bi,
        ),

        layers.Dense(
            1,
            activation="sigmoid",
            name="clf",
            kernel_initializer=ki,
            bias_initializer=bi,
        ),
    ])

    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=LR,
            clipnorm=1.0,
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy")
        ],
    )

    return model


# ============================================================
# TRAINING AND FINAL EVALUATION
# ============================================================

def main():

    Xtr, Xva, Xte, ytr, yva, yte, nf = load_dataset()

    classes = np.unique(ytr)

    weights = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=ytr,
    )

    cw = {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }

    print(
        f"[{CLIENT_ID}] Class weights: {cw}",
        flush=True,
    )

    model = build_model(nf)

    total_epochs = NUM_ROUNDS * LOCAL_EPOCHS

    print(
        f"[{CLIENT_ID}] Seed={SEED}, "
        f"Epochs={total_epochs}, "
        f"Parameters={model.count_params()}",
        flush=True,
    )

    start = time.perf_counter()

    model.fit(
        Xtr,
        ytr,
        epochs=total_epochs,
        batch_size=BATCH_SIZE,
        class_weight=cw,
        validation_data=(Xva, yva),
        shuffle=True,
        verbose=0,
    )

    training_time = time.perf_counter() - start

    probabilities = model.predict(
        Xte,
        batch_size=BATCH_SIZE,
        verbose=0,
    ).reshape(-1)

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(yte, predictions)

    mp, mr, mf, _ = precision_recall_fscore_support(
        yte,
        predictions,
        average="macro",
        zero_division=0,
    )

    wp, wr, wf, _ = precision_recall_fscore_support(
        yte,
        predictions,
        average="weighted",
        zero_division=0,
    )

    cm = confusion_matrix(
        yte,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    result = {
        "method": "Standalone",
        "client": CLIENT_ID,
        "dataset": DATASET_NAME,
        "seed": SEED,
        "split_seed": SPLIT_SEED,
        "test_accuracy": float(accuracy),
        "test_macro_precision": float(mp),
        "test_macro_recall": float(mr),
        "test_macro_f1": float(mf),
        "test_weighted_precision": float(wp),
        "test_weighted_recall": float(wr),
        "test_weighted_f1": float(wf),
        "training_time_sec": float(training_time),
        "train_samples": len(ytr),
        "val_samples": len(yva),
        "test_samples": len(yte),
        "model_parameters": int(model.count_params()),
    }

    print(
        f"\n[{CLIENT_ID}] FINAL TEST RESULTS",
        flush=True,
    )

    print(f"Accuracy: {accuracy:.6f}")
    print(f"Macro-F1: {mf:.6f}")
    print(f"Training time: {training_time:.3f} s")
    print(f"Confusion matrix:\n{cm}")

    print(
        "FINAL_RESULT_JSON=" + json.dumps(result),
        flush=True,
    )


if __name__ == "__main__":
    main()
