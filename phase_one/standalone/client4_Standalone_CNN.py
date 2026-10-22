# ============================================================
# Standalone Client 4
# 30 paired seeds automatically
# Save ONLY one FINAL TEST row per seed into ONE CSV
# ============================================================

import os

os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import random
import time
import csv
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)

from tensorflow.keras import models, layers, initializers, optimizers


# ============================================================
# CONFIG
# ============================================================

CLIENT_ID    = "client4"
DATASET_NAME = "CIC-ToN-IoT"
METHOD       = "standalone"

# Final 30 paired seeds
SEEDS = [
    32, 123, 12, 999, 308, 5, 77, 45, 101, 190,
    17, 42, 88, 202, 314, 512, 777, 888, 2026, 4096,
    7, 21, 55, 66, 111, 256, 333, 444, 1024, 2048
]

NUM_ROUNDS   = 8
BATCH_SIZE   = 256
LOCAL_EPOCHS = 1

CONV_FILTERS = 4
PRIVATE_DIM  = 4
SHARED_DIM   = 4
LR           = 1e-3

# Same Client 4 dataset used in the federated code
DATA_PATH = (
    "/Users/azizahalq/Desktop/PFTL_Binary/"
    "Datasets_processed/D3_CICIOT2023/"
    "Balanced_TON_IOT_preprocessed.csv"
)

LABEL_COL = "binary_label"

TEST_SIZE = 0.20
VAL_SIZE  = 0.10


# ============================================================
# OUTPUT
# ============================================================

LOG_DIR = os.path.join("logs", METHOD)
os.makedirs(LOG_DIR, exist_ok=True)

# ONE file containing ONE final test row for each seed
FINAL_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_30seeds_final_test_metrics.csv"
)

FINAL_HEADER = [
    "timestamp",
    "method",
    "dataset",
    "seed",
    "client",

    "acc",

    "prec_bin",
    "rec_bin",
    "f1_bin",

    "prec_macro",
    "rec_macro",
    "f1_macro",

    "prec_weighted",
    "rec_weighted",
    "f1_weighted",

    "prec0",
    "rec0",
    "f10",

    "prec1",
    "rec1",
    "f11",

    "tn",
    "fp",
    "fn",
    "tp",

    "total_train_time_sec"
]


def ensure_csv(path, header):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)


def append_csv(path, row):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


def now_ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ============================================================
# REPRODUCIBLE SEEDING
# ============================================================

def set_seed(seed):

    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    # Reset Keras/TensorFlow state between seeds
    tf.keras.backend.clear_session()

    # Set seeds again after clear_session
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


# Set threading once for deterministic execution
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# ============================================================
# DATA
# Same split protocol as federated Client 4
# Test = 20% total
# Validation = 10% total
# Training = 70% total
# ============================================================

def load_dataset(seed):

    df = pd.read_csv(
        DATA_PATH,
        encoding="ISO-8859-1",
        low_memory=False
    )

    df.columns = df.columns.astype(str).str.strip()

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"[{CLIENT_ID}] '{LABEL_COL}' not found. "
            f"Example cols: {df.columns.tolist()[:25]}"
        )

    y = df[LABEL_COL].astype(int)

    X = df.drop(
        columns=[LABEL_COL],
        errors="ignore"
    )

    # Convert all features to numeric
    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0.0)


    # --------------------------------------------------------
    # Test = 20% of total
    # --------------------------------------------------------

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=seed,
        stratify=y
    )


    # --------------------------------------------------------
    # Validation = 10% of total
    #
    # Remaining trainval = 80%
    # Need 10% total for validation
    # 10 / 80 = 0.125
    # --------------------------------------------------------

    val_frac = VAL_SIZE / (1.0 - TEST_SIZE)

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_frac,
        random_state=seed,
        stratify=y_trainval
    )


    # --------------------------------------------------------
    # Scaling
    # Fit ONLY on training data
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)


    # --------------------------------------------------------
    # Reshape for Conv1D
    # --------------------------------------------------------

    n_features = X_train.shape[1]

    X_train = (
        X_train
        .astype("float32")
        .reshape((-1, n_features, 1))
    )

    X_val = (
        X_val
        .astype("float32")
        .reshape((-1, n_features, 1))
    )

    X_test = (
        X_test
        .astype("float32")
        .reshape((-1, n_features, 1))
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train.values,
        y_val.values,
        y_test.values,
        n_features
    )


# ============================================================
# MODEL
# Same backbone as Client 4 federated model
# ============================================================

def build_model(input_steps, seed):

    ki = initializers.GlorotUniform(seed=seed)
    bi = initializers.Zeros()

    model = models.Sequential([

        layers.Input(
            shape=(input_steps, 1)
        ),

        layers.Conv1D(
            CONV_FILTERS,
            5,
            activation="relu",
            padding="same",
            name="input_adapter",
            kernel_initializer=ki,
            bias_initializer=bi
        ),

        layers.MaxPooling1D(
            2,
            name="pool"
        ),

        layers.GlobalAveragePooling1D(
            name="gap"
        ),

        layers.Dense(
            PRIVATE_DIM,
            activation="relu",
            name="feat1",
            kernel_initializer=ki,
            bias_initializer=bi
        ),

        layers.Dense(
            SHARED_DIM,
            activation="relu",
            name="shared_dense",
            kernel_initializer=ki,
            bias_initializer=bi
        ),

        layers.Dense(
            1,
            activation="sigmoid",
            name="clf",
            kernel_initializer=ki,
            bias_initializer=bi
        )
    ])

    return model


# ============================================================
# FINAL TEST EVALUATION
# Called ONLY ONCE after all 8 rounds for each seed
# ============================================================

def final_test_and_save(
    model,
    X_test,
    y_test,
    seed,
    total_train_time
):

    probs = model.predict(
        X_test,
        verbose=0
    ).reshape(-1)

    probs = np.nan_to_num(
        probs,
        nan=0.5
    )

    y_pred = (
        probs >= 0.5
    ).astype(int)


    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    acc = float(
        accuracy_score(
            y_test,
            y_pred
        )
    )


    # --------------------------------------------------------
    # Macro metrics
    # --------------------------------------------------------

    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )


    # --------------------------------------------------------
    # Weighted metrics
    # --------------------------------------------------------

    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )


    # --------------------------------------------------------
    # Binary metrics
    # --------------------------------------------------------

    bp, br, bf1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="binary",
        zero_division=0
    )


    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    p_cls, r_cls, f_cls, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0
    )

    prec0 = float(p_cls[0])
    rec0  = float(r_cls[0])
    f10   = float(f_cls[0])

    prec1 = float(p_cls[1])
    rec1  = float(r_cls[1])
    f11   = float(f_cls[1])


    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = [
        int(x)
        for x in cm.ravel()
    ]


    # --------------------------------------------------------
    # Print final results
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        f"[{CLIENT_ID}] FINAL TEST RESULTS | SEED = {seed}"
    )

    print("=" * 70)

    print(
        f"Accuracy        : {acc:.6f}"
    )

    print(
        f"Macro-Precision : {mp:.6f}"
        f" | Macro-Recall : {mr:.6f}"
        f" | Macro-F1 : {mf1:.6f}"
    )

    print(
        f"Weighted-Prec   : {wp:.6f}"
        f" | Weighted-Rec : {wr:.6f}"
        f" | Weighted-F1 : {wf1:.6f}"
    )

    print(
        f"Binary(POS=1)   : P={bp:.6f}"
        f" | R={br:.6f}"
        f" | F1={bf1:.6f}"
    )

    print(
        f"Class0          : P0={prec0:.6f}"
        f" | R0={rec0:.6f}"
        f" | F1_0={f10:.6f}"
    )

    print(
        f"Class1          : P1={prec1:.6f}"
        f" | R1={rec1:.6f}"
        f" | F1_1={f11:.6f}"
    )

    print(
        "Confusion Matrix:\n",
        cm
    )

    print(
        f"Total training time: "
        f"{total_train_time:.6f} sec"
    )

    print("\n==== Classification Report ====")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )


    # --------------------------------------------------------
    # SAVE EXACTLY ONE FINAL ROW FOR THIS SEED
    # --------------------------------------------------------

    append_csv(
        FINAL_CSV,
        [
            now_ts(),
            METHOD,
            DATASET_NAME,
            seed,
            CLIENT_ID,

            round(acc, 6),

            round(float(bp), 6),
            round(float(br), 6),
            round(float(bf1), 6),

            round(float(mp), 6),
            round(float(mr), 6),
            round(float(mf1), 6),

            round(float(wp), 6),
            round(float(wr), 6),
            round(float(wf1), 6),

            round(prec0, 6),
            round(rec0, 6),
            round(f10, 6),

            round(prec1, 6),
            round(rec1, 6),
            round(f11, 6),

            tn,
            fp,
            fn,
            tp,

            round(float(total_train_time), 6)
        ]
    )


# ============================================================
# RUN ONE SEED
# ============================================================

def run_one_seed(seed):

    print("\n\n")
    print("#" * 75)

    print(
        f"# STARTING SEED {seed}"
    )

    print("#" * 75)


    # --------------------------------------------------------
    # Reset everything for this seed
    # --------------------------------------------------------

    set_seed(seed)


    # --------------------------------------------------------
    # Load/split Client 4 data using this seed
    # --------------------------------------------------------

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        n_features
    ) = load_dataset(seed)


    print(
        f"[{CLIENT_ID}] "
        f"seed={seed} | "
        f"features={n_features} | "
        f"train={len(y_train)} | "
        f"val={len(y_val)} | "
        f"test={len(y_test)}"
    )


    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    classes = np.unique(y_train)

    cw = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = {
        int(c): float(w)
        for c, w in zip(classes, cw)
    }

    print(
        f"[{CLIENT_ID}] "
        f"seed={seed} "
        f"class_weight={class_weights}"
    )


    # --------------------------------------------------------
    # Build a fresh model for this seed
    # --------------------------------------------------------

    model = build_model(
        n_features,
        seed
    )

    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=LR,
            clipnorm=1.0
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            )
        ]
    )


    # --------------------------------------------------------
    # Train 8 rounds
    #
    # Standalone uses the same total local-training schedule.
    # No aggregation occurs.
    # --------------------------------------------------------

    total_train_time = 0.0

    for rnd in range(NUM_ROUNDS):

        print(
            f"\n[{CLIENT_ID}] "
            f"Seed {seed} | "
            f"Round {rnd + 1}/{NUM_ROUNDS}"
        )

        t0 = time.perf_counter()

        model.fit(
            X_train,
            y_train,
            epochs=LOCAL_EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0,
            shuffle=True,
            class_weight=class_weights,
            validation_data=(X_val, y_val)
        )

        round_train_time = (
            time.perf_counter() - t0
        )

        total_train_time += round_train_time

        print(
            f"[{CLIENT_ID}] "
            f"Round {rnd + 1} training time = "
            f"{round_train_time:.6f} sec"
        )


    # --------------------------------------------------------
    # FINAL TEST
    # Evaluate only once after training
    # --------------------------------------------------------

    final_test_and_save(
        model=model,
        X_test=X_test,
        y_test=y_test,
        seed=seed,
        total_train_time=total_train_time
    )


    # --------------------------------------------------------
    # Clean TensorFlow state before next seed
    # --------------------------------------------------------

    del model

    tf.keras.backend.clear_session()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # Create final CSV once
    ensure_csv(
        FINAL_CSV,
        FINAL_HEADER
    )

    print("\n==============================================")
    print("Standalone Client 4 — 30 Seed Experiment")
    print("==============================================")

    print(
        f"Dataset         : {DATASET_NAME}"
    )

    print(
        f"Dataset path    : {DATA_PATH}"
    )

    print(
        f"Number of seeds : {len(SEEDS)}"
    )

    print(
        f"Seeds           : {SEEDS}"
    )

    print(
        f"Rounds/seed     : {NUM_ROUNDS}"
    )

    print(
        f"Final CSV       : {FINAL_CSV}"
    )


    # --------------------------------------------------------
    # Run all 30 paired seeds automatically
    # --------------------------------------------------------

    for index, seed in enumerate(
        SEEDS,
        start=1
    ):

        print("\n\n")
        print("*" * 75)

        print(
            f"* EXPERIMENT {index}/{len(SEEDS)} "
            f"| SEED = {seed}"
        )

        print("*" * 75)

        run_one_seed(seed)


    # --------------------------------------------------------
    # Finished
    # --------------------------------------------------------

    print("\n\n")
    print("=" * 75)
    print("ALL 30 SEEDS FINISHED")
    print("=" * 75)

    print(
        f"\nFinal results saved to:\n{FINAL_CSV}"
    )

    print(
        "\nExpected rows: "
        f"{len(SEEDS)} "
        "(one final TEST result per seed)"
    )