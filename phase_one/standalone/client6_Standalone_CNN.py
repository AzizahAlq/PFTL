
#!/usr/bin/env python3.10

# ============================================================
# Standalone Client 6 — CICIDS-2017
# 30 seeds automatically
# Train 8 epochs per seed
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
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from tensorflow.keras import models, layers, initializers, optimizers


# ============================================================
# CONFIG
# ============================================================

CLIENT_ID    = "client6"
DATASET_NAME = "CICIDS-2017"
METHOD       = "standalone"

# Same 20 seeds as Clients 1–5
# Final 30 seeds
SEEDS = [
    32,
    123,
    12,
    999,
    308,
    5,
    77,
    45,
    101,
    190,
    17,
    42,
    88,
    202,
    314,
    512,
    777,
    888,
    2026,
    4096,
    7,
    21,
    55,
    66,
    111,
    256,
    333,
    444,
    1024,
    2048
]

CSV_PATH = (
    "/Users/azizahalq/Desktop/PFTL_Binary/"
    "Datasets_processed/D3_CICIOT2023/"
    "final_cic_ids_clean.csv"
)

LABEL_COL = "binary_label"

# Fixed standard architecture
CONV_FILTERS = 4
PRIVATE_DIM  = 4
SHARED_DIM   = 4

EPOCHS     = 8
BATCH_SIZE = 256
LR         = 1e-3

TEST_SIZE = 0.20
VAL_SIZE  = 0.10


# ============================================================
# OUTPUT
# ============================================================

LOG_DIR = os.path.join(
    "logs",
    METHOD
)

os.makedirs(
    LOG_DIR,
    exist_ok=True
)


FINAL_CSV = os.path.join(
    LOG_DIR,
    f"{CLIENT_ID}_20seeds_final_test_metrics.csv"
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


# ============================================================
# CSV HELPERS
# ============================================================

def ensure_csv(path, header):

    if not os.path.exists(path):

        with open(
            path,
            "w",
            newline=""
        ) as f:

            csv.writer(f).writerow(
                header
            )


def append_csv(path, row):

    with open(
        path,
        "a",
        newline=""
    ) as f:

        csv.writer(f).writerow(
            row
        )


def now_ts():

    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    # Reset Keras state before each new seed
    tf.keras.backend.clear_session()

    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)

    np.random.seed(seed)

    tf.random.set_seed(seed)

    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


# Same deterministic threading
tf.config.threading.set_intra_op_parallelism_threads(1)

tf.config.threading.set_inter_op_parallelism_threads(1)


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(seed):

    # ========================================================
    # READ CSV
    # ========================================================

    df = pd.read_csv(
        CSV_PATH,
        low_memory=False
    )


    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )


    if LABEL_COL not in df.columns:

        raise ValueError(
            f"Label col '{LABEL_COL}' not found. "
            f"Example cols={list(df.columns)[:30]}"
        )


    # ========================================================
    # LABEL
    # ========================================================

    y = (
        df[LABEL_COL]
        .astype(int)
        .to_numpy()
    )


    # ========================================================
    # FEATURES
    # ========================================================

    X = df.drop(
        columns=[LABEL_COL],
        errors="ignore"
    )


    X = (
        X.apply(
            pd.to_numeric,
            errors="coerce"
        )
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .fillna(0.0)
    )


    print(
        f"[{CLIENT_ID}] "
        f"Dataset={DATASET_NAME}"
    )

    print(
        f"[{CLIENT_ID}] "
        f"CSV={CSV_PATH}"
    )

    print(
        f"[{CLIENT_ID}] "
        f"Seed={seed}"
    )


    # ========================================================
    # STRATIFIED SPLIT
    #
    # Test = 20% total
    # Validation = 10% total
    # Train = 70% total
    # ========================================================

    X_trainval, X_test, y_trainval, y_test = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=seed,

        stratify=y
    )


    # 10% / 80% = 0.125
    val_frac = (
        VAL_SIZE /
        (1.0 - TEST_SIZE)
    )


    X_train, X_val, y_train, y_val = train_test_split(

        X_trainval,
        y_trainval,

        test_size=val_frac,

        random_state=seed,

        stratify=y_trainval
    )


    print(
        "Shapes -> "
        "Train:", X_train.shape,
        "Val:", X_val.shape,
        "Test:", X_test.shape
    )


    print(
        "Label μ -> "
        "Train:", float(np.mean(y_train)),
        "Val:", float(np.mean(y_val)),
        "Test:", float(np.mean(y_test))
    )


    # ========================================================
    # STANDARD SCALER
    # Fit TRAIN only
    # ========================================================

    scaler = StandardScaler()


    X_train = scaler.fit_transform(
        X_train
    )


    X_val = scaler.transform(
        X_val
    )


    X_test = scaler.transform(
        X_test
    )


    # ========================================================
    # RESHAPE
    # ========================================================

    n_features = X_train.shape[1]


    X_train = (
        X_train
        .reshape(
            (-1, n_features, 1)
        )
        .astype("float32")
    )


    X_val = (
        X_val
        .reshape(
            (-1, n_features, 1)
        )
        .astype("float32")
    )


    X_test = (
        X_test
        .reshape(
            (-1, n_features, 1)
        )
        .astype("float32")
    )


    # ========================================================
    # CLASS WEIGHTS
    # SAFE class -> weight mapping
    # ========================================================

    classes = np.unique(
        y_train
    )


    weights = class_weight.compute_class_weight(

        class_weight="balanced",

        classes=classes,

        y=y_train
    )


    cw = {

        int(c): float(w)

        for c, w in zip(
            classes,
            weights
        )
    }


    print(
        f"[{CLIENT_ID}] "
        f"seed={seed} "
        f"class_weight={cw}"
    )


    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        n_features,
        cw
    )


# ============================================================
# MODEL
# Same Client 6 architecture
# ============================================================

def build_model(
    input_steps,
    seed
):

    ki = initializers.GlorotUniform(
        seed=seed
    )


    bi = initializers.Zeros()


    return models.Sequential([

        layers.Input(
            shape=(
                input_steps,
                1
            )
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
            2
        ),


        layers.GlobalAveragePooling1D(),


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
        ),
    ])


# ============================================================
# FINAL TEST
# ONE evaluation per seed
# ============================================================

def final_test_and_save(
    model,
    X_test,
    y_test,
    seed,
    total_train_time
):

    # ========================================================
    # PREDICT
    # ========================================================

    probs = model.predict(
        X_test,
        verbose=0
    )


    probs = np.nan_to_num(

        np.asarray(
            probs
        ).reshape(-1),

        nan=0.5
    )


    y_pred = (
        probs >= 0.5
    ).astype(int)


    # ========================================================
    # ACCURACY
    # ========================================================

    acc = float(

        accuracy_score(
            y_test,
            y_pred
        )
    )


    # ========================================================
    # MACRO
    # ========================================================

    mp, mr, mf1, _ = precision_recall_fscore_support(

        y_test,
        y_pred,

        average="macro",

        zero_division=0
    )


    # ========================================================
    # WEIGHTED
    # ========================================================

    wp, wr, wf1, _ = precision_recall_fscore_support(

        y_test,
        y_pred,

        average="weighted",

        zero_division=0
    )


    # ========================================================
    # BINARY
    # ========================================================

    bp, br, bf1, _ = precision_recall_fscore_support(

        y_test,
        y_pred,

        average="binary",

        zero_division=0
    )


    # ========================================================
    # PER CLASS
    # ========================================================

    p_cls, r_cls, f_cls, _ = precision_recall_fscore_support(

        y_test,
        y_pred,

        labels=[0, 1],

        average=None,

        zero_division=0
    )


    prec0 = float(
        p_cls[0]
    )

    rec0 = float(
        r_cls[0]
    )

    f10 = float(
        f_cls[0]
    )


    prec1 = float(
        p_cls[1]
    )

    rec1 = float(
        r_cls[1]
    )

    f11 = float(
        f_cls[1]
    )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(

        y_test,
        y_pred,

        labels=[0, 1]
    )


    tn, fp, fn, tp = [

        int(x)

        for x in cm.ravel()
    ]


    # ========================================================
    # PRINT FINAL TEST
    # ========================================================

    print(
        "\n" +
        "=" * 70
    )


    print(
        f"[{CLIENT_ID}] "
        f"FINAL TEST EVALUATION "
        f"| SEED = {seed}"
    )


    print(
        "=" * 70
    )


    print(
        f"Accuracy        : "
        f"{acc:.6f}"
    )


    print(
        f"Macro-Precision : "
        f"{float(mp):.6f}"
    )


    print(
        f"Macro-Recall    : "
        f"{float(mr):.6f}"
    )


    print(
        f"Macro-F1        : "
        f"{float(mf1):.6f}"
    )


    print(
        "\n===== WEIGHTED "
        "(support-weighted) METRICS ====="
    )


    print(
        f"Weighted-Precision : "
        f"{float(wp):.6f}"
    )


    print(
        f"Weighted-Recall    : "
        f"{float(wr):.6f}"
    )


    print(
        f"Weighted-F1        : "
        f"{float(wf1):.6f}"
    )


    print(
        f"\nBinary(POS=1) "
        f": P={float(bp):.6f}"
        f" | R={float(br):.6f}"
        f" | F1={float(bf1):.6f}"
    )


    print(
        f"Class 0 "
        f": P={prec0:.6f}"
        f" | R={rec0:.6f}"
        f" | F1={f10:.6f}"
    )


    print(
        f"Class 1 "
        f": P={prec1:.6f}"
        f" | R={rec1:.6f}"
        f" | F1={f11:.6f}"
    )


    print(
        "\n==== Classification Report ===="
    )


    print(

        classification_report(

            y_test,
            y_pred,

            zero_division=0
        )
    )


    print(
        "\n==== Confusion Matrix ===="
    )


    print(
        cm
    )


    print(
        f"\nTotal training time: "
        f"{total_train_time:.6f} sec"
    )


    # ========================================================
    # SAVE EXACTLY ONE ROW
    # ========================================================

    append_csv(

        FINAL_CSV,

        [
            now_ts(),

            METHOD,

            DATASET_NAME,

            seed,

            CLIENT_ID,


            round(
                acc,
                6
            ),


            round(
                float(bp),
                6
            ),

            round(
                float(br),
                6
            ),

            round(
                float(bf1),
                6
            ),


            round(
                float(mp),
                6
            ),

            round(
                float(mr),
                6
            ),

            round(
                float(mf1),
                6
            ),


            round(
                float(wp),
                6
            ),

            round(
                float(wr),
                6
            ),

            round(
                float(wf1),
                6
            ),


            round(
                prec0,
                6
            ),

            round(
                rec0,
                6
            ),

            round(
                f10,
                6
            ),


            round(
                prec1,
                6
            ),

            round(
                rec1,
                6
            ),

            round(
                f11,
                6
            ),


            tn,

            fp,

            fn,

            tp,


            round(
                float(
                    total_train_time
                ),
                6
            )
        ]
    )


# ============================================================
# RUN ONE SEED
# ============================================================

def run_one_seed(seed):

    print("\n\n")
    print("#" * 75)


    print(
        f"# STARTING CLIENT 6 "
        f"| SEED = {seed}"
    )


    print("#" * 75)


    # ========================================================
    # RESET EVERYTHING
    # ========================================================

    set_seed(
        seed
    )


    # ========================================================
    # LOAD DATA
    # ========================================================

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        n_features,
        cw

    ) = load_dataset(
        seed
    )


    # ========================================================
    # FRESH MODEL
    # ========================================================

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


    # ========================================================
    # TRAIN 8 EPOCHS
    # ========================================================

    print(
        f"\n[{CLIENT_ID}] "
        f"Training seed {seed} "
        f"for {EPOCHS} epochs..."
    )


    t0 = time.perf_counter()


    model.fit(

        X_train,
        y_train,

        validation_data=(
            X_val,
            y_val
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        class_weight=cw,

        verbose=1,

        shuffle=True
    )


    total_train_time = (
        time.perf_counter()
        - t0
    )


    # ========================================================
    # FINAL TEST ONLY
    # ========================================================

    final_test_and_save(

        model=model,

        X_test=X_test,

        y_test=y_test,

        seed=seed,

        total_train_time=total_train_time
    )


    # ========================================================
    # CLEAN BEFORE NEXT SEED
    # ========================================================

    del model

    tf.keras.backend.clear_session()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # Create ONE output CSV
    ensure_csv(
        FINAL_CSV,
        FINAL_HEADER
    )


    print(
        "\n=============================================="
    )

    print(
        "Standalone Client 6 — 20 Seed Experiment"
    )

    print(
        "=============================================="
    )


    print(
        f"Dataset         : {DATASET_NAME}"
    )


    print(
        f"Number of seeds : {len(SEEDS)}"
    )


    print(
        f"Seeds           : {SEEDS}"
    )


    print(
        f"Epochs/seed     : {EPOCHS}"
    )


    print(
        f"Final CSV       : {FINAL_CSV}"
    )


    # ========================================================
    # RUN ALL 20 SEEDS
    # ========================================================

    for index, seed in enumerate(
        SEEDS,
        start=1
    ):

        print("\n\n")
        print("*" * 75)


        print(
            f"* CLIENT 6 | "
            f"EXPERIMENT {index}/{len(SEEDS)} "
            f"| SEED = {seed}"
        )


        print("*" * 75)


        run_one_seed(
            seed
        )


    # ========================================================
    # FINISHED
    # ========================================================

    print("\n\n")
    print("=" * 75)


    print(
        "CLIENT 6 — ALL 20 SEEDS FINISHED"
    )


    print("=" * 75)


    print(
        f"\nFinal results saved to:\n"
        f"{FINAL_CSV}"
    )


    print(
        f"\nExpected result rows: "
        f"{len(SEEDS)}"
    )


    print(
        "Each row = one seed's "
        "FINAL TEST evaluation."
    )
