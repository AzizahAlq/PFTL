#!/usr/bin/env python3.10
# ============================================================
# client2_PFTL_share_shared_dense_gamma_PRINT_SAME_AS_CLIENT6_FIXED.py
# ============================================================

# ------- Reproducible seeding -------
import os, random
SEED = int(os.environ.get("SEED", "190"))
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
random.seed(SEED); np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
# ------------------------------------

import time, csv
from datetime import datetime
import pandas as pd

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



# -------------------------
# CONFIG
# -------------------------
SERVER_ADDRESS = "localhost:50051"
CLIENT_ID      = "client2"
DATASET_NAME   = "CIC-BCCC-NRC-2024"

NUM_ROUNDS   = 8
BATCH_SIZE   = 256
LOCAL_EPOCHS = 1
SLEEP_POLL   = 1.0

PRIVATE_DIM = int(os.getenv("PRIVATE_DIM", "4"))
SHARED_DIM = int(os.getenv("SHARED_DIM", "4"))
CONV_FILTERS = 4
LR = 1e-3

# ---- PFTL gamma blending ----
GAMMA_GLOBAL = float(os.getenv("GAMMA_GLOBAL", "0.3"))
GAMMA_LOCAL  = 1.0 - GAMMA_GLOBAL

SHARED_LAYER_NAME = "shared_dense"

DATA_PATH = os.environ.get("CSV_PATH_CLIENT2", "/nfs/aalqahtani/PFTL/datasets/phase_one_datasets/CIC_TabularIoT_Balanced_16k+16k_no_labels.csv")
LABEL_COL = "binary_label"

TEST_SIZE = 0.15          # 20% test (of total)
VAL_SIZE  = 0.15          # 10% val (of total)

# -------------------------
# LOGGING (folder)
# -------------------------
METHOD = "standalone"
LOG_DIR = os.path.join(os.environ.get("STANDALONE_RESULTS_DIR", "results_30seeds"), f"seed_{SEED}", CLIENT_ID)
os.makedirs(LOG_DIR, exist_ok=True)

COMM_CSV    = os.path.join(LOG_DIR, f"{CLIENT_ID}_comm.csv")
METRICS_CSV = os.path.join(LOG_DIR, f"{CLIENT_ID}_metrics.csv")

#  NEW: one row per round (local vs global macro-f1)
SUMMARY_CSV = os.path.join(LOG_DIR, f"{CLIENT_ID}_local_global_macro_f1_by_round.csv")
SUMMARY_HEADER = ["timestamp","method","dataset","seed","client","round","local_macro_f1","global_macro_f1"]

COMM_HEADER = [
    "timestamp","method","dataset","seed","client",
    "round",
    "bytes_sent","bytes_recv","rtt_sec","train_time_sec","server_round_after"
]

METRICS_HEADER = [
    "timestamp","method","dataset","seed","client",
    "round","phase",
    "acc",
    "prec_macro","rec_macro","f1_macro",
    "prec_weighted","rec_weighted","f1_weighted",
    "prec0","rec0","f10",
    "prec1","rec1","f11",
    "tn","fp","fn","tp"
]

def ensure_csv(path, header):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)

def append_csv(path, row, header):
    ensure_csv(path, header)
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)

def now_ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# -------------------------
# Data (SAME SPLIT)
# -------------------------
def load_dataset():
    df = pd.read_csv(DATA_PATH, encoding="ISO-8859-1", low_memory=False)
    df.columns = df.columns.astype(str).str.strip()

    if LABEL_COL not in df.columns:
        raise ValueError(f"[{CLIENT_ID}] '{LABEL_COL}' not found. Example cols: {df.columns.tolist()[:25]}")

    y = df[LABEL_COL].astype(int)

    X = df.drop(columns=[LABEL_COL], errors="ignore")
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 1) Test = 20% of total
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y
    )

    # 2) Val = 10% of total => 0.125 of trainval
    val_frac = VAL_SIZE / (1.0 - TEST_SIZE)  # 0.17647
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_frac, random_state=SPLIT_SEED, stratify=y_trainval
    )

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_val   = sc.transform(X_val)
    X_test  = sc.transform(X_test)

    nf = X_train.shape[1]
    X_train = X_train.reshape((-1, nf, 1)).astype("float32")
    X_val   = X_val.reshape((-1, nf, 1)).astype("float32")
    X_test  = X_test.reshape((-1, nf, 1)).astype("float32")

    return X_train, X_val, X_test, y_train.values, y_val.values, y_test.values, nf

# -------------------------
# Model
# -------------------------
def build_model(input_steps):
    ki = initializers.GlorotUniform(seed=SEED)
    bi = initializers.Zeros()
    return models.Sequential([
        layers.Input(shape=(input_steps, 1)),
        layers.Conv1D(CONV_FILTERS, 5, activation="relu", padding="same",
                      kernel_initializer=ki, bias_initializer=bi),
        layers.MaxPooling1D(2),
        (layers.Flatten() if os.getenv("POOLING", "gap") == "flatten" else layers.GlobalAveragePooling1D()),
        *([layers.Dense(PRIVATE_DIM, activation="relu", kernel_initializer=ki, bias_initializer=bi)] if os.getenv("ADAPTER_DEPTH", "1") == "2" else []),
        layers.Dense(PRIVATE_DIM, activation="relu", kernel_initializer=ki, bias_initializer=bi),
        layers.Dense(SHARED_DIM, activation="relu", name=SHARED_LAYER_NAME, kernel_initializer=ki, bias_initializer=bi),
        *([layers.Dense(SHARED_DIM, activation="relu", name="shared_dense_extra", kernel_initializer=ki, bias_initializer=bi)] if os.getenv("SHARED_DEPTH", "1") == "2" else []),
        layers.Dense(1, activation="sigmoid", name="clf", kernel_initializer=ki, bias_initializer=bi),
    ])

# -------------------------
# Shared helpers
# -------------------------

if __name__ == "__main__":
    import json
    from pathlib import Path
    Xtr, Xva, Xte, ytr, yva, yte, nf = load_dataset()
    classes = np.unique(ytr)
    cw = class_weight.compute_class_weight(class_weight="balanced", classes=classes, y=ytr)
    weights = {int(c): float(w) for c,w in zip(classes,cw)}
    model = build_model(nf)
    if not getattr(model, "optimizer", None):
        model.compile(optimizer=optimizers.Adam(learning_rate=LR, clipnorm=1.0), loss="binary_crossentropy", metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy")])
    elapsed = 0.0
    for r in range(NUM_ROUNDS):
        start = time.perf_counter()
        model.fit(Xtr,ytr,epochs=LOCAL_EPOCHS,batch_size=BATCH_SIZE,verbose=0,shuffle=True,class_weight=weights,validation_data=(Xva,yva))
        elapsed += time.perf_counter()-start
        print(f"{CLIENT_ID}: epoch block {r+1}/{NUM_ROUNDS}",flush=True)
    probs = model.predict(Xte,verbose=0).reshape(-1)
    if not np.isfinite(probs).all(): raise ValueError("Nonfinite predictions")
    pred = (probs >= .5).astype(int)
    p,r,f,_ = precision_recall_fscore_support(yte,pred,average="macro",zero_division=0)
    tn,fp,fn,tp = map(int,confusion_matrix(yte,pred,labels=[0,1]).ravel())
    row = dict(seed=SEED,client=CLIENT_ID,dataset=DATASET_NAME,method=METHOD,round=NUM_ROUNDS,accuracy=float(accuracy_score(yte,pred)),precision_macro=float(p),recall_macro=float(r),f1_macro=float(f),tn=tn,fp=fp,fn=fn,tp=tp,bytes_sent=0,bytes_recv=0,train_time_sec=elapsed,parameters=model.count_params())
    path=Path(LOG_DIR)/"final.json"
    path.with_suffix(".tmp").write_text(json.dumps(row,indent=2))
    path.with_suffix(".tmp").replace(path)
    print(row,flush=True)
