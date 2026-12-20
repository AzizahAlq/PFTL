#!/usr/bin/env python3.10

from pathlib import Path as _FixedPath
import sys as _fixed_sys
import os as _fixed_os
_fixed_os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
_fixed_sys.path.insert(0, str(_FixedPath(__file__).resolve().parents[1]))
import fixed_protocol as _fixed
SPLIT_SEED = _fixed.SPLIT_SEED
from standalone_seed_results import save_seed_results
import os, time, csv, random, json, hashlib
import numpy as np
import pandas as pd
from datetime import datetime

SEED = int(os.environ.get("SEED", "123"))
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
tf.keras.utils.set_random_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from tensorflow.keras import layers, models, optimizers

# Original Standalone Client 2 configuration, unchanged.
CSV_PATH = str(_fixed.dataset_path("client2"))
LABEL_COL = "semantic_label"
OUT_DIR = os.environ.get("OUT_DIR", str(_fixed.default_output("Standalone", "client2", SEED, None)))
os.makedirs(OUT_DIR, exist_ok=True)
METRICS_LOG = os.path.join(OUT_DIR, "standalone_metrics_log.csv")
EPOCHS = int(os.environ.get("NUM_ROUNDS", "20"))
BATCH_SIZE = 1024
LR = 1e-3
TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.15 / (1.0 - TEST_SIZE)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_indices(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def build_cnn(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, 3, padding="valid", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv1D(128, 3, padding="valid", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv1D(64, 3, padding="valid", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(16, activation="relu", name="private_dense")(x)
    x = layers.Dense(8, activation="relu", name="shared_dense")(x)
    out = layers.Dense(num_classes, activation="softmax", name="y_out")(x)

    model = models.Model(inp, out, name="Standalone_Client2_CNN")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")]
    )
    return model


def main():
    df = _fixed.read_frame("client2", CSV_PATH, OUT_DIR)
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    df = df.replace([np.inf, -np.inf], np.nan)

    y_raw = (
        df[LABEL_COL].astype(str)
          .str.replace("\ufeff", "", regex=False)
          .str.replace("�", "-", regex=False)
          .str.replace(r"\s+", " ", regex=True)
          .str.strip()
          .values
    )
    X_df = _fixed.features(df)
    X_df = X_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = X_df.values.astype(np.float32)

    le = LabelEncoder()
    y = _fixed.encode(le, df, "client2")
    num_classes = int(len(le.classes_))

    # Exact two-stage sklearn split logic used by PFTL Client 2.
    # Split original row indices to preserve auditable sample identity.
    original_row_ids = np.arange(len(y), dtype=np.int64)
    trainval_ids, test_ids = _fixed.partition("client2", "test", original_row_ids, stratify=y)
    train_ids, val_ids = _fixed.partition("client2", "validation", trainval_ids, stratify=y[trainval_ids])
    X_train, y_train = X[train_ids], y[train_ids]
    X_val, y_val = X[val_ids], y[val_ids]
    X_test, y_test = X[test_ids], y[test_ids]

    # Deterministic 5,000-sample held-out subset, consistent with PFTL.
    representation_positions = np.arange(len(test_ids), dtype=np.int64)
    if len(representation_positions) > 5000:
        representation_positions, _ = _fixed.partition("client2", "common", representation_positions, stratify=y_test)
    representation_positions = np.sort(representation_positions)

    # Save original CSV row indices for direct PFTL/FedProto comparisons.
    selected = np.zeros(len(y), dtype=bool)
    selected[test_ids[representation_positions]] = True
    manifest = pd.concat([
        pd.DataFrame({"original_csv_row_id": train_ids, "split": "train", "label_id": y_train}),
        pd.DataFrame({"original_csv_row_id": val_ids, "split": "val", "label_id": y_val}),
        pd.DataFrame({"original_csv_row_id": test_ids, "split": "test", "label_id": y_test}),
    ], ignore_index=True)
    manifest["label_name"] = le.inverse_transform(manifest["label_id"].to_numpy(dtype=int))
    manifest["representation_5000"] = selected[manifest["original_csv_row_id"].to_numpy(dtype=int)]
    manifest = manifest.sort_values("original_csv_row_id").reset_index(drop=True)
    manifest.to_csv(os.path.join(OUT_DIR, "split_manifest.csv"), index=False)

    split_metadata = {
        "method": "Standalone", "client_id": "client2", "seed": SEED,
        "dataset": CSV_PATH, "dataset_sha256": sha256_file(CSV_PATH),
        "label_column": LABEL_COL, "num_rows": len(y),
        "train_size": len(train_ids), "validation_size": len(val_ids), "test_size": len(test_ids),
        "train_row_ids_sha256": sha256_indices(train_ids),
        "val_row_ids_sha256": sha256_indices(val_ids),
        "test_row_ids_sha256": sha256_indices(test_ids),
        "representation_row_ids_sha256": sha256_indices(test_ids[representation_positions]),
        "representation_samples": len(representation_positions),
        "class_names": list(map(str, le.classes_)),
    }
    with open(os.path.join(OUT_DIR, "split_metadata.json"), "w") as f:
        json.dump(split_metadata, f, indent=2)
    print("Split sizes (train / val / test):", len(train_ids), len(val_ids), len(test_ids))
    print("Test row IDs SHA256:", split_metadata["test_row_ids_sha256"])

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)[..., np.newaxis]
    X_val = scaler.transform(X_val)[..., np.newaxis]
    X_test = scaler.transform(X_test)[..., np.newaxis]

    classes_idx = np.unique(y_train)
    cw = compute_class_weight(class_weight="balanced", classes=classes_idx, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes_idx, cw)}

    model = build_cnn((X_train.shape[1], 1), num_classes)
    print("\n==== Model Summary ====")
    model.summary()

    if not os.path.exists(METRICS_LOG):
        with open(METRICS_LOG, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "val_macro_f1", "timestamp"])

    print("\n===== TRAINING STANDALONE (CLIENT 2) =====")
    for epoch in range(1, EPOCHS + 1):
        model.fit(
            X_train, y_train, validation_data=(X_val, y_val), epochs=1,
            batch_size=BATCH_SIZE, class_weight=class_weight, verbose=1
        )
        y_v_hat = np.argmax(model.predict(X_val, batch_size=1024, verbose=0), axis=1)
        _, _, mf1, _ = precision_recall_fscore_support(
            y_val, y_v_hat, average="macro", zero_division=0
        )
        with open(METRICS_LOG, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, f"{mf1:.6f}", datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ])

    print("\n===== FINAL EVALUATION (CLIENT 2 STANDALONE) =====")
    y_pred = np.argmax(model.predict(X_test, batch_size=1024, verbose=0), axis=1)
    acc = float(accuracy_score(y_test, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    # Retain original printed evaluation; add row-ID predictions for auditing.
    pd.DataFrame({
        "seed": SEED, "client_id": "client2",
        "test_row": np.arange(len(y_test)),
        "original_csv_row_id": test_ids,
        "true_class_id": y_test, "pred_class_id": y_pred,
        "true_label_name": le.inverse_transform(y_test),
        "pred_label_name": le.inverse_transform(y_pred),
    }).to_csv(os.path.join(OUT_DIR, "predictions.csv"), index=False)

    save_seed_results('client2', SEED, y_test, y_pred, le.classes_)
    print("\n===== STANDALONE RESULTS =====")
    print(f"Accuracy        : {acc:.6f}")
    print(f"Macro-Precision : {mp:.6f}")
    print(f"Macro-Recall    : {mr:.6f}")
    print(f"Macro-F1        : {mf1:.6f}")
    print("\n===== WEIGHTED (support-weighted) METRICS =====")
    print(f"Weighted-Precision : {wp:.6f}")
    print(f"Weighted-Recall    : {wr:.6f}")
    print(f"Weighted-F1        : {wf1:.6f}")
    print("\n==== Classification Report ====")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))
    print("\n==== Confusion Matrix ====")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()
