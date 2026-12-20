#!/usr/bin/env python3.10
# ============================================================
# PFTL Client 2 (STRICT BARRIER) 
# ============================================================
# ============================================================

from pathlib import Path as _FixedPath
import sys as _fixed_sys
import os as _fixed_os
_fixed_os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
_fixed_sys.path.insert(0, str(_FixedPath(__file__).resolve().parents[1]))
import fixed_protocol as _fixed
import study_config as _study
_STUDY = _study.read_env()
SPLIT_SEED = _fixed.SPLIT_SEED

import os, time, csv, pickle, random, json, hashlib
from datetime import datetime
from pathlib import Path

# -------------------------
# Reproducibility
# -------------------------
SEED = int(os.environ.get("SEED", "123"))
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

random.seed(SEED)
import numpy as np
np.random.seed(SEED)

import tensorflow as tf
tf.keras.utils.set_random_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

import pandas as pd
import grpc

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from tensorflow.keras import layers, models, optimizers

# IMPORTANT: use YOUR proto-generated modules
import myproto_pb2
import myproto_pb2_grpc


# -------------------------
# PTFL Settings
# -------------------------
SERVER_ADDRESS = os.environ.get("SERVER_ADDRESS", "127.0.0.1:50051")
CLIENT_ID      = os.environ.get("CLIENT_ID", "client2")
NUM_ROUNDS     = int(os.environ.get("NUM_ROUNDS", "20"))

PRIVATE_DIM = 16
SHARED_DIM = _STUDY["shared_dim"]

# -------------------------
# Data / Paths
# -------------------------
BASE_DIR = str(_FixedPath(__file__).resolve().parent)
DATASET_DIR = str(_fixed.DATA)
CSV_PATH = str(_fixed.dataset_path("client2"))
LABEL_COL = "semantic_label"

# Each seed/client gets isolated output files. Never share OUT_DIR between clients.
OUT_DIR = os.environ.get("OUT_DIR", str(_fixed.default_output("PFTL", "client2", SEED, None)))
os.makedirs(OUT_DIR, exist_ok=True)

COMM_LOG = os.path.join(OUT_DIR, f"{CLIENT_ID}_comm_log.csv")
METRICS_LOG = os.path.join(OUT_DIR, f"{CLIENT_ID}_metrics_log.csv")
CURVE_CSV = os.path.join(OUT_DIR, f"{CLIENT_ID}_local_vs_global_curve.csv")
FINAL_LOG = os.path.join(OUT_DIR, "final_metrics.csv")
PER_CLASS_LOG = os.path.join(OUT_DIR, "per_class_metrics.csv")
CONFUSION_LOG = os.path.join(OUT_DIR, "confusion_matrix.csv")
PREDICTIONS_LOG = os.path.join(OUT_DIR, "predictions.csv")
GATE_LOG = os.path.join(OUT_DIR, "gate_decisions.csv")
METADATA_LOG = os.path.join(OUT_DIR, "run_metadata.json")

# Refuse to overwrite a completed seed; override only for intentional test runs.
if os.path.exists(FINAL_LOG) and os.environ.get("ALLOW_OVERWRITE", "0") != "1":
    raise FileExistsError(f"Completed result exists: {FINAL_LOG}. Choose another seed/output folder.")

# -------------------------
# Split style (70/15/15)
# -------------------------
TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.17647058823529413  # 0.15 / (1-0.15)

# Train config
EPOCHS_PER_ROUND = 1
BATCH_SIZE       = 1024
LR               = 1e-3

# -------------------------
# Safety Switch + Adaptive Gamma
# -------------------------
ADAPT_GAMMA = _STUDY["adaptive"]
EPS = _STUDY["epsilon"]

GAMMA_GLOBAL_INIT = _STUDY["gamma_initial"]
ETA = _STUDY["eta"]
TAU = _STUDY["tau"]
GAMMA_MIN = 0.10
GAMMA_MAX = 0.90

# -------------------------
# Networking + waiting
# -------------------------
MAX_GRPC_MSG = 50 * 1024 * 1024

WAIT_FOR_SERVER_MAX_SEC = 600
WAIT_FOR_SERVER_SLEEP_SEC = 2.0

# Barrier: after sending server_round=r, wait until server_round >= r+1
BARRIER_TIMEOUT_SEC = 900
BARRIER_POLL_SEC = 1.0


# ============================================================
# Utils
# ============================================================
def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def clip(x, lo, hi):
    return float(max(lo, min(hi, x)))


def safe_unpickle_weights(b: bytes):
    try:
        return pickle.loads(b)
    except Exception:
        return None


def is_valid_shared(weights_obj) -> bool:
    # shared_dense expects [kernel, bias] (len==2)
    return (isinstance(weights_obj, (list, tuple)) and len(weights_obj) == 2
            and np.asarray(weights_obj[0]).shape == (PRIVATE_DIM, SHARED_DIM)
            and np.asarray(weights_obj[1]).shape == (SHARED_DIM,)
            and all(np.isfinite(w).all() for w in weights_obj))


def predict_labels(model, X_batch, num_classes):
    probs = model.predict(X_batch, batch_size=1024, verbose=0)
    if num_classes == 2:
        return (probs.reshape(-1) >= 0.5).astype(int)
    return np.argmax(probs, axis=1)


def eval_all_metrics(model, X_eval, y_eval, num_classes):
    y_hat = predict_labels(model, X_eval, num_classes)
    acc = float(accuracy_score(y_eval, y_hat))

    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_eval, y_hat, average="macro", zero_division=0
    )
    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_eval, y_hat, average="weighted", zero_division=0
    )
    return acc, float(mp), float(mr), float(mf1), float(wp), float(wr), float(wf1)


def update_gamma_global(gamma_global, f1_local, f1_mixed, eta=ETA, tau=TAU):
    delta = float(f1_mixed - f1_local)
    step = float(eta) * float(np.tanh(delta / max(float(tau), 1e-8)))
    gamma_global = clip(float(gamma_global) + step, GAMMA_MIN, GAMMA_MAX)
    gamma_local = 1.0 - gamma_global
    return gamma_local, gamma_global, delta


def ensure_csv_headers():
    if not os.path.exists(COMM_LOG):
        with open(COMM_LOG, "w", newline="") as f:
            csv.writer(f).writerow(["seed", "round", "bytes_sent", "rtt_sec", "barrier_wait_sec", "timestamp"])

    if not os.path.exists(METRICS_LOG):
        with open(METRICS_LOG, "w", newline="") as f:
            csv.writer(f).writerow([
                "seed",
                "round",
                "stage",  # LOCAL / GLOBAL

                "train_loss", "train_acc",
                "val_loss", "val_acc",

                "acc",
                "macro_precision", "macro_recall", "macro_f1",
                "weighted_precision", "weighted_recall", "weighted_f1",

                "switch_on",
                "eps_margin",
                "gamma_local",
                "gamma_global",
                "delta_macro_f1_mixed_minus_local",
                "sent_weights_type",

                "local_train_time_sec",
                "mix_time_sec",
                "round_total_time_sec",

                "timestamp"
            ])

    if not os.path.exists(GATE_LOG):
        with open(GATE_LOG, "w", newline="") as f:
            csv.writer(f).writerow(["seed", "round", "local_macro_f1", "mixed_macro_f1", "delta_macro_f1", "epsilon", "accepted", "sent_type", "gamma_local", "gamma_global", "timestamp"])

    if not os.path.exists(CURVE_CSV):
        with open(CURVE_CSV, "w", newline="") as f:
            # macro-f1 only, like your v2 clients
            csv.writer(f).writerow(["seed", "round", "local_macro_f1", "global_macro_f1", "switch_on", "gamma_global"])


def log_stage_row(
    seed, round_id, stage,
    train_loss, train_acc, val_loss, val_acc,
    acc, mp, mr, mf1, wp, wr, wf1,
    switch_on, eps_margin,
    gamma_local, gamma_global, delta_f1,
    sent_type,
    local_train_time, mix_time, round_total_time,
):
    with open(METRICS_LOG, "a", newline="") as f:
        csv.writer(f).writerow([
            int(seed),
            int(round_id),
            str(stage),
            f"{float(train_loss):.6f}", f"{float(train_acc):.6f}",
            f"{float(val_loss):.6f}",   f"{float(val_acc):.6f}",

            f"{float(acc):.6f}",
            f"{float(mp):.6f}", f"{float(mr):.6f}", f"{float(mf1):.6f}",
            f"{float(wp):.6f}", f"{float(wr):.6f}", f"{float(wf1):.6f}",

            int(switch_on),
            f"{float(eps_margin):.6f}",
            f"{float(gamma_local):.6f}",
            f"{float(gamma_global):.6f}",
            f"{float(delta_f1):+.6f}",
            str(sent_type),

            f"{float(local_train_time):.4f}",
            f"{float(mix_time):.4f}",
            f"{float(round_total_time):.4f}",

            now_str()
        ])


# ============================================================
# Model
# ============================================================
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

    x = layers.Dense(PRIVATE_DIM, activation="relu", name="private_dense")(x)
    x = layers.Dense(SHARED_DIM,  activation="relu", name="shared_dense")(x)

    if num_classes == 2:
        out = layers.Dense(1, activation="sigmoid", name="y_out")(x)
        loss = "binary_crossentropy"
        metrics = [tf.keras.metrics.BinaryAccuracy(name="accuracy")]
    else:
        out = layers.Dense(num_classes, activation="softmax", name="y_out")(x)
        loss = "sparse_categorical_crossentropy"
        metrics = [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")]

    model = models.Model(inp, out, name=f"PTFL_{CLIENT_ID}_CNN")
    opt = optimizers.Adam(learning_rate=LR, clipnorm=1.0)
    model.compile(optimizer=opt, loss=loss, metrics=metrics)
    return model


# ============================================================
# Client
# ============================================================
class PTFLClient2DesignB_LocalFirst_StrictBarrier:
    def __init__(self):
        ensure_csv_headers()

        self.current_round = 0  # must follow server round
        self.gamma_global = float(GAMMA_GLOBAL_INIT)
        self.gamma_local  = 1.0 - self.gamma_global

        self.channel = grpc.insecure_channel(
            SERVER_ADDRESS,
            options=[
                ("grpc.max_send_message_length", MAX_GRPC_MSG),
                ("grpc.max_receive_message_length", MAX_GRPC_MSG),
            ],
        )
        self.stub = myproto_pb2_grpc.AggregatorStub(self.channel)

        if not os.path.isfile(CSV_PATH):
            raise FileNotFoundError(f"Dataset missing: {CSV_PATH}")
        self._load_data()
        _study.apply_validation_subset(self, self.val_row_ids, _STUDY["validation_fraction"], OUT_DIR)
        _study.write_actual(OUT_DIR,_STUDY,CLIENT_ID,SEED,NUM_ROUNDS)
        with open(METADATA_LOG, "w") as f:
            json.dump({"method": "PFTL study", "adaptive_gamma": ADAPT_GAMMA, "gate_enabled": _STUDY["gate"], "client_id": CLIENT_ID, "seed": SEED,
                       "dataset": CSV_PATH, "label_column": LABEL_COL,
                       "num_classes": self.num_classes, "class_names": list(map(str, self.le.classes_)),
                       "train_size": len(self.X_train), "validation_size": len(self.X_val),
                       "test_size": len(self.X_test), "num_rounds": NUM_ROUNDS,
                       "batch_size": BATCH_SIZE, "epochs_per_round": EPOCHS_PER_ROUND,
                       "learning_rate": LR, "private_dim": PRIVATE_DIM, "shared_dim": SHARED_DIM,
                       "epsilon": EPS, "eta": ETA, "tau": TAU,
                       "gamma_global_initial": GAMMA_GLOBAL_INIT}, f, indent=2)

        self.model = build_cnn(self.input_shape, self.num_classes)

        print("\n==== Model Summary ====")
        self.model.summary()

        # Design-B: train Round 1 locally without contacting the server.
        # Global shared weights become available only after the six-client barrier.
        self.latest_global = None
        print(f"[{CLIENT_ID}] Starting Round 1 locally; no initial server pull.")

    # -------------------------
    # gRPC helpers
    # -------------------------
    def wait_for_aggregator_reachable(self):
        # Transport-only readiness: no initial global pull before Round 1.
        print(f"[{CLIENT_ID}] Waiting for aggregator transport at {SERVER_ADDRESS} ...", flush=True)
        try:
            grpc.channel_ready_future(self.channel).result(timeout=WAIT_FOR_SERVER_MAX_SEC)
        except grpc.FutureTimeoutError as exc:
            raise RuntimeError(f"[{CLIENT_ID}] Aggregator not reachable at {SERVER_ADDRESS}") from exc
        print(f"[{CLIENT_ID}] Aggregator transport ready.", flush=True)

    def pull_global_shared(self):
        resp = self.stub.GetSharedWeights(
            myproto_pb2.EmptyRequest(),
            metadata=[("client_id", CLIENT_ID)]
        )
        w = safe_unpickle_weights(resp.weights)
        return w, int(resp.round)

    def send_shared_update(self, shared_weights, num_samples: int):
        payload = pickle.dumps(shared_weights)
        req = myproto_pb2.SharedUpdate(
            weights=payload,
            round=int(self.current_round),
            num_samples=int(num_samples)
        )
        t0 = time.perf_counter()
        ack = self.stub.SendSharedUpdate(req, metadata=[("client_id", CLIENT_ID)])
        rtt = time.perf_counter() - t0
        # your proto returns Ack{bool ok}
        ok = bool(getattr(ack, "ok", False))
        return ok, len(payload), rtt

    def send_update_retry_once(self, shared_weights, num_samples: int):
        ok, bytes_sent, rtt = self.send_shared_update(shared_weights, num_samples)
        if ok:
            return ok, bytes_sent, rtt

        # resync round and retry once
        _w, srv_round = self.pull_global_shared()
        if int(srv_round) != int(self.current_round):
            print(f"[{CLIENT_ID}] Resync after reject: {self.current_round} -> {srv_round}")
            self.current_round = int(srv_round)

        ok2, bytes_sent2, rtt2 = self.send_shared_update(shared_weights, num_samples)
        return ok2, bytes_sent2, rtt2

    def wait_for_server_round(self, target_round: int, timeout_sec: float):
        t0 = time.perf_counter()
        while True:
            w, r = self.pull_global_shared()
            if int(r) >= int(target_round):
                return w, int(r), (time.perf_counter() - t0)
            if (time.perf_counter() - t0) > timeout_sec:
                return w, int(r), (time.perf_counter() - t0)
            time.sleep(BARRIER_POLL_SEC)

    # -------------------------
    # Data
    # -------------------------
    def _load_data(self):
        df = _fixed.read_frame("client2", CSV_PATH, OUT_DIR)
        df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()

        if LABEL_COL not in df.columns:
            raise ValueError(f"Label column '{LABEL_COL}' not found. Available columns:\n{list(df.columns)}")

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

        self.le = LabelEncoder()
        y = _fixed.encode(self.le, df, "client2")
        self.num_classes = int(len(self.le.classes_))

        # Stratified 70/15/15, preserving original CSV row identifiers.
        # Identical row IDs across methods require the same source CSV and row order.
        row_ids = np.arange(len(y), dtype=np.int64)
        trainval_ids, test_ids = _fixed.partition("client2", "test", row_ids, stratify=y)
        train_ids, val_ids = _fixed.partition("client2", "validation", trainval_ids, stratify=y[trainval_ids])
        self.train_row_ids = train_ids
        self.val_row_ids = val_ids
        self.test_row_ids = test_ids
        X_train, y_train = X[train_ids], y[train_ids]
        X_val, y_val = X[val_ids], y[val_ids]
        X_test, y_test = X[test_ids], y[test_ids]

        # A reproducible 5,000-example representation subset of the held-out test.
        subset = np.arange(len(test_ids))
        if len(subset) > 5000:
            subset, _ = _fixed.partition("client2", "common", subset, stratify=y_test)
        self.representation_test_positions = np.sort(subset)
        manifest = pd.DataFrame({
            "original_csv_row_id": np.concatenate([train_ids, val_ids, test_ids]),
            "split": (["train"] * len(train_ids) + ["val"] * len(val_ids)
                      + ["test"] * len(test_ids)),
        })
        manifest["label"] = y[manifest["original_csv_row_id"].to_numpy()]
        manifest["representation_5000"] = manifest["original_csv_row_id"].isin(
            test_ids[self.representation_test_positions]
        ).astype(int)
        manifest.to_csv(os.path.join(OUT_DIR, "split_manifest.csv"), index=False)
        self.split_sha256 = hashlib.sha256(
            np.asarray(test_ids, dtype="<i8").tobytes()
        ).hexdigest()
        self.representation_sha256 = hashlib.sha256(
            np.asarray(test_ids[self.representation_test_positions], dtype="<i8").tobytes()
        ).hexdigest()
        with open(os.path.join(OUT_DIR, "split_metadata.json"), "w") as f:
            json.dump({"seed": SEED, "source_csv": os.path.abspath(CSV_PATH),
                       "source_csv_sha256": hashlib.sha256(Path(CSV_PATH).read_bytes()).hexdigest(),
                       "train_samples": len(train_ids), "val_samples": len(val_ids),
                       "test_samples": len(test_ids),
                       "representation_samples": len(self.representation_test_positions),
                       "test_row_ids_sha256": self.split_sha256,
                       "representation_row_ids_sha256": self.representation_sha256}, f, indent=2)

        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train)
        X_val   = self.scaler.transform(X_val)
        X_test  = self.scaler.transform(X_test)

        X_train = X_train[..., np.newaxis]
        X_val   = X_val[..., np.newaxis]
        X_test  = X_test[..., np.newaxis]

        self.X_train, self.X_val, self.X_test = X_train, X_val, X_test
        self.y_train, self.y_val, self.y_test = y_train, y_val, y_test
        self.input_shape = (X_train.shape[1], 1)

        classes_idx = np.unique(self.y_train)
        cw = compute_class_weight(class_weight="balanced", classes=classes_idx, y=self.y_train)
        self.class_weight = {int(i): float(w) for i, w in zip(classes_idx, cw)}

        print("\n=== PTFL Client Readiness Summary ===")
        print(f"Client : {CLIENT_ID}")
        print(f"CSV    : {CSV_PATH}")
        print(f"Samples: {X.shape[0]}")
        print(f"Features: {X.shape[1]}")
        print(f"Classes : {self.num_classes}")
        print("Splits:", len(self.X_train), len(self.X_val), len(self.X_test))

    # -------------------------
    # Shared layer helpers
    # -------------------------
    def get_shared(self):
        return self.model.get_layer("shared_dense").get_weights()

    def set_shared(self, w):
        if not is_valid_shared(w):
            return
        if any(np.isnan(x).any() for x in w):
            return
        self.model.get_layer("shared_dense").set_weights(list(w))

    def blend(self, local_w, global_w):
        gl = float(self.gamma_local)
        gg = float(self.gamma_global)
        return [gl * l + gg * g for l, g in zip(local_w, global_w)]

    # -------------------------
    # Train
    # -------------------------
    def train_one_epoch(self):
        hist = self.model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_val, self.y_val),
            epochs=EPOCHS_PER_ROUND,
            batch_size=BATCH_SIZE,
            class_weight=self.class_weight,
            verbose=1
        )
        train_loss = float(hist.history["loss"][0])
        val_loss   = float(hist.history["val_loss"][0])
        train_acc  = float(hist.history.get("accuracy", [np.nan])[0])
        val_acc    = float(hist.history.get("val_accuracy", [np.nan])[0])
        return train_loss, train_acc, val_loss, val_acc

    # -------------------------
    # Main loop (STRICT BARRIER)
    # -------------------------
    def run(self):
        for local_iter in range(NUM_ROUNDS):
            round_id = local_iter + 1
            round_start = time.perf_counter()

            # Never overwrite the accepted personalized layer at round start.
            # self.latest_global is the previous barrier's aggregated candidate.
            if self.current_round != local_iter:
                raise RuntimeError(
                    f"[{CLIENT_ID}] Round mismatch: client={self.current_round}, expected={local_iter}"
                )

            print(f"\n[{CLIENT_ID}] ===== Round {round_id}/{NUM_ROUNDS} (server_round={self.current_round}) =====")

            # local train
            t0 = time.perf_counter()
            train_loss, train_acc, val_loss, val_acc = self.train_one_epoch()
            local_train_time = time.perf_counter() - t0

            local_w = self.get_shared()

            # eval local (VAL)
            local_acc, local_mp, local_mr, local_mf1, local_wp, local_wr, local_wf1 = eval_all_metrics(
                self.model, self.X_val, self.y_val, self.num_classes
            )

            # Round 1 has no global model: local-only update, no candidate gate.
            t1 = time.perf_counter()
            if local_iter == 0:
                mixed_w = local_w
                mixed_acc, mixed_mp, mixed_mr, mixed_mf1 = local_acc, local_mp, local_mr, local_mf1
                mixed_wp, mixed_wr, mixed_wf1 = local_wp, local_wr, local_wf1
                switch_on = 0
                sent_type = "local_initial"
                weights_to_send = local_w
            else:
                if not is_valid_shared(self.latest_global):
                    raise RuntimeError(f"[{CLIENT_ID}] No valid global weights after previous barrier")
                mixed_w = self.blend(local_w, self.latest_global)
                self.set_shared(mixed_w)
                mixed_acc, mixed_mp, mixed_mr, mixed_mf1, mixed_wp, mixed_wr, mixed_wf1 = eval_all_metrics(
                    self.model, self.X_val, self.y_val, self.num_classes
                )
                switch_on = int((not _STUDY["gate"]) or mixed_mf1 >= (local_mf1 + EPS))
                if switch_on:
                    sent_type = "mixed"
                    weights_to_send = mixed_w
                else:
                    self.set_shared(local_w)
                    sent_type = "local"
                    weights_to_send = local_w
            mix_time = time.perf_counter() - t1

            # adaptive gamma (macro-f1)
            if ADAPT_GAMMA and local_iter > 0:
                self.gamma_local, self.gamma_global, delta_f1 = update_gamma_global(
                    self.gamma_global, local_mf1, mixed_mf1
                )
            else:
                delta_f1 = float(mixed_mf1 - local_mf1)

            print(
                f"[{CLIENT_ID}] MacroF1 Local={local_mf1:.6f} | Mixed={mixed_mf1:.6f} | "
                f"Switch={'ON' if switch_on else 'OFF'} (eps={EPS}) | "
                f"Send={sent_type} | gamma_global={self.gamma_global:.3f} (Δ={delta_f1:+.6f})"
            )

            # curve csv (macro-f1 only)
            with open(CURVE_CSV, "a", newline="") as f:
                csv.writer(f).writerow([
                    int(SEED),
                    int(round_id),
                    f"{local_mf1:.16f}",
                    f"{mixed_mf1:.16f}",
                    int(switch_on),
                    f"{self.gamma_global:.16f}",
                ])

            with open(GATE_LOG, "a", newline="") as f:
                csv.writer(f).writerow([SEED, round_id, local_mf1, mixed_mf1,
                                        delta_f1, EPS, switch_on, sent_type,
                                        self.gamma_local, self.gamma_global, now_str()])

            # Round 1 is local-first. Check transport, then upload before barrier polling.
            if local_iter == 0:
                print(f"[{CLIENT_ID}] Round 1 LOCAL training completed; sending shared weights", flush=True)
                self.wait_for_aggregator_reachable()
            expected_round = int(self.current_round)
            print(f"[{CLIENT_ID}] SEND START: round={round_id}, server_round={expected_round}, "
                  f"type={sent_type}, samples={len(self.X_train)}", flush=True)
            try:
                ok, bytes_sent, rtt = self.send_shared_update(weights_to_send, len(self.X_train))
            except grpc.RpcError as exc:
                raise RuntimeError(f"[{CLIENT_ID}] Upload RPC failed: {exc.code()} - {exc.details()}") from exc
            if not ok:
                raise RuntimeError(f"[{CLIENT_ID}] Server rejected round={expected_round}; "
                                   "check server round and accepted client IDs")
            print(f"[{CLIENT_ID}] UPLOAD ACCEPTED: local_round={round_id}, "
                  f"server_round_sent={expected_round}, bytes={bytes_sent}, rtt={rtt:.3f}s", flush=True)
            with open(COMM_LOG, "a", newline="") as f:
                csv.writer(f).writerow([SEED, round_id, bytes_sent, f"{rtt:.3f}", "", now_str()])

            target_round = expected_round + 1
            print(f"[{CLIENT_ID}] WAITING FOR BARRIER: server round {expected_round} -> {target_round}", flush=True)
            try:
                w_new, new_round, barrier_wait = self.wait_for_server_round(
                    target_round, timeout_sec=BARRIER_TIMEOUT_SEC)
            except grpc.RpcError as exc:
                raise RuntimeError(f"[{CLIENT_ID}] Barrier polling failed: {exc.code()} - {exc.details()}") from exc
            if int(new_round) != target_round:
                raise TimeoutError(f"[{CLIENT_ID}] Barrier failed: server_round={new_round}, "
                                   f"expected={target_round}, waited={barrier_wait:.1f}s")
            if not is_valid_shared(w_new):
                raise RuntimeError(f"[{CLIENT_ID}] Barrier returned invalid shared weights")
            self.current_round = target_round
            self.latest_global = [np.array(x, copy=True) for x in w_new]
            print(f"[{CLIENT_ID}] BARRIER PASSED: server_round={self.current_round} "
                  f"(waited {barrier_wait:.1f}s)", flush=True)
            with open(COMM_LOG, "a", newline="") as f:
                csv.writer(f).writerow([SEED, round_id, 0, "", f"{barrier_wait:.3f}", now_str()])

            # metrics log (two rows)
            round_total_time = time.perf_counter() - round_start

            log_stage_row(
                SEED, round_id, "LOCAL",
                train_loss, train_acc, val_loss, val_acc,
                local_acc, local_mp, local_mr, local_mf1, local_wp, local_wr, local_wf1,
                switch_on, EPS,
                self.gamma_local, self.gamma_global, delta_f1,
                sent_type,
                local_train_time, mix_time, round_total_time,
            )
            log_stage_row(
                SEED, round_id, "MIXED_CANDIDATE",
                train_loss, train_acc, val_loss, val_acc,
                mixed_acc, mixed_mp, mixed_mr, mixed_mf1, mixed_wp, mixed_wr, mixed_wf1,
                switch_on, EPS,
                self.gamma_local, self.gamma_global, delta_f1,
                sent_type,
                local_train_time, mix_time, round_total_time,
            )

        # FINAL TEST
        print(f"\n[{CLIENT_ID}] ===== FINAL TEST EVALUATION =====")
        y_pred = predict_labels(self.model, self.X_test, self.num_classes)

        acc = float(accuracy_score(self.y_test, y_pred))
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            self.y_test, y_pred, average="macro", zero_division=0
        )
        w_p, w_r, w_f1, _ = precision_recall_fscore_support(
            self.y_test, y_pred, average="weighted", zero_division=0
        )

        # Final test is evaluated once, after all rounds. Preserve original class IDs.
        with open(FINAL_LOG, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["method", "client_id", "seed", "rounds", "accuracy",
                "macro_precision", "macro_recall", "macro_f1", "weighted_precision",
                "weighted_recall", "weighted_f1", "test_samples", "timestamp"])
            writer.writeheader()
            writer.writerow(dict(method="PFTL", client_id=CLIENT_ID, seed=SEED, rounds=NUM_ROUNDS,
                accuracy=acc, macro_precision=macro_p, macro_recall=macro_r, macro_f1=macro_f1,
                weighted_precision=w_p, weighted_recall=w_r, weighted_f1=w_f1,
                test_samples=len(self.y_test), timestamp=now_str()))

        labels = np.arange(self.num_classes)
        p, r, f1, support = precision_recall_fscore_support(
            self.y_test, y_pred, labels=labels, average=None, zero_division=0)
        with open(PER_CLASS_LOG, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seed", "client_id", "class_id", "class_name", "precision", "recall", "f1", "support"])
            for i in labels:
                writer.writerow([SEED, CLIENT_ID, int(i), str(self.le.classes_[i]), p[i], r[i], f1[i], int(support[i])])

        cm = confusion_matrix(self.y_test, y_pred, labels=labels)
        with open(CONFUSION_LOG, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["true_class_id"] + [f"pred_{i}" for i in labels])
            for i, row in enumerate(cm):
                writer.writerow([int(i)] + list(map(int, row)))
        with open(PREDICTIONS_LOG, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seed", "client_id", "test_row", "original_csv_row_id", "true_class_id", "pred_class_id"])
            for i, (truth, pred) in enumerate(zip(self.y_test, y_pred)):
                writer.writerow([SEED, CLIENT_ID, i, int(self.test_row_ids[i]), int(truth), int(pred)])

        print("\n===== PFTL FINAL TEST RESULTS =====")
        print(f"Accuracy        : {acc:.6f}")
        print(f"Macro-Precision : {macro_p:.6f}")
        print(f"Macro-Recall    : {macro_r:.6f}")
        print(f"Macro-F1        : {macro_f1:.6f}")

        print("\n===== WEIGHTED (support-weighted) METRICS =====")
        print(f"Weighted-Precision : {w_p:.6f}")
        print(f"Weighted-Recall    : {w_r:.6f}")
        print(f"Weighted-F1        : {w_f1:.6f}")

        print("\n==== Classification Report ====")
        print(classification_report(self.y_test, y_pred, target_names=self.le.classes_, zero_division=0))

        print("\n==== Confusion Matrix ====")
        print(confusion_matrix(self.y_test, y_pred))

        print("\n===== SAVED (CSV ONLY) =====")
        print("Curve CSV  :", CURVE_CSV)
        print("Metrics CSV:", METRICS_LOG)
        print("Comm CSV   :", COMM_LOG)
        print("Final CSV  :", FINAL_LOG)
        print("Per class  :", PER_CLASS_LOG)
        print("Gate CSV   :", GATE_LOG)
        if os.getenv("PFTL_STUDY_EXPORT_FIGURES","0") == "1":
            export_final_representation(self)




# Representation-only sampling: deterministic and robust to rare classes.
# Does not change the original train/validation/test partition or training.
def safe_representation_subset(indices, labels, target_size, seed):
    indices = np.asarray(indices)
    if len(indices) <= target_size:
        return indices
    labels = np.asarray(labels)
    selected_labels = labels[indices]
    counts = np.unique(selected_labels, return_counts=True)[1]
    n_classes = len(counts)
    # sklearn requires >=2 per class for stratified splitting and enough
    # samples in both resulting partitions for every class.
    if (counts.min() >= 2 and target_size >= n_classes
            and len(indices) - target_size >= n_classes):
        try:
            chosen, _ = train_test_split(indices, train_size=target_size,
                                         stratify=selected_labels, random_state=seed)
            return np.sort(chosen)
        except ValueError as exc:
            print(f"[{CLIENT_ID}] Representation stratification unavailable: {exc}; using deterministic random subset", flush=True)
    else:
        print(f"[{CLIENT_ID}] Representation subset contains rare classes; using deterministic random subset", flush=True)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=target_size, replace=False))

# Representation analysis runs only after the completed federated training.
def export_final_representation(client):
    from sklearn.metrics import silhouette_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    analysis_dir = os.path.join(OUT_DIR, "representation_v2")
    os.makedirs(analysis_dir, exist_ok=True)
    positions = client.representation_test_positions
    ids = client.test_row_ids[positions]
    y_test = client.y_test[positions]
    extractor = tf.keras.Model(client.model.input,
                               client.model.get_layer("shared_dense").output)
    z_test = np.asarray(extractor.predict(client.X_test[positions], batch_size=512,
                                          verbose=0), dtype=np.float32)
    predictions = predict_labels(client.model, client.X_test[positions], client.num_classes)
    if z_test.ndim != 2 or z_test.shape[1] != SHARED_DIM:
        raise ValueError(f"Unexpected embedding dimensions: {z_test.shape}")
    frame = pd.DataFrame(z_test, columns=[f"embedding_{j+1}" for j in range(SHARED_DIM)])
    frame.insert(0, "original_csv_row_id", ids)
    frame.insert(1, "test_row", positions)
    frame["true_label_id"] = y_test
    frame["true_label_name"] = client.le.inverse_transform(y_test)
    frame["pred_label_id"] = predictions
    frame["correct"] = (y_test == predictions).astype(int)
    frame.to_csv(os.path.join(analysis_dir, f"test_embeddings_seed{SEED}.csv"), index=False)

    sil_pos = safe_representation_subset(np.arange(len(y_test)), y_test, 2000, SEED)
    sil_labels = y_test[sil_pos]
    sil_nclasses = len(np.unique(sil_labels))
    sil = (float(silhouette_score(z_test[sil_pos], sil_labels))
           if 1 < sil_nclasses < len(sil_pos) else float("nan"))

    train_pos = safe_representation_subset(
        np.arange(len(client.y_train)), client.y_train, 30000, SEED)
    z_train = extractor.predict(client.X_train[train_pos], batch_size=512, verbose=0)
    probe = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=SEED))
    probe.fit(z_train, client.y_train[train_pos])
    probe_pred = probe.predict(z_test)
    full_f1 = precision_recall_fscore_support(y_test, predictions,
                                               average="macro", zero_division=0)[2]
    probe_f1 = precision_recall_fscore_support(y_test, probe_pred,
                                                average="macro", zero_division=0)[2]
    pd.DataFrame([{"method": "PFTL", "client": CLIENT_ID, "seed": SEED,
                   "samples": len(y_test), "silhouette_8d": sil,
                   "full_model_macro_f1": full_f1, "linear_probe_macro_f1": probe_f1,
                   "linear_probe_train_samples": len(train_pos)}]).to_csv(
                       os.path.join(analysis_dir, "representation_summary.csv"), index=False)
    rows = []
    for method, yp in (("full_model", predictions), ("linear_probe", probe_pred)):
        p, r, f, support = precision_recall_fscore_support(
            y_test, yp, labels=np.arange(client.num_classes), average=None, zero_division=0)
        for k in range(client.num_classes):
            rows.append({"method": method, "class_id": k,
                         "class_name": str(client.le.classes_[k]),
                         "precision": p[k], "recall": r[k], "f1": f[k],
                         "support": int(support[k])})
    pd.DataFrame(rows).to_csv(os.path.join(analysis_dir, "classwise_probe_vs_model.csv"), index=False)

    def save_projection(coords, name):
        pd.DataFrame({"original_csv_row_id": ids, "test_row": positions,
                      "x": coords[:, 0], "y": coords[:, 1],
                      "label_id": y_test, "label_name": frame["true_label_name"]}).to_csv(
                          os.path.join(analysis_dir, name + "_coordinates.csv"), index=False)
        fig, ax = plt.subplots(figsize=(10, 7))
        for k in np.unique(y_test):
            mask = y_test == k
            ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.6,
                       label=str(client.le.classes_[int(k)]))
        ax.set(title=f"PFTL {CLIENT_ID} shared_dense | {name} | seed {SEED}",
               xlabel="Dimension 1", ylabel="Dimension 2")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(analysis_dir, name + ".png"), dpi=250,
                    bbox_inches="tight")
        plt.close(fig)

    if len(z_test) > 5:
        coords = TSNE(n_components=2,
                      perplexity=min(30, max(2, (len(z_test)-1)//3)),
                      init="pca", learning_rate="auto", random_state=SEED).fit_transform(z_test)
        save_projection(coords, "tsne")
        try:
            import umap.umap_ as umap
            coords = umap.UMAP(n_neighbors=min(15, len(z_test)-1),
                               min_dist=0.1, random_state=SEED).fit_transform(z_test)
            save_projection(coords, "umap")
        except ImportError:
            print(f"[{CLIENT_ID}] UMAP not installed; skipping UMAP figure")
    client.model.save(os.path.join(analysis_dir, "final_pftl_model.keras"))
    print(f"[{CLIENT_ID}] Representation results saved: {analysis_dir}")

if __name__ == "__main__":
    PTFLClient2DesignB_LocalFirst_StrictBarrier().run()
