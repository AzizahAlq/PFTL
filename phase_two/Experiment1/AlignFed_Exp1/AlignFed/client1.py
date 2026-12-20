
#!/usr/bin/env python3

import json
import argparse
import csv
import io
import logging
import os
import random
import socket
import grpc
import time
import hashlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fixed_protocol as fixed_proto

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


class Client1:
    idx = 1

    def __init__(self, dataset_dir, mapping, args, tf):
        self.tf = tf
        self.args = args
        self.seed = int(args.seed)

        self.dataset_dir = Path(dataset_dir)
        self.client_id = "client1"

        self.output_dir = (
            Path(args.output_dir)
            / f"seed_{self.seed}"
            / "client1"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.local_to_global, self.local_to_semantic = (
            self._load_mapping(mapping)
        )

        self.allowed = sorted(self.local_to_global.values())

        if len(self.allowed) != len(set(self.allowed)):
            raise ValueError("Duplicate global IDs in Client 1 mapping")

        if not self.allowed or min(self.allowed) < 0:
            raise ValueError("Invalid global class IDs")

        if max(self.allowed) >= args.num_global_classes:
            raise ValueError(
                "Global class ID exceeds num_global_classes"
            )

        self._load_data()
        self._build_model()

        self.optimizer = tf.keras.optimizers.Adam(
            learning_rate=args.lr
        )

        self.loss_fn = (
            tf.keras.losses.SparseCategoricalCrossentropy(
                from_logits=True,
                reduction="none",
            )
        )

    def _load_mapping(self, mapping):
        entry = mapping.get("client1")

        if not isinstance(entry, dict):
            raise ValueError("Missing client1 mapping")

        raw = entry.get("local_to_global")

        if not isinstance(raw, dict):
            raise ValueError("Missing local_to_global mapping")

        local_to_global = {}
        local_to_semantic = {}

        for local_id, value in raw.items():
            lid = int(local_id)

            if not isinstance(value, dict):
                raise ValueError(
                    "Mapping entries must contain global_id "
                    "and semantic_label"
                )

            local_to_global[lid] = int(value["global_id"])
            local_to_semantic[lid] = str(
                value["semantic_label"]
            ).strip()

        if sorted(local_to_global) != list(
            range(len(local_to_global))
        ):
            raise ValueError(
                "Local class IDs must start at 0 and be contiguous"
            )

        return local_to_global, local_to_semantic

    def _load_data(self):
        csv_path = (
            self.dataset_dir
            / "D1_CIC-ToN-IoT_FedProto_mapped.csv"
        )

        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)

        df = fixed_proto.read_frame(self.client_id, csv_path, self.output_dir)

        df.columns = (
            df.columns.astype(str)
            .str.replace("\ufeff", "", regex=False)
            .str.strip()
        )

        label_col = self.args.label_column

        required = {label_col, "semantic_label"}

        if not required.issubset(df.columns):
            raise ValueError(
                f"Missing columns: {required - set(df.columns)}"
            )

        df = df.dropna(
            subset=[label_col, "semantic_label"]
        ).copy()

        local_labels = pd.to_numeric(
            df[label_col], errors="raise"
        ).astype(np.int32).to_numpy()

        observed = set(map(int, np.unique(local_labels)))

        if observed != set(self.local_to_global):
            raise ValueError(
                "Dataset labels do not match mapping"
            )

        semantic_values = (
            df["semantic_label"]
            .astype(str)
            .str.strip()
            .to_numpy()
        )

        for lid, expected in self.local_to_semantic.items():
            actual = set(
                semantic_values[local_labels == lid]
            )

            if actual != {expected}:
                raise ValueError(
                    f"Semantic mismatch for local label {lid}: "
                    f"{actual} != {expected}"
                )

        excluded = {
            label_col,
            "semantic_label",
            "original_label",
            "Label",
            "Attack",
            "binary_label",
            "global_id",
            "global_label_id",
        }

        feature_df = (
            fixed_proto.features(df)
        )

        feature_df = feature_df.replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0.0)

        if feature_df.shape[1] == 0:
            raise ValueError("No numeric features available")

        X = feature_df.to_numpy(dtype=np.float32)

        y = np.asarray(
            [
                self.local_to_global[int(lid)]
                for lid in local_labels
            ],
            dtype=np.int32,
        )

        indices = np.arange(len(y), dtype=np.int64)

        train_val_idx, test_idx = fixed_proto.partition(self.client_id, "test", indices, stratify=local_labels)

        train_idx, val_idx = fixed_proto.partition(self.client_id, "validation", train_val_idx, stratify=local_labels[train_val_idx])

        # Match FedProto's deterministic common test selection (up to 5,000).
        test_positions = np.arange(len(test_idx), dtype=np.int64)
        if len(test_positions) > 5000:
            common_positions, _ = fixed_proto.partition(self.client_id, "common", test_positions, stratify=local_labels[test_idx])
        else:
            common_positions = test_positions
        self.common_test_positions = np.asarray(common_positions, dtype=np.int64)
        self.common_original_rows = np.asarray(test_idx[self.common_test_positions], dtype=np.int64)
        self.test_original_rows = np.asarray(test_idx, dtype=np.int64)

        all_rows = np.concatenate([train_idx, val_idx, test_idx])
        if len(all_rows) != len(y) or len(np.unique(all_rows)) != len(y):
            raise RuntimeError("Train/val/test overlap or do not cover all rows")

        # Same canonical row IDs and class stratification as FedProto.
        split_names = np.empty(len(y), dtype=object)
        split_names[train_idx] = "train"
        split_names[val_idx] = "validation"
        split_names[test_idx] = "test"
        common_mask = np.zeros(len(y), dtype=bool)
        common_mask[self.common_original_rows] = True
        pd.DataFrame({
            "original_csv_row_id": indices,
            "semantic_label": semantic_values,
            "local_label_id": local_labels,
            "split": split_names,
            "common_5000": common_mask.astype(int),
        }).to_csv(self.output_dir / "shared_split_manifest.csv", index=False)
        pd.DataFrame({
            "test_position": self.common_test_positions,
            "original_row": self.common_original_rows,
            "semantic_label": semantic_values[self.common_original_rows],
            "local_label_id": local_labels[self.common_original_rows],
        }).to_csv(self.output_dir / "common_test_rows.csv", index=False)

        def hash_rows(rows):
            return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()

        verification = {
            "seed": self.seed,
            "client": self.client_id,
            "train_samples": int(len(train_idx)),
            "validation_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
            "common_test_samples": int(len(self.common_original_rows)),
            "train_rows_sha256": hash_rows(train_idx),
            "validation_rows_sha256": hash_rows(val_idx),
            "test_rows_sha256": hash_rows(test_idx),
            "common_test_rows_sha256": hash_rows(self.common_original_rows),
        }
        (self.output_dir / "split_verification.json").write_text(
            json.dumps(verification, indent=2), encoding="utf-8"
        )
        if getattr(self.args, "fedproto_manifest", None):
            fed = pd.read_csv(self.args.fedproto_manifest)
            if "original_csv_row_id" not in fed or "split" not in fed:
                raise ValueError("FedProto manifest requires original_csv_row_id and split columns")
            if len(fed) != len(y) or fed["original_csv_row_id"].duplicated().any():
                raise ValueError("FedProto manifest has different row count or duplicate IDs")
            expected = pd.DataFrame({"original_csv_row_id": indices, "split": split_names})
            merged = expected.merge(
                fed[["original_csv_row_id", "split"]],
                on="original_csv_row_id", how="left", validate="one_to_one", suffixes=("_alignfed", "_fedproto")
            )
            if not np.array_equal(
                merged["split_alignfed"].to_numpy(), merged["split_fedproto"].to_numpy()
            ):
                raise ValueError("AlignFed and FedProto split row membership differ")
            if "common_5000" in fed:
                matched = expected[["original_csv_row_id"]].merge(
                    fed[["original_csv_row_id", "common_5000"]],
                    on="original_csv_row_id", validate="one_to_one"
                )
                if not np.array_equal(
                    matched["common_5000"].astype(bool).to_numpy(), common_mask
                ):
                    raise ValueError("AlignFed and FedProto common-5000 rows differ")
            print("[Client1] FedProto split manifest: exact row match", flush=True)

        scaler = StandardScaler()

        X_train = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])
        X_test = scaler.transform(X[test_idx])

        self.splits = {
            "train": (
                X_train[..., None].astype(np.float32),
                y[train_idx],
            ),
            "val": (
                X_val[..., None].astype(np.float32),
                y[val_idx],
            ),
            "test": (
                X_test[..., None].astype(np.float32),
                y[test_idx],
            ),
        }

        self.input_shape = (X.shape[1], 1)

        classes = np.unique(y[train_idx])

        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y[train_idx],
        )

        class_weights = dict(
            zip(
                map(int, classes),
                map(float, weights),
            )
        )

        self.class_weight_tensor = self.tf.constant(
            [
                class_weights.get(i, 0.0)
                for i in range(self.args.num_global_classes)
            ],
            dtype=self.tf.float32,
        )

        for name, rows in {
            "train": train_idx,
            "val": val_idx,
            "test": test_idx,
        }.items():
            pd.DataFrame({
                "original_row": rows,
                "local_label_id": local_labels[rows],
                "global_id": y[rows],
                "semantic_label": semantic_values[rows],
            }).to_csv(
                self.output_dir / f"{name}_split_manifest.csv",
                index=False,
            )

        digest = hashlib.sha256()

        with csv_path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024), b""
            ):
                digest.update(chunk)

        metadata = {
            "seed": self.seed,
            "client": self.client_id,
            "dataset": str(csv_path),
            "dataset_sha256": digest.hexdigest(),
            "rows": len(y),
            "features": feature_df.columns.tolist(),
            "train_samples": len(train_idx),
            "validation_samples": len(val_idx),
            "test_samples": len(test_idx),
            "local_to_global": self.local_to_global,
            "local_to_semantic": self.local_to_semantic,
        }

        (
            self.output_dir / "data_metadata.json"
        ).write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        print(
            f"[Client1] Train={len(train_idx)} "
            f"Val={len(val_idx)} Test={len(test_idx)}",
            flush=True,
        )

    def _build_model(self):
        tf = self.tf
        L = tf.keras.layers

        inputs = L.Input(
            shape=self.input_shape,
            name="client1_input",
        )

        x = L.Conv1D(
            64, 3, activation="relu",
            name="private_conv1",
        )(inputs)
        x = L.BatchNormalization()(x)
        x = L.MaxPooling1D(2)(x)
        x = L.Dropout(0.25)(x)

        x = L.Conv1D(
            128, 3, activation="relu",
            name="private_conv2",
        )(x)
        x = L.BatchNormalization()(x)
        x = L.MaxPooling1D(2)(x)
        x = L.Dropout(0.25)(x)

        x = L.Conv1D(
            128, 3, activation="relu",
            name="private_conv3",
        )(x)
        x = L.BatchNormalization()(x)

        x = L.GlobalAveragePooling1D()(x)

        x = L.Dense(
            16, activation="relu",
            name="private_dense",
        )(x)

        embedding = L.Dense(
            self.args.embedding_dim,
            activation="relu",
            name="alignment_embedding",
        )(x)

        self.extractor = tf.keras.Model(
            inputs, embedding,
            name="AlignFed_Client1_PrivateCNN",
        )

        header_input = L.Input(
            shape=(self.args.embedding_dim,)
        )

        header_output = L.Dense(
            self.args.num_global_classes,
            name="shared_classifier",
        )(header_input)

        self.header = tf.keras.Model(
            header_input, header_output,
            name="AlignFed_SharedClassifier",
        )

        self.extractor(
            tf.zeros((1, *self.input_shape))
        )
        self.header(
            tf.zeros((1, self.args.embedding_dim))
        )

        self.allowed_tensor = tf.constant(
            self.allowed, dtype=tf.int32
        )

        global_to_position = [
            self.allowed.index(i) if i in self.allowed else -1
            for i in range(self.args.num_global_classes)
        ]

        self.global_to_position = tf.constant(
            global_to_position, dtype=tf.int32
        )

    def local_train(self, targets, rnd):
        tf = self.tf

        X, y = self.splits["train"]
        batch_size = self.args.batch_size or 1024

        if tuple(targets.shape) != (
            self.args.num_global_classes,
            self.args.embedding_dim,
        ):
            raise ValueError("Target-point shape mismatch")

        dataset = (
            tf.data.Dataset
            .from_tensor_slices((X, y))
            .shuffle(
                len(y),
                seed=self.seed + rnd,
                reshuffle_each_iteration=True,
            )
            .batch(batch_size)
        )

        total_loss_sum = 0.0
        ce_sum = 0.0
        alignment_sum = 0.0
        correct = 0
        processed = 0

        start = time.monotonic()

        for _ in range(self.args.local_epochs):
            for xb, yb in dataset:
                with tf.GradientTape() as tape:
                    z = self.extractor(
                        xb, training=True
                    )

                    logits = self.header(
                        z, training=True
                    )

                    local_logits = tf.gather(
                        logits,
                        self.allowed_tensor,
                        axis=1,
                    )

                    local_y = tf.gather(
                        self.global_to_position, yb
                    )

                    ce_per_sample = self.loss_fn(
                        local_y, local_logits
                    )

                    sample_weights = tf.gather(
                        self.class_weight_tensor, yb
                    )

                    ce_loss = tf.reduce_mean(
                        ce_per_sample * sample_weights
                    )

                    target_batch = tf.gather(
                        targets, yb
                    )

                    alignment_loss = tf.reduce_mean(
                        tf.reduce_sum(
                            tf.square(z - target_batch),
                            axis=1,
                        )
                    )

                    total_loss = (
                        ce_loss
                        + self.args.alignment_weight
                        * alignment_loss
                    )

                variables = (
                    self.extractor.trainable_variables
                    + self.header.trainable_variables
                )

                gradients = tape.gradient(
                    total_loss, variables
                )

                pairs = [
                    (g, v)
                    for g, v in zip(gradients, variables)
                    if g is not None
                ]

                self.optimizer.apply_gradients(pairs)

                predictions = tf.gather(
                    self.allowed_tensor,
                    tf.argmax(
                        local_logits,
                        axis=1,
                        output_type=tf.int32,
                    ),
                )

                n = int(tf.shape(yb)[0].numpy())

                correct += int(
                    tf.reduce_sum(
                        tf.cast(
                            tf.equal(predictions, yb),
                            tf.int32,
                        )
                    ).numpy()
                )

                processed += n
                total_loss_sum += float(
                    total_loss.numpy()
                ) * n
                ce_sum += float(ce_loss.numpy()) * n
                alignment_sum += float(
                    alignment_loss.numpy()
                ) * n

        denominator = max(processed, 1)

        return {
            "train_total_loss": total_loss_sum / denominator,
            "train_classification_loss": ce_sum / denominator,
            "train_alignment_loss": alignment_sum / denominator,
            "train_accuracy": correct / denominator,
            "processed_samples": processed,
            "local_training_seconds": (
                time.monotonic() - start
            ),
        }

    def evaluate(self, split):
        tf = self.tf

        if split not in self.splits:
            raise ValueError(f"Unknown split: {split}")

        X, y = self.splits[split]
        batch_size = self.args.batch_size or 1024

        predictions = []

        for start in range(0, len(X), batch_size):
            xb = tf.convert_to_tensor(
                X[start:start + batch_size]
            )

            z = self.extractor(
                xb, training=False
            )

            logits = self.header(
                z, training=False
            )

            local_logits = tf.gather(
                logits,
                self.allowed_tensor,
                axis=1,
            )

            positions = tf.argmax(
                local_logits,
                axis=1,
                output_type=tf.int32,
            )

            predicted = tf.gather(
                self.allowed_tensor, positions
            )

            predictions.append(predicted.numpy())

        pred = np.concatenate(predictions)

        mp, mr, mf, _ = precision_recall_fscore_support(
            y, pred,
            labels=self.allowed,
            average="macro",
            zero_division=0,
        )

        wp, wr, wf, _ = precision_recall_fscore_support(
            y, pred,
            labels=self.allowed,
            average="weighted",
            zero_division=0,
        )

        metrics = {
            "accuracy": float(
                accuracy_score(y, pred)
            ),
            "macro_precision": float(mp),
            "macro_recall": float(mr),
            "macro_f1": float(mf),
            "weighted_precision": float(wp),
            "weighted_recall": float(wr),
            "weighted_f1": float(wf),
            "samples": int(len(y)),
        }

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y, pred,
                labels=self.allowed,
                zero_division=0,
            )
        )

        return metrics, (
            y,
            pred,
            precision,
            recall,
            f1,
            support,
        )

# ============================================================
# Independent gRPC runner (preserves Client1 learning code)
# ============================================================

def pack_arrays(arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **{f"arr_{i}": np.asarray(v) for i, v in enumerate(arrays)})
    return buffer.getvalue()


def unpack_arrays(payload):
    if not payload:
        raise ValueError("Empty payload")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        keys = [f"arr_{i}" for i in range(len(data.files))]
        if set(keys) != set(data.files):
            raise ValueError("Unexpected array keys")
        return [data[k].copy() for k in keys]


def save_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def wait_for_version(stub, pb2, seed, expected, poll_seconds, timeout_seconds):
    start = time.monotonic()
    while True:
        response = stub.GetSharedWeights(
            pb2.EmptyRequest(client_id="client1", seed=seed), timeout=60
        )
        if response.ready and response.round == expected:
            return response
        if response.ready and response.round > expected:
            raise RuntimeError(f"Server advanced to {response.round}; expected {expected}")
        if time.monotonic() - start > timeout_seconds:
            raise TimeoutError(f"Timed out waiting for global version {expected}")
        time.sleep(poll_seconds)


def send_update(stub, pb2, weights, round_number, samples, seed):
    request = pb2.SharedUpdate(
        weights=pack_arrays(weights),
        round=round_number,
        num_samples=samples,
        client_id="client1",
        seed=seed,
    )
    response = stub.SendSharedUpdate(request, timeout=120)
    if not response.ok:
        raise RuntimeError(f"Server rejected round {round_number}: {response.message}")
    return request.ByteSize()


def main():
    import tensorflow as tf
    import myproto_pb2 as pb2
    import myproto_pb2_grpc as pb2_grpc
    from sklearn.metrics import confusion_matrix

    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="AlignFed Experiment 1 Client 1")
    parser.add_argument("--dataset-dir", default=str(fixed_proto.DATA))
    parser.add_argument("--mapping", default=str(fixed_proto.MAPPING))
    parser.add_argument("--output-dir", default=str(base_dir / "results"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--embedding-dim", type=int, default=8)
    parser.add_argument("--num-global-classes", type=int, default=61)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--alignment-weight", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--label-column", default="local_label_id")
    parser.add_argument("--server", default="localhost:50053")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--wait-timeout", type=float, default=86400.0)
    parser.add_argument("--fedproto-manifest", default=None,
                        help="Optional FedProto shared_split_manifest.csv for strict row verification")
    args = parser.parse_args()

    if not args.dataset_dir:
        parser.error("Supply --dataset-dir or set ALIGNFED_DATASET_DIR")
    if not Path(args.dataset_dir).is_dir():
        parser.error(f"Dataset directory not found: {args.dataset_dir}")
    if not Path(args.mapping).is_file():
        parser.error(f"Mapping file not found: {args.mapping}")
    if args.rounds < 1 or args.local_epochs < 1:
        parser.error("rounds and local-epochs must be positive")

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    mapping = json.loads(Path(args.mapping).read_text(encoding="utf-8"))
    if mapping != json.loads(fixed_proto.MAPPING.read_text()):
        raise ValueError("Use the Experiment1 canonical mapping.")
    client = Client1(args.dataset_dir, mapping, args, tf)
    train_count = len(client.splits["train"][1])
    if train_count <= 0:
        raise ValueError("No training samples")

    channel = grpc.insecure_channel(args.server, options=[
        ("grpc.max_send_message_length", 100 * 1024 * 1024),
        ("grpc.max_receive_message_length", 100 * 1024 * 1024),
    ])
    grpc.channel_ready_future(channel).result(timeout=120)
    stub = pb2_grpc.AggregatorStub(channel)
    logging.info("Client1 connected to AlignFed server %s", args.server)

    upload_bytes = 0
    download_bytes = 0
    start_time = time.monotonic()
    try:
        # Round 0: register initial shared classifier.
        upload_bytes += send_update(
            stub, pb2, client.header.get_weights(), 0, train_count, args.seed
        )
        initial = wait_for_version(
            stub, pb2, args.seed, 0, args.poll_seconds, args.wait_timeout
        )
        if not initial.alignment_targets:
            raise RuntimeError("Missing initial alignment targets")
        targets_list = unpack_arrays(initial.alignment_targets)
        if len(targets_list) != 1:
            raise RuntimeError("Invalid target payload")
        targets = tf.convert_to_tensor(targets_list[0], dtype=tf.float32)
        client.header.set_weights(unpack_arrays(initial.weights))
        download_bytes += initial.ByteSize()

        for rnd in range(1, args.rounds + 1):
            train_stats = client.local_train(targets, rnd)
            upload_bytes += send_update(
                stub, pb2, client.header.get_weights(), rnd, train_count, args.seed
            )
            # Strict barrier: wait until all six updates are aggregated.
            global_response = wait_for_version(
                stub, pb2, args.seed, rnd, args.poll_seconds, args.wait_timeout
            )
            client.header.set_weights(unpack_arrays(global_response.weights))
            download_bytes += global_response.ByteSize()
            validation, _ = client.evaluate("val")
            save_csv(client.output_dir / "round_metrics.csv", {
                "seed": args.seed, "client": "client1", "round": rnd,
                **train_stats,
                "val_accuracy": validation["accuracy"],
                "val_macro_precision": validation["macro_precision"],
                "val_macro_recall": validation["macro_recall"],
                "val_macro_f1": validation["macro_f1"],
                "cumulative_upload_bytes": upload_bytes,
                "cumulative_download_bytes": download_bytes,
            })
            logging.info("Client1 round %d/%d val macro-F1 %.5f", rnd, args.rounds, validation["macro_f1"])

        # Test only after the final global classifier has been installed.
        metrics, details = client.evaluate("test")
        y_true, y_pred, precision, recall, f1, support = details
        cm = confusion_matrix(y_true, y_pred, labels=client.allowed)
        pd.DataFrame(cm, index=client.allowed, columns=client.allowed).to_csv(
            client.output_dir / "final_confusion_matrix.csv"
        )
        class_rows = []
        for i, class_id in enumerate(client.allowed):
            fp = int(cm[:, i].sum() - cm[i, i])
            tn = int(cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i])
            class_rows.append({
                "global_class_id": class_id,
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
                "fpr": fp / (fp + tn) if fp + tn else 0.0,
            })
        pd.DataFrame(class_rows).to_csv(
            client.output_dir / "final_per_class_metrics.csv", index=False
        )
        result = {
            "seed": args.seed, "client": "client1", "rounds": args.rounds,
            "train_samples": train_count,
            "validation_samples": len(client.splits["val"][1]),
            "test_samples": len(client.splits["test"][1]),
            "common_test_samples": len(client.common_original_rows),
            **metrics,
            "upload_bytes": upload_bytes,
            "download_bytes": download_bytes,
            "total_communication_bytes": upload_bytes + download_bytes,
            "total_runtime_seconds": time.monotonic() - start_time,
        }
        (client.output_dir / "final_metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        logging.info("Client1 completed: test macro-F1 %.5f", metrics["macro_f1"])
    finally:
        channel.close()


if __name__ == "__main__":
    main()
