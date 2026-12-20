
#!/usr/bin/env python3.10

import json
import argparse
import csv
import io
import logging
import random
import grpc
import hashlib
import time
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


class Client3:
    idx = 3

    def __init__(self, dataset_dir, mapping, args, tf):
        self.tf = tf
        self.args = args
        self.seed = int(args.seed)
        self.client_id = "client3"
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = (
            Path(args.output_dir)
            / f"seed_{self.seed}"
            / "client3"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.local_to_global, self.local_to_semantic = (
            self._load_mapping(mapping)
        )

        self.allowed = sorted(self.local_to_global.values())
        self.num_classes = len(self.allowed)

        if len(set(self.allowed)) != self.num_classes:
            raise ValueError("Duplicate global class IDs")

        if not self.allowed:
            raise ValueError("Client3 has no mapped classes")

        if (
            min(self.allowed) < 0
            or max(self.allowed) >= args.num_global_classes
        ):
            raise ValueError("Global class IDs out of range")

        self._load_data()
        self._build_model()

        self.optimizer = tf.keras.optimizers.Adam(
            learning_rate=args.lr,
            clipnorm=1.0,
        )

        self.loss_fn = (
            tf.keras.losses.SparseCategoricalCrossentropy(
                from_logits=True,
                reduction="none",
            )
        )

        print(
            f"[Client3] Ready | "
            f"classes={self.num_classes} | "
            f"features={self.input_shape[0]}",
            flush=True,
        )

    def _load_mapping(self, mapping):
        if "client3" not in mapping:
            raise KeyError("client3 missing from mapping")

        raw = mapping["client3"].get("local_to_global")

        if not isinstance(raw, dict):
            raise ValueError(
                "Missing client3.local_to_global"
            )

        local_to_global = {}
        local_to_semantic = {}

        for key, entry in raw.items():
            local_id = int(key)

            local_to_global[local_id] = int(
                entry["global_id"]
            )

            local_to_semantic[local_id] = str(
                entry["semantic_label"]
            ).strip()

        if sorted(local_to_global) != list(
            range(len(local_to_global))
        ):
            raise ValueError(
                "Local class IDs must be contiguous"
            )

        return local_to_global, local_to_semantic

    def _load_data(self):
        csv_path = (
            self.dataset_dir
            / "D3_UNSW-NB15_FedProto_mapped.csv"
        )

        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        df = fixed_proto.read_frame(self.client_id, csv_path, self.output_dir)

        df["__original_row_id__"] = np.arange(
            len(df),
            dtype=np.int64,
        )

        df.columns = (
            df.columns.astype(str)
            .str.replace("\ufeff", "", regex=False)
            .str.strip()
        )

        label_col = self.args.label_column

        required = {
            label_col,
            "semantic_label",
        }

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        df = df.dropna(
            subset=[label_col, "semantic_label"]
        ).copy().reset_index(drop=True)

        raw_y = pd.to_numeric(
            df[label_col],
            errors="raise",
        ).to_numpy()

        if not np.all(
            np.equal(raw_y, np.floor(raw_y))
        ):
            raise ValueError("Non-integer local labels")

        local_y = raw_y.astype(np.int32)

        semantic = (
            df["semantic_label"]
            .astype(str)
            .str.strip()
            .to_numpy()
        )

        observed = set(
            map(int, np.unique(local_y))
        )
        expected = set(self.local_to_global)

        if observed != expected:
            raise ValueError(
                f"Mapping mismatch: "
                f"observed={sorted(observed)}, "
                f"expected={sorted(expected)}"
            )

        for local_id in sorted(expected):
            actual_names = set(
                semantic[local_y == local_id]
            )

            expected_name = (
                self.local_to_semantic[local_id]
            )

            if actual_names != {expected_name}:
                raise ValueError(
                    f"Semantic mismatch for "
                    f"local class {local_id}: "
                    f"{actual_names} != "
                    f"{expected_name}"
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
            "__original_row_id__",
        }

        features = (
            fixed_proto.features(df)
        )

        features = features.replace(
            [np.inf, -np.inf],
            np.nan,
        ).fillna(0.0)

        if features.shape[1] == 0:
            raise ValueError("No numeric features")

        X = features.to_numpy(
            dtype=np.float32
        )

        global_y = np.asarray(
            [
                self.local_to_global[int(label)]
                for label in local_y
            ],
            dtype=np.int32,
        )

        original_rows = df[
            "__original_row_id__"
        ].to_numpy(dtype=np.int64)

        indices = np.arange(
            len(local_y),
            dtype=np.int64,
        )

        train_val_idx, test_idx = (
            fixed_proto.partition(self.client_id, "test", indices, stratify=local_y)
        )

        train_idx, val_idx = (
            fixed_proto.partition(self.client_id, "validation", train_val_idx, stratify=local_y[train_val_idx])
        )

        test_positions = np.arange(
            len(test_idx),
            dtype=np.int64,
        )

        if len(test_positions) > 5000:
            common_positions, _ = (
                fixed_proto.partition(self.client_id, "common", test_positions, stratify=local_y[test_idx])
            )
        else:
            common_positions = test_positions

        self.common_test_positions = (
            np.asarray(
                common_positions,
                dtype=np.int64,
            )
        )

        self.test_original_row_ids = (
            original_rows[test_idx]
        )

        self.common_original_row_ids = (
            self.test_original_row_ids[
                self.common_test_positions
            ]
        )

        self.scaler = StandardScaler()

        X_train = self.scaler.fit_transform(
            X[train_idx]
        )

        X_val = self.scaler.transform(
            X[val_idx]
        )

        X_test = self.scaler.transform(
            X[test_idx]
        )

        self.splits = {
            "train": (
                X_train[..., None].astype(
                    np.float32
                ),
                global_y[train_idx],
            ),
            "val": (
                X_val[..., None].astype(
                    np.float32
                ),
                global_y[val_idx],
            ),
            "test": (
                X_test[..., None].astype(
                    np.float32
                ),
                global_y[test_idx],
            ),
        }

        self.input_shape = (
            X.shape[1],
            1,
        )

        classes = np.unique(
            global_y[train_idx]
        )

        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=global_y[train_idx],
        )

        class_weight_map = {
            int(k): float(v)
            for k, v in zip(
                classes,
                weights,
            )
        }

        self.class_weight_tensor = (
            self.tf.constant(
                [
                    class_weight_map.get(i, 0.0)
                    for i in range(
                        self.args.num_global_classes
                    )
                ],
                dtype=self.tf.float32,
            )
        )

        manifest = pd.DataFrame({
            "original_csv_row_id": original_rows,
            "semantic_label": semantic,
            "local_label_id": local_y,
            "global_id": global_y,
            "split": "unassigned",
            "common_5000": False,
        })

        manifest.loc[
            train_idx, "split"
        ] = "train"

        manifest.loc[
            val_idx, "split"
        ] = "validation"

        manifest.loc[
            test_idx, "split"
        ] = "test"

        manifest.loc[
            test_idx[self.common_test_positions],
            "common_5000",
        ] = True

        manifest.to_csv(
            self.output_dir
            / f"client3_split_manifest_seed{self.seed}.csv",
            index=False,
        )

        # Optional strict verification against FedProto split membership.
        if self.args.fedproto_manifest:
            reference = pd.read_csv(self.args.fedproto_manifest)
            expected_cols = {"original_csv_row_id", "split"}
            if not expected_cols.issubset(reference.columns):
                raise ValueError("FedProto manifest missing original_csv_row_id/split")
            current = manifest[["original_csv_row_id", "split"]].copy()
            reference = reference[["original_csv_row_id", "split"]].copy()
            if (reference["original_csv_row_id"].duplicated().any()
                    or current["original_csv_row_id"].duplicated().any()):
                raise ValueError("Duplicate original row IDs in split manifest")
            current = current.sort_values("original_csv_row_id").reset_index(drop=True)
            reference = reference.sort_values("original_csv_row_id").reset_index(drop=True)
            reference["split"] = reference["split"].replace({"val": "validation"})
            if not current.equals(reference):
                raise RuntimeError("AlignFed/FedProto Client3 split membership differs")
            logging.info("Client3 exact FedProto split rows verified")

        digest = hashlib.sha256()

        with csv_path.open("rb") as f:
            for chunk in iter(
                lambda: f.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        metadata = {
            "seed": self.seed,
            "client": "client3",
            "method": "AlignFed",
            "dataset": str(csv_path),
            "dataset_sha256": digest.hexdigest(),
            "rows_after_filter": len(local_y),
            "features": features.columns.tolist(),
            "train_rows": len(train_idx),
            "validation_rows": len(val_idx),
            "test_rows": len(test_idx),
            "common_subset_rows": len(
                self.common_test_positions
            ),
            "local_to_global": (
                self.local_to_global
            ),
            "local_to_semantic": (
                self.local_to_semantic
            ),
            "split_rule": "stratified_70_15_15",
            "scaler": "StandardScaler_train_only",
            "architecture": (
                "CNN_64_128_Dense16_Dense8"
            ),
            "batch_size": int(self.args.batch_size),
            "learning_rate": float(self.args.lr),
        }

        (
            self.output_dir
            / f"client3_split_metadata_seed{self.seed}.json"
        ).write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        print(
            f"[Client3] Train={len(train_idx):,} "
            f"Val={len(val_idx):,} "
            f"Test={len(test_idx):,}",
            flush=True,
        )

    def _build_model(self):
        tf = self.tf
        L = tf.keras.layers

        inputs = L.Input(
            shape=self.input_shape,
            name="client3_input",
        )

        x = L.Conv1D(
            64,
            3,
            padding="valid",
            activation="relu",
            name="private_conv1",
        )(inputs)

        x = L.BatchNormalization(
            name="private_bn1"
        )(x)

        x = L.MaxPooling1D(
            2,
            name="private_pool1",
        )(x)

        x = L.Conv1D(
            128,
            3,
            padding="valid",
            activation="relu",
            name="private_conv2",
        )(x)

        x = L.BatchNormalization(
            name="private_bn2"
        )(x)

        x = L.MaxPooling1D(
            2,
            name="private_pool2",
        )(x)

        x = L.GlobalAveragePooling1D(
            name="private_global_average_pool"
        )(x)

        x = L.Dense(
            16,
            activation="relu",
            name="private_dense",
        )(x)

        embeddings = L.Dense(
            self.args.embedding_dim,
            activation="relu",
            name="alignment_embedding",
        )(x)

        self.extractor = tf.keras.Model(
            inputs,
            embeddings,
            name="AlignFed_Client3_PrivateCNN",
        )

        header_input = L.Input(
            shape=(self.args.embedding_dim,),
            name="shared_classifier_input",
        )

        header_output = L.Dense(
            self.args.num_global_classes,
            activation=None,
            name="shared_classifier_logits",
        )(header_input)

        self.header = tf.keras.Model(
            header_input,
            header_output,
            name="AlignFed_SharedClassifier",
        )

        self.extractor(
            tf.zeros(
                (1, *self.input_shape)
            )
        )

        self.header(
            tf.zeros(
                (1, self.args.embedding_dim)
            )
        )

        self.allowed_tensor = tf.constant(
            self.allowed,
            dtype=tf.int32,
        )

        global_to_position = np.full(
            self.args.num_global_classes,
            -1,
            dtype=np.int32,
        )

        for position, global_id in enumerate(
            self.allowed
        ):
            global_to_position[
                global_id
            ] = position

        self.global_to_position = (
            tf.constant(
                global_to_position,
                dtype=tf.int32,
            )
        )

    def local_train(self, targets, rnd):
        tf = self.tf

        X, y = self.splits["train"]

        batch_size = (
            self.args.batch_size or 512
        )

        targets = tf.convert_to_tensor(
            targets,
            dtype=tf.float32,
        )

        expected_shape = (
            self.args.num_global_classes,
            self.args.embedding_dim,
        )

        if tuple(targets.shape) != expected_shape:
            raise ValueError(
                f"Target shape {targets.shape} "
                f"!= {expected_shape}"
            )

        dataset = (
            tf.data.Dataset
            .from_tensor_slices((X, y))
            .shuffle(
                len(y),
                seed=self.seed + int(rnd),
                reshuffle_each_iteration=True,
            )
            .batch(batch_size)
        )

        total_sum = 0.0
        ce_sum = 0.0
        align_sum = 0.0
        correct = 0
        processed = 0

        start_time = time.monotonic()

        for _ in range(self.args.local_epochs):
            for xb, yb in dataset:
                with tf.GradientTape() as tape:
                    embeddings = self.extractor(
                        xb,
                        training=True,
                    )

                    logits = self.header(
                        embeddings,
                        training=True,
                    )

                    local_logits = tf.gather(
                        logits,
                        self.allowed_tensor,
                        axis=1,
                    )

                    local_y = tf.gather(
                        self.global_to_position,
                        yb,
                    )

                    per_sample_ce = self.loss_fn(
                        local_y,
                        local_logits,
                    )

                    sample_weights = tf.gather(
                        self.class_weight_tensor,
                        yb,
                    )

                    classification_loss = (
                        tf.reduce_mean(
                            per_sample_ce
                            * sample_weights
                        )
                    )

                    target_batch = tf.gather(
                        targets,
                        yb,
                    )

                    alignment_loss = (
                        tf.reduce_mean(
                            tf.reduce_sum(
                                tf.square(
                                    embeddings
                                    - target_batch
                                ),
                                axis=1,
                            )
                        )
                    )

                    total_loss = (
                        classification_loss
                        + self.args.alignment_weight
                        * alignment_loss
                    )

                variables = (
                    self.extractor.trainable_variables
                    + self.header.trainable_variables
                )

                gradients = tape.gradient(
                    total_loss,
                    variables,
                )

                gradient_pairs = [
                    (grad, var)
                    for grad, var in zip(
                        gradients,
                        variables,
                    )
                    if grad is not None
                ]

                self.optimizer.apply_gradients(
                    gradient_pairs
                )

                predicted_positions = tf.argmax(
                    local_logits,
                    axis=1,
                    output_type=tf.int32,
                )

                predictions = tf.gather(
                    self.allowed_tensor,
                    predicted_positions,
                )

                batch_n = int(
                    tf.shape(yb)[0].numpy()
                )

                correct += int(
                    tf.reduce_sum(
                        tf.cast(
                            tf.equal(
                                predictions,
                                yb,
                            ),
                            tf.int32,
                        )
                    ).numpy()
                )

                processed += batch_n

                total_sum += (
                    float(total_loss.numpy())
                    * batch_n
                )

                ce_sum += (
                    float(
                        classification_loss.numpy()
                    )
                    * batch_n
                )

                align_sum += (
                    float(
                        alignment_loss.numpy()
                    )
                    * batch_n
                )

        denominator = max(
            processed,
            1,
        )

        return {
            "train_total_loss": (
                total_sum / denominator
            ),
            "train_classification_loss": (
                ce_sum / denominator
            ),
            "train_alignment_loss": (
                align_sum / denominator
            ),
            "train_accuracy": (
                correct / denominator
            ),
            "processed_samples": processed,
            "local_training_seconds": (
                time.monotonic()
                - start_time
            ),
        }

    def predict(self, split):
        tf = self.tf

        if split not in self.splits:
            raise ValueError(
                f"Unknown split: {split}"
            )

        X, y = self.splits[split]

        batch_size = (
            self.args.batch_size or 512
        )

        predictions = []
        probabilities = []
        all_embeddings = []

        for start in range(
            0,
            len(X),
            batch_size,
        ):
            xb = tf.convert_to_tensor(
                X[start:start + batch_size]
            )

            embeddings = self.extractor(
                xb,
                training=False,
            )

            logits = self.header(
                embeddings,
                training=False,
            )

            local_logits = tf.gather(
                logits,
                self.allowed_tensor,
                axis=1,
            )

            batch_probabilities = (
                tf.nn.softmax(
                    local_logits,
                    axis=1,
                )
            )

            positions = tf.argmax(
                batch_probabilities,
                axis=1,
                output_type=tf.int32,
            )

            batch_predictions = tf.gather(
                self.allowed_tensor,
                positions,
            )

            predictions.append(
                batch_predictions.numpy()
            )

            probabilities.append(
                batch_probabilities.numpy()
            )

            all_embeddings.append(
                embeddings.numpy()
            )

        return (
            y,
            np.concatenate(predictions),
            np.concatenate(probabilities),
            np.concatenate(all_embeddings),
        )

    def evaluate(self, split):
        y, pred, _, _ = self.predict(split)

        mp, mr, mf1, _ = (
            precision_recall_fscore_support(
                y,
                pred,
                labels=self.allowed,
                average="macro",
                zero_division=0,
            )
        )

        wp, wr, wf1, _ = (
            precision_recall_fscore_support(
                y,
                pred,
                labels=self.allowed,
                average="weighted",
                zero_division=0,
            )
        )

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y,
                pred,
                labels=self.allowed,
                zero_division=0,
            )
        )

        metrics = {
            "accuracy": float(
                accuracy_score(y, pred)
            ),
            "macro_precision": float(mp),
            "macro_recall": float(mr),
            "macro_f1": float(mf1),
            "weighted_precision": float(wp),
            "weighted_recall": float(wr),
            "weighted_f1": float(wf1),
            "samples": int(len(y)),
        }

        return metrics, (
            y,
            pred,
            precision,
            recall,
            f1,
            support,
        )

    def save_embeddings(self):
        y, pred, _, embeddings = (
            self.predict("test")
        )

        positions = (
            self.common_test_positions
        )

        selected = embeddings[positions]

        result = pd.DataFrame(
            selected,
            columns=[
                f"embedding_dim_{i + 1}"
                for i in range(
                    selected.shape[1]
                )
            ],
        )

        result.insert(
            0,
            "original_csv_row_id",
            self.common_original_row_ids,
        )

        result.insert(
            1,
            "test_sample_index",
            positions,
        )

        result["true_global_id"] = (
            y[positions]
        )

        result["pred_global_id"] = (
            pred[positions]
        )

        global_to_semantic = {
            global_id: (
                self.local_to_semantic[local_id]
            )
            for local_id, global_id
            in self.local_to_global.items()
        }

        result["semantic_label"] = [
            global_to_semantic[int(gid)]
            for gid in y[positions]
        ]

        output_path = (
            self.output_dir
            / f"client3_alignfed_embeddings_seed{self.seed}.csv"
        )

        result.to_csv(
            output_path,
            index=False,
        )

        return result


# ============================================================
# Independent gRPC runner (preserves Client3 learning code)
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
            pb2.EmptyRequest(client_id="client3", seed=seed), timeout=60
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
        client_id="client3",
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
    parser = argparse.ArgumentParser(description="AlignFed Experiment 1 Client 3")
    parser.add_argument("--dataset-dir", default=str(fixed_proto.DATA))
    parser.add_argument("--mapping", default=str(fixed_proto.MAPPING))
    parser.add_argument("--output-dir", default=str(base_dir / "results"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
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
    client = Client3(args.dataset_dir, mapping, args, tf)
    train_count = len(client.splits["train"][1])
    if train_count <= 0:
        raise ValueError("No training samples")

    channel = grpc.insecure_channel(args.server, options=[
        ("grpc.max_send_message_length", 100 * 1024 * 1024),
        ("grpc.max_receive_message_length", 100 * 1024 * 1024),
    ])
    grpc.channel_ready_future(channel).result(timeout=120)
    stub = pb2_grpc.AggregatorStub(channel)
    logging.info("Client3 connected to AlignFed server %s", args.server)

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
                "seed": args.seed, "client": "client3", "round": rnd,
                **train_stats,
                "val_accuracy": validation["accuracy"],
                "val_macro_precision": validation["macro_precision"],
                "val_macro_recall": validation["macro_recall"],
                "val_macro_f1": validation["macro_f1"],
                "cumulative_upload_bytes": upload_bytes,
                "cumulative_download_bytes": download_bytes,
            })
            logging.info("Client3 round %d/%d val macro-F1 %.5f", rnd, args.rounds, validation["macro_f1"])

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
            "seed": args.seed, "client": "client3", "rounds": args.rounds,
            "train_samples": train_count,
            "validation_samples": len(client.splits["val"][1]),
            "test_samples": len(client.splits["test"][1]),
            "common_test_samples": len(client.common_original_row_ids),
            **metrics,
            "upload_bytes": upload_bytes,
            "download_bytes": download_bytes,
            "total_communication_bytes": upload_bytes + download_bytes,
            "total_runtime_seconds": time.monotonic() - start_time,
        }
        (client.output_dir / "final_metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        client.save_embeddings()
        logging.info("Client3 completed: test macro-F1 %.5f", metrics["macro_f1"])
    finally:
        channel.close()


if __name__ == "__main__":
    main()
