
#!/usr/bin/env python3.10
"""AlignFed-style Client 6: CIC-IoT-IDAD-2024.

Used by the six-client single-process coordinator.
No FedProto RPC, prototype exchange, or client_common.py.
"""

import json
import hashlib
import argparse
import csv
import io
import logging
import random
import grpc
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fixed_protocol as fixed_proto

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)


class Client6:
    idx = 6

    def __init__(self, dataset_dir, mapping, args, tf):
        self.tf = tf
        self.args = args
        self.seed = int(args.seed)
        self.client_id = "client6"
        self.batch_size = int(args.batch_size)
        self.round_history = []
        self.started = time.perf_counter()

        self.output_dir = (
            Path(args.output_dir)
            / f"seed_{self.seed}"
            / "client6"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        raw_mapping = mapping["client6"]["local_to_global"]

        self.local_to_global = {
            int(k): int(v["global_id"])
            for k, v in raw_mapping.items()
        }
        self.local_to_semantic = {
            int(k): str(v["semantic_label"]).strip()
            for k, v in raw_mapping.items()
        }

        expected_local = set(range(len(self.local_to_global)))
        if set(self.local_to_global) != expected_local:
            raise ValueError(
                "Client 6 local IDs must be contiguous from zero"
            )

        self.allowed = sorted(self.local_to_global.values())

        if len(self.allowed) != len(set(self.allowed)):
            raise ValueError("Duplicate global IDs in Client 6")

        if (
            min(self.allowed) < 0
            or max(self.allowed) >= args.num_global_classes
        ):
            raise ValueError("Global ID outside classifier range")

        self._load_data(dataset_dir)
        self._build_model()

        self.optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.001,
            clipnorm=1.0,
        )
        self.loss_fn = (
            tf.keras.losses.SparseCategoricalCrossentropy(
                from_logits=True,
                reduction="none",
            )
        )

        print(
            f"[Client6] Ready: "
            f"train={len(self.splits['train'][1])}, "
            f"val={len(self.splits['val'][1])}, "
            f"test={len(self.splits['test'][1])}, "
            f"classes={len(self.allowed)}",
            flush=True,
        )

    def _load_data(self, dataset_dir):
        path = (
            Path(dataset_dir)
            / "D6_CIC-IoT-IDAD-2024_FedProto_mapped.csv"
        )
        if not path.is_file():
            raise FileNotFoundError(path)

        df = fixed_proto.read_frame(self.client_id, path, self.output_dir)
        df.columns = (
            df.columns.astype(str)
            .str.replace("\ufeff", "", regex=False)
            .str.strip()
        )

        label_col = self.args.label_column
        required = {label_col, "semantic_label"}

        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        df["__original_row_id__"] = np.arange(
            len(df), dtype=np.int64
        )
        df = df.dropna(subset=list(required)).copy()

        numeric_y = pd.to_numeric(
            df[label_col], errors="raise"
        ).to_numpy()

        if (
            not np.all(np.isfinite(numeric_y))
            or not np.all(numeric_y == np.floor(numeric_y))
        ):
            raise ValueError("Invalid local label IDs")

        local_y = numeric_y.astype(np.int32)

        if set(np.unique(local_y)) != set(self.local_to_global):
            raise ValueError(
                "Client 6 CSV labels do not match mapping"
            )

        semantic = (
            df["semantic_label"]
            .astype(str)
            .str.strip()
            .to_numpy()
        )

        for lid, expected in self.local_to_semantic.items():
            observed = set(semantic[local_y == lid])
            if observed != {expected}:
                raise ValueError(
                    f"Semantic mismatch for local ID {lid}: "
                    f"{observed} != {expected}"
                )

        excluded = {
            label_col,
            "semantic_label",
            "original_label",
            "Label",
            "Attack",
            "binary_label",
            "__original_row_id__",
        }

        features = (
            fixed_proto.features(df)
        )

        if features.shape[1] == 0:
            raise ValueError("No numeric input features")

        self.feature_names = features.columns.tolist()
        X = features.to_numpy(dtype=np.float32)

        global_y = np.asarray(
            [self.local_to_global[int(v)] for v in local_y],
            dtype=np.int32,
        )

        indices = np.arange(len(local_y))

        trainval_idx, test_idx = fixed_proto.partition(self.client_id, "test", indices, stratify=local_y)

        train_idx, val_idx = fixed_proto.partition(self.client_id, "validation", trainval_idx, stratify=local_y[trainval_idx])

        self.imputer = SimpleImputer(strategy="median")
        X_train = self.imputer.fit_transform(X[train_idx])
        X_val = self.imputer.transform(X[val_idx])
        X_test = self.imputer.transform(X[test_idx])

        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)

        self.splits = {
            "train": (
                X_train[..., None].astype(np.float32),
                global_y[train_idx],
            ),
            "val": (
                X_val[..., None].astype(np.float32),
                global_y[val_idx],
            ),
            "test": (
                X_test[..., None].astype(np.float32),
                global_y[test_idx],
            ),
        }

        self.input_shape = (X_train.shape[1], 1)

        original_ids = (
            df["__original_row_id__"].to_numpy()
        )
        self.test_original_rows = original_ids[test_idx]

        test_positions = np.arange(len(test_idx))
        if len(test_positions) > 5000:
            selected, _ = fixed_proto.partition(self.client_id, "common", test_positions, stratify=local_y[test_idx])
        else:
            selected = test_positions

        self.common_test_positions = np.sort(selected)
        self.common_original_row_ids = self.test_original_rows[self.common_test_positions]

        split_names = np.empty(len(local_y), dtype=object)
        split_names[train_idx] = "train"
        split_names[val_idx] = "validation"
        split_names[test_idx] = "test"

        common_mask = np.zeros(len(local_y), dtype=bool)
        common_mask[
            test_idx[self.common_test_positions]
        ] = True

        manifest = pd.DataFrame({
            "original_csv_row_id": original_ids,
            "local_label_id": local_y,
            "global_id": global_y,
            "semantic_label": semantic,
            "split": split_names,
            "common_5000": common_mask,
        })
        if self.args.fedproto_manifest:
            reference = pd.read_csv(self.args.fedproto_manifest)
            required = {"original_csv_row_id", "split"}
            if not required.issubset(reference.columns):
                raise ValueError("FedProto manifest requires original_csv_row_id and split")
            ours = manifest[["original_csv_row_id", "split"]].copy()
            theirs = reference[["original_csv_row_id", "split"]].copy()
            for frame in (ours, theirs):
                frame["original_csv_row_id"] = pd.to_numeric(
                    frame["original_csv_row_id"], errors="raise"
                ).astype("int64")
                if frame["original_csv_row_id"].duplicated().any():
                    raise ValueError("Duplicate row IDs in split manifest")
            ours = ours.sort_values("original_csv_row_id").reset_index(drop=True)
            theirs = theirs.sort_values("original_csv_row_id").reset_index(drop=True)
            if not ours.equals(theirs):
                raise ValueError("Client6 split manifest differs from FedProto reference")
            logging.info("Client6 split verified against FedProto reference")

        manifest.to_csv(
            self.output_dir / f"client6_split_manifest_seed{self.seed}.csv",
            index=False,
        )
        manifest.to_csv(
            self.output_dir / "client6_split_manifest.csv",
            index=False,
        )

        classes = np.unique(global_y[train_idx])
        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=global_y[train_idx],
        )
        weight_map = dict(zip(classes, weights))

        self.class_weights = self.tf.constant(
            [
                float(weight_map.get(i, 0.0))
                for i in range(self.args.num_global_classes)
            ],
            dtype=self.tf.float32,
        )

        sha = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(
                lambda: f.read(1024 * 1024), b""
            ):
                sha.update(chunk)

        metadata = {
            "client": "client6",
            "dataset": str(path),
            "dataset_sha256": sha.hexdigest(),
            "seed": self.seed,
            "architecture": "CNN_64_128_128_Dense16_Dense8",
            "batch_size": self.batch_size,
            "learning_rate": 0.001,
            "train_samples": len(train_idx),
            "validation_samples": len(val_idx),
            "test_samples": len(test_idx),
            "features": self.feature_names,
            "local_to_global": self.local_to_global,
            "common_test_rows": len(selected),
            "fedproto_manifest_checked": bool(self.args.fedproto_manifest),
        }

        (
            self.output_dir / f"client6_split_metadata_seed{self.seed}.json"
        ).write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        (self.output_dir / "client6_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    def _build_model(self):
        tf = self.tf
        L = tf.keras.layers

        inputs = L.Input(shape=self.input_shape)

        x = L.Conv1D(
            64, 3, padding="valid",
            activation="relu",
            name="private_conv1",
        )(inputs)
        x = L.BatchNormalization(name="private_bn1")(x)
        x = L.MaxPooling1D(2, name="private_pool1")(x)
        x = L.Dropout(
            0.25, name="private_dropout1"
        )(x)

        x = L.Conv1D(
            128, 3, padding="valid",
            activation="relu",
            name="private_conv2",
        )(x)
        x = L.BatchNormalization(name="private_bn2")(x)
        x = L.MaxPooling1D(2, name="private_pool2")(x)
        x = L.Dropout(
            0.25, name="private_dropout2"
        )(x)

        x = L.Conv1D(
            128, 3, padding="valid",
            activation="relu",
            name="private_conv3",
        )(x)
        x = L.BatchNormalization(name="private_bn3")(x)

        x = L.GlobalAveragePooling1D(
            name="private_global_average_pool"
        )(x)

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
            inputs,
            embedding,
            name="AlignFed_Client6_CNN",
        )

        header_input = L.Input(
            shape=(self.args.embedding_dim,)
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

        self.allowed_tensor = tf.constant(
            self.allowed, dtype=tf.int32
        )

        lookup = np.full(
            self.args.num_global_classes,
            -1,
            dtype=np.int32,
        )
        for position, gid in enumerate(self.allowed):
            lookup[gid] = position

        self.global_to_position = tf.constant(
            lookup, dtype=tf.int32
        )

    def local_train(self, targets, rnd):
        tf = self.tf

        targets = tf.convert_to_tensor(
            targets, dtype=tf.float32
        )
        expected_shape = (
            self.args.num_global_classes,
            self.args.embedding_dim,
        )

        if tuple(targets.shape) != expected_shape:
            raise ValueError(
                f"Targets must have shape {expected_shape}"
            )

        X, y = self.splits["train"]

        dataset = (
            tf.data.Dataset.from_tensor_slices((X, y))
            .shuffle(
                len(y),
                seed=self.seed + int(rnd),
                reshuffle_each_iteration=True,
            )
            .batch(self.batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

        total_sum = 0.0
        ce_sum = 0.0
        alignment_sum = 0.0
        correct = 0
        processed = 0
        start = time.perf_counter()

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
                    local_labels = tf.gather(
                        self.global_to_position,
                        yb,
                    )

                    ce = tf.reduce_mean(
                        self.loss_fn(
                            local_labels,
                            local_logits,
                        )
                        * tf.gather(
                            self.class_weights, yb
                        )
                    )

                    batch_targets = tf.gather(
                        targets, yb
                    )

                    alignment = tf.reduce_mean(
                        tf.reduce_sum(
                            tf.square(z - batch_targets),
                            axis=1,
                        )
                    )

                    total = (
                        ce
                        + self.args.alignment_weight
                        * alignment
                    )

                variables = (
                    self.extractor.trainable_variables
                    + self.header.trainable_variables
                )
                gradients = tape.gradient(
                    total, variables
                )

                self.optimizer.apply_gradients([
                    (g, v)
                    for g, v in zip(gradients, variables)
                    if g is not None
                ])

                positions = tf.argmax(
                    local_logits,
                    axis=1,
                    output_type=tf.int32,
                )
                predictions = tf.gather(
                    self.allowed_tensor, positions
                )

                n = int(tf.shape(yb)[0].numpy())
                processed += n

                correct += int(
                    tf.reduce_sum(
                        tf.cast(
                            tf.equal(predictions, yb),
                            tf.int32,
                        )
                    ).numpy()
                )

                total_sum += float(total.numpy()) * n
                ce_sum += float(ce.numpy()) * n
                alignment_sum += (
                    float(alignment.numpy()) * n
                )

        denominator = max(processed, 1)

        result = {
            "seed": self.seed,
            "round": int(rnd),
            "train_total_loss":
                total_sum / denominator,
            "train_classification_loss":
                ce_sum / denominator,
            "train_alignment_loss":
                alignment_sum / denominator,
            "train_accuracy":
                correct / denominator,
            "processed_samples": processed,
            "local_training_seconds":
                time.perf_counter() - start,
        }

        validation, _ = self.evaluate("val")
        result.update({
            f"validation_{k}": v
            for k, v in validation.items()
        })

        self.round_history.append(result)

        pd.DataFrame(self.round_history).to_csv(
            self.output_dir / "client6_round_metrics.csv",
            index=False,
        )

        return result

    def predict(self, split):
        tf = self.tf
        X, y = self.splits[split]

        predictions = []
        probabilities = []
        embeddings = []

        for start in range(0, len(X), self.batch_size):
            xb = X[start:start + self.batch_size]

            z = self.extractor(xb, training=False)
            logits = self.header(z, training=False)

            local_logits = tf.gather(
                logits, self.allowed_tensor, axis=1
            )
            probs = tf.nn.softmax(
                local_logits, axis=1
            )

            positions = tf.argmax(
                probs, axis=1, output_type=tf.int32
            )
            pred = tf.gather(
                self.allowed_tensor, positions
            )

            predictions.append(pred.numpy())
            probabilities.append(probs.numpy())
            embeddings.append(z.numpy())

        return (
            y,
            np.concatenate(predictions),
            np.concatenate(probabilities),
            np.concatenate(embeddings),
        )

    def evaluate(self, split):
        y, pred, _, _ = self.predict(split)

        macro = precision_recall_fscore_support(
            y, pred,
            labels=self.allowed,
            average="macro",
            zero_division=0,
        )
        weighted = precision_recall_fscore_support(
            y, pred,
            labels=self.allowed,
            average="weighted",
            zero_division=0,
        )
        per_class = precision_recall_fscore_support(
            y, pred,
            labels=self.allowed,
            zero_division=0,
        )

        metrics = {
            "accuracy":
                float(accuracy_score(y, pred)),
            "macro_precision": float(macro[0]),
            "macro_recall": float(macro[1]),
            "macro_f1": float(macro[2]),
            "weighted_precision": float(weighted[0]),
            "weighted_recall": float(weighted[1]),
            "weighted_f1": float(weighted[2]),
            "samples": int(len(y)),
        }

        return metrics, (y, pred, *per_class)

    def save_embeddings(self):
        y, pred, _, z = self.predict("test")
        selected = self.common_test_positions

        df = pd.DataFrame(
            z[selected],
            columns=[
                f"embedding_dim_{i+1}"
                for i in range(z.shape[1])
            ],
        )
        df.insert(
            0,
            "original_csv_row_id",
            self.test_original_rows[selected],
        )
        df["true_global_id"] = y[selected]
        df["pred_global_id"] = pred[selected]

        df.to_csv(
            self.output_dir / "client6_embeddings.csv",
            index=False,
        )
        return df

    def finalize(self):
        y, pred, probs, _ = self.predict("test")
        metrics, _ = self.evaluate("test")

        reverse = {
            gid: self.local_to_semantic[lid]
            for lid, gid in self.local_to_global.items()
        }
        names = [reverse[gid] for gid in self.allowed]

        report = classification_report(
            y, pred,
            labels=self.allowed,
            target_names=names,
            output_dict=True,
            zero_division=0,
        )
        pd.DataFrame(report).T.to_csv(
            self.output_dir
            / "client6_classification_report.csv"
        )

        cm = confusion_matrix(
            y, pred, labels=self.allowed
        )

        pd.DataFrame(
            cm, index=names, columns=names
        ).to_csv(
            self.output_dir
            / "client6_confusion_matrix.csv"
        )

        row_sums = cm.sum(axis=1, keepdims=True)
        normalized = np.divide(
            cm,
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )

        pd.DataFrame(
            normalized, index=names, columns=names
        ).to_csv(
            self.output_dir
            / "client6_confusion_matrix_normalized.csv"
        )

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y, pred,
                labels=self.allowed,
                zero_division=0,
            )
        )

        per_class = []
        for i, gid in enumerate(self.allowed):
            tp = int(cm[i, i])
            fn = int(cm[i, :].sum() - tp)
            fp = int(cm[:, i].sum() - tp)
            tn = int(cm.sum() - tp - fn - fp)

            per_class.append({
                "global_id": gid,
                "semantic_label": names[i],
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "fpr": (
                    fp / (fp + tn)
                    if fp + tn else np.nan
                ),
            })

        pd.DataFrame(per_class).to_csv(
            self.output_dir
            / "client6_per_class_metrics.csv",
            index=False,
        )

        predictions = pd.DataFrame({
            "original_csv_row_id":
                self.test_original_rows,
            "true_global_id": y,
            "pred_global_id": pred,
        })

        for i, gid in enumerate(self.allowed):
            predictions[
                f"prob_global_{gid}"
            ] = probs[:, i]

        predictions.to_csv(
            self.output_dir
            / "client6_test_predictions.csv",
            index=False,
        )

        if self.round_history:
            best = max(
                self.round_history,
                key=lambda r: r["validation_macro_f1"],
            )
            metrics["best_round"] = best["round"]
            metrics["best_validation_macro_f1"] = (
                best["validation_macro_f1"]
            )
            metrics["final_validation_macro_f1"] = (
                self.round_history[-1][
                    "validation_macro_f1"
                ]
            )

        metrics.update({
            "seed": self.seed,
            "client_id": "client6",
            "dataset": "CIC-IoT-IDAD-2024",
            "elapsed_seconds":
                time.perf_counter() - self.started,
        })

        pd.DataFrame([metrics]).to_csv(
            self.output_dir
            / "client6_final_metrics.csv",
            index=False,
        )

        self.extractor.save(
            self.output_dir
            / "client6_extractor.keras"
        )
        self.header.save(
            self.output_dir
            / "client6_header.keras"
        )

        return metrics


# ============================================================
# Independent gRPC runner (preserves Client6 learning code)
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
            pb2.EmptyRequest(client_id="client6", seed=seed), timeout=60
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
        client_id="client6",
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
    parser = argparse.ArgumentParser(description="AlignFed Experiment 1 Client 6")
    parser.add_argument("--dataset-dir", default=str(fixed_proto.DATA))
    parser.add_argument("--mapping", default=str(fixed_proto.MAPPING))
    parser.add_argument("--output-dir", default=str(base_dir / "results"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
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
    client = Client6(args.dataset_dir, mapping, args, tf)
    train_count = len(client.splits["train"][1])
    if train_count <= 0:
        raise ValueError("No training samples")

    channel = grpc.insecure_channel(args.server, options=[
        ("grpc.max_send_message_length", 100 * 1024 * 1024),
        ("grpc.max_receive_message_length", 100 * 1024 * 1024),
    ])
    grpc.channel_ready_future(channel).result(timeout=120)
    stub = pb2_grpc.AggregatorStub(channel)
    logging.info("Client6 connected to AlignFed server %s", args.server)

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
                "seed": args.seed, "client": "client6", "round": rnd,
                **train_stats,
                "val_accuracy": validation["accuracy"],
                "val_macro_precision": validation["macro_precision"],
                "val_macro_recall": validation["macro_recall"],
                "val_macro_f1": validation["macro_f1"],
                "cumulative_upload_bytes": upload_bytes,
                "cumulative_download_bytes": download_bytes,
            })
            logging.info("Client6 round %d/%d val macro-F1 %.5f", rnd, args.rounds, validation["macro_f1"])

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
            "seed": args.seed, "client": "client6", "rounds": args.rounds,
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
        client.finalize()
        logging.info("Client6 completed: test macro-F1 %.5f", metrics["macro_f1"])
    finally:
        channel.close()


if __name__ == "__main__":
    main()
