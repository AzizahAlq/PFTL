
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AlignFed Experiment 1 - gRPC Aggregator

Python: 3.12
Clients: 6
Rounds: 20
Default seed: 123
Port: 50053

Algorithm:
- Private client feature extractors
- Shared global classifier
- Fixed global alignment targets
- Sample-weighted classifier aggregation
- Strict synchronous client barrier

No FedProto prototype aggregation.
"""

import argparse
import csv
import io
import json
import logging
import signal
import threading
import time

from concurrent import futures
from pathlib import Path

import grpc
import numpy as np
import tensorflow as tf

import myproto_pb2 as pb2
import myproto_pb2_grpc as pb2_grpc


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

DEFAULT_SEED = 123
NUM_CLIENTS = 6
NUM_ROUNDS = 20

NUM_GLOBAL_CLASSES = 61
EMBEDDING_DIM = 8

ALIGNMENT_WEIGHT = 1.0
TEMPERATURE = 0.1
TARGET_STEPS = 300

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 50053

OUTPUT_DIR = "results"

SHUTDOWN_GRACE_SECONDS = 120
MAX_MESSAGE_BYTES = 100 * 1024 * 1024

CLIENT_IDS = tuple(
    f"client{i}" for i in range(1, NUM_CLIENTS + 1)
)


# ============================================================
# SERIALIZATION
# ============================================================

def serialize_arrays(arrays):
    buffer = io.BytesIO()

    np.savez(
        buffer,
        **{
            f"arr_{i}": np.asarray(array)
            for i, array in enumerate(arrays)
        },
    )

    return buffer.getvalue()


def deserialize_arrays(payload):
    if not payload:
        raise ValueError("Empty array payload")

    with np.load(
        io.BytesIO(payload),
        allow_pickle=False,
    ) as data:

        expected_keys = [
            f"arr_{i}" for i in range(len(data.files))
        ]

        if set(data.files) != set(expected_keys):
            raise ValueError(
                "Invalid serialized array keys"
            )

        return [
            data[key].copy()
            for key in expected_keys
        ]


# ============================================================
# GLOBAL ALIGNMENT TARGETS
# ============================================================

def generate_targets(
    count,
    dim,
    seed,
    steps=TARGET_STEPS,
    temperature=TEMPERATURE,
):
    """
    Same target-generation objective as the original
    AlignFed coordinator.

    Targets are generated once per seed.
    """

    rng = np.random.default_rng(seed)

    v = tf.Variable(
        rng.normal(
            size=(count, dim)
        ).astype(np.float32)
    )

    optimizer = tf.keras.optimizers.Adam(0.03)

    for _ in range(steps):

        with tf.GradientTape() as tape:

            z = tf.math.l2_normalize(
                v, axis=1
            )

            similarity = tf.matmul(
                z,
                z,
                transpose_b=True,
            ) / temperature

            loss = tf.reduce_mean(
                tf.reduce_logsumexp(
                    similarity,
                    axis=1,
                )
            )

        gradients = tape.gradient(
            loss, [v]
        )

        optimizer.apply_gradients(
            zip(gradients, [v])
        )

    return tf.math.l2_normalize(
        v, axis=1
    ).numpy()


# ============================================================
# CSV LOGGING
# ============================================================

def append_csv(path, record):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    exists = (
        path.exists()
        and path.stat().st_size > 0
    )

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(record.keys()),
        )

        if not exists:
            writer.writeheader()

        writer.writerow(record)


# ============================================================
# CLASSIFIER VALIDATION AND AGGREGATION
# ============================================================

def validate_classifier(weights, reference=None):

    if not weights:
        raise ValueError(
            "Empty classifier weights"
        )

    for index, weight in enumerate(weights):

        if not np.issubdtype(
            weight.dtype, np.floating
        ):
            raise ValueError(
                f"Weight {index} is not floating point"
            )

        if not np.all(np.isfinite(weight)):
            raise ValueError(
                f"Non-finite values in weight {index}"
            )

    if reference is None:
        return

    if len(weights) != len(reference):
        raise ValueError(
            "Classifier layer count mismatch"
        )

    for index, (weight, expected) in enumerate(
        zip(weights, reference)
    ):

        if weight.shape != expected.shape:
            raise ValueError(
                f"Weight {index}: "
                f"{weight.shape} != {expected.shape}"
            )

        if weight.dtype != expected.dtype:
            raise ValueError(
                f"Weight {index}: dtype mismatch"
            )


def aggregate_classifiers(updates):
    """
    Sample-weighted average of shared classifier weights.

    W_global = sum(n_k * W_k) / sum(n_k)
    """

    total_samples = sum(
        update["num_samples"]
        for update in updates.values()
    )

    if total_samples <= 0:
        raise ValueError(
            "Total sample count must be positive"
        )

    first_update = next(iter(updates.values()))
    reference = first_update["weights"]

    aggregated = []

    for layer_index in range(len(reference)):

        accumulator = np.zeros_like(
            reference[layer_index],
            dtype=np.float64,
        )

        for update in updates.values():

            weight = update["weights"][layer_index]

            accumulator += (
                weight.astype(np.float64)
                * update["num_samples"]
            )

        aggregated.append(
            (
                accumulator / total_samples
            ).astype(
                reference[layer_index].dtype
            )
        )

    return aggregated


# ============================================================
# ALIGNFED GRPC AGGREGATOR
# ============================================================

class AlignFedAggregator(
    pb2_grpc.AggregatorServicer
):

    def __init__(self, args):

        self.args = args

        self.seed = args.seed
        self.num_rounds = args.rounds

        self.output_dir = (
            Path(args.output_dir).resolve()
            / f"seed_{self.seed}"
        )

        if (
            self.output_dir / "SERVER_COMPLETE"
        ).exists():
            raise RuntimeError(
                f"Seed {self.seed} already completed. "
                "Use a different output directory "
                "or seed."
            )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.lock = threading.RLock()

        # Round 0: initialization.
        # Round 1..N: client training.
        self.current_round = 0

        self.initial_weights = {}
        self.global_weights = None

        self.pending_updates = {}

        self.downloaded_versions = set()
        self.client_last_download = {
            client_id: -1
            for client_id in CLIENT_IDS
        }

        self.completed = False
        self.completed_at = None

        self.started_at = time.monotonic()
        self.round_started_at = None

        self.total_upload_bytes = 0
        self.total_download_bytes = 0

        # ----------------------------------------------------
        # Generate fixed global alignment targets
        # ----------------------------------------------------

        self.targets = generate_targets(
            count=args.num_global_classes,
            dim=args.embedding_dim,
            seed=args.seed,
            steps=args.target_steps,
            temperature=args.temperature,
        )

        np.save(
            self.output_dir
            / "global_target_points.npy",
            self.targets,
        )

        self.targets_payload = serialize_arrays(
            [self.targets]
        )

        self.metadata = {
            "method": "AlignFed",
            "seed": self.seed,
            "num_clients": NUM_CLIENTS,
            "num_rounds": self.num_rounds,
            "num_global_classes":
                args.num_global_classes,
            "embedding_dim":
                args.embedding_dim,
            "alignment_weight":
                args.alignment_weight,
            "temperature":
                args.temperature,
            "target_steps":
                args.target_steps,
            "server_port":
                args.port,
            "aggregation":
                "sample_weighted_shared_classifier",
            "synchronization":
                "strict_synchronous_barrier",
            "initialization":
                "client1_classifier",
            "target_distribution":
                "once_per_client_per_seed",
            "communication_accounting":
                "accepted protobuf message sizes; "
                "unique classifier downloads; "
                "polling and acknowledgments excluded",
        }

        (
            self.output_dir / "metadata.json"
        ).write_text(
            json.dumps(
                self.metadata,
                indent=2,
            ),
            encoding="utf-8",
        )

        logging.info(
            "AlignFed initialized | seed=%d | "
            "clients=%d | rounds=%d | port=%d",
            self.seed,
            NUM_CLIENTS,
            self.num_rounds,
            args.port,
        )

    # ========================================================
    # REQUEST VALIDATION
    # ========================================================

    def validate_request(
        self,
        client_id,
        seed,
        context,
    ):

        if client_id not in CLIENT_IDS:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Unknown client: {client_id}",
            )

        if seed != self.seed:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Seed mismatch: {seed} != {self.seed}",
            )

    def make_ack(self, ok, message):

        return pb2.Ack(
            ok=ok,
            message=message,
            server_round=self.current_round,
        )

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def initialize_if_ready(self):

        if len(self.initial_weights) != NUM_CLIENTS:
            return

        reference = self.initial_weights["client1"]

        for client_id, weights in (
            self.initial_weights.items()
        ):

            validate_classifier(
                weights,
                reference,
            )

        # Preserve original coordinator initialization:
        # use Client 1's initial classifier.
        self.global_weights = [
            array.copy()
            for array in reference
        ]

        self.round_started_at = (
            time.monotonic()
        )

        logging.info(
            "All six clients registered. "
            "Global classifier initialized."
        )

    # ========================================================
    # RECEIVE CLIENT UPDATE
    # ========================================================

    def SendSharedUpdate(
        self,
        request,
        context,
    ):

        client_id = request.client_id

        self.validate_request(
            client_id,
            request.seed,
            context,
        )

        try:
            weights = deserialize_arrays(
                request.weights
            )

            validate_classifier(weights)

        except Exception as exc:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                str(exc),
            )

        with self.lock:

            if self.completed:
                return self.make_ack(
                    False,
                    "Training already completed",
                )

            # ------------------------------------------------
            # ROUND 0: CLIENT REGISTRATION
            # ------------------------------------------------

            if request.round == 0:

                if self.global_weights is not None:
                    return self.make_ack(
                        False,
                        "Initialization already completed",
                    )

                if client_id in self.initial_weights:
                    return self.make_ack(
                        True,
                        "Client already registered",
                    )

                if request.num_samples <= 0:
                    return self.make_ack(
                        False,
                        "Invalid training sample count",
                    )

                if self.initial_weights:

                    reference = next(
                        iter(
                            self.initial_weights.values()
                        )
                    )

                    try:
                        validate_classifier(
                            weights,
                            reference,
                        )
                    except ValueError as exc:
                        context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            str(exc),
                        )

                self.initial_weights[client_id] = weights

                upload_size = request.ByteSize()

                self.total_upload_bytes += upload_size

                append_csv(
                    self.output_dir
                    / "communication.csv",
                    {
                        "seed": self.seed,
                        "round": 0,
                        "client": client_id,
                        "direction": "upload",
                        "bytes": upload_size,
                        "type": "initial_classifier",
                    },
                )

                logging.info(
                    "Client registered: %s (%d/%d)",
                    client_id,
                    len(self.initial_weights),
                    NUM_CLIENTS,
                )

                self.initialize_if_ready()

                return self.make_ack(
                    True,
                    "Registration accepted",
                )

            # ------------------------------------------------
            # TRAINING ROUNDS
            # ------------------------------------------------

            if self.global_weights is None:
                return self.make_ack(
                    False,
                    "Waiting for all clients",
                )

            expected_round = (
                self.current_round + 1
            )

            if request.round != expected_round:
                return self.make_ack(
                    False,
                    f"Expected round {expected_round}",
                )

            if client_id in self.pending_updates:
                return self.make_ack(
                    True,
                    "Duplicate update ignored",
                )

            # Client must have downloaded the classifier
            # corresponding to the preceding round.
            if (
                self.client_last_download[client_id]
                != self.current_round
            ):
                return self.make_ack(
                    False,
                    "Global classifier not downloaded",
                )

            if request.num_samples <= 0:
                return self.make_ack(
                    False,
                    "Invalid training sample count",
                )

            try:
                validate_classifier(
                    weights,
                    self.global_weights,
                )

            except ValueError as exc:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    str(exc),
                )

            self.pending_updates[client_id] = {
                "weights": weights,
                "num_samples":
                    request.num_samples,
            }

            upload_size = request.ByteSize()

            self.total_upload_bytes += upload_size

            append_csv(
                self.output_dir
                / "communication.csv",
                {
                    "seed": self.seed,
                    "round": request.round,
                    "client": client_id,
                    "direction": "upload",
                    "bytes": upload_size,
                    "type": "shared_classifier",
                },
            )

            logging.info(
                "Round %d | update %s | %d/%d",
                request.round,
                client_id,
                len(self.pending_updates),
                NUM_CLIENTS,
            )

            if (
                len(self.pending_updates)
                == NUM_CLIENTS
            ):
                self.finish_round()

            return self.make_ack(
                True,
                "Update accepted",
            )

    # ========================================================
    # SYNCHRONOUS AGGREGATION
    # ========================================================

    def finish_round(self):

        round_number = (
            self.current_round + 1
        )

        aggregated_weights = (
            aggregate_classifiers(
                self.pending_updates
            )
        )

        elapsed = (
            time.monotonic()
            - self.round_started_at
        )

        total_samples = sum(
            update["num_samples"]
            for update in (
                self.pending_updates.values()
            )
        )

        self.global_weights = (
            aggregated_weights
        )

        self.current_round = (
            round_number
        )

        append_csv(
            self.output_dir
            / "round_summary.csv",
            {
                "seed": self.seed,
                "round": round_number,
                "clients": NUM_CLIENTS,
                "total_samples":
                    total_samples,
                "round_seconds":
                    round(elapsed, 6),
                "cumulative_upload_bytes":
                    self.total_upload_bytes,
                "cumulative_download_bytes":
                    self.total_download_bytes,
            },
        )

        logging.info(
            "Round %d/%d completed | %.2fs",
            round_number,
            self.num_rounds,
            elapsed,
        )

        self.pending_updates.clear()

        self.round_started_at = (
            time.monotonic()
        )

        if (
            self.current_round
            >= self.num_rounds
        ):

            self.completed = True

            self.completed_at = (
                time.monotonic()
            )

            np.savez(
                self.output_dir
                / "final_classifier.npz",
                **{
                    f"arr_{i}": weight
                    for i, weight in enumerate(
                        self.global_weights
                    )
                },
            )

            logging.info(
                "All %d AlignFed rounds completed.",
                self.num_rounds,
            )

    # ========================================================
    # DISTRIBUTE GLOBAL CLASSIFIER
    # ========================================================

    def GetSharedWeights(
        self,
        request,
        context,
    ):

        client_id = request.client_id

        self.validate_request(
            client_id,
            request.seed,
            context,
        )

        with self.lock:

            if self.global_weights is None:
                return pb2.SharedWeights(
                    ready=False,
                    round=0,
                    seed=self.seed,
                    message=(
                        "Waiting for six clients "
                        "to register"
                    ),
                )

            version = self.current_round

            last_download = (
                self.client_last_download[
                    client_id
                ]
            )

            # A client that has not submitted its update
            # cannot advance to the next classifier.
            #
            # During an unfinished round, all clients
            # may download only the current version.
            #
            # Once all six updates arrive, the version
            # advances atomically.

            if (
                last_download
                < version - 1
            ):
                return pb2.SharedWeights(
                    ready=False,
                    round=version,
                    seed=self.seed,
                    message=(
                        "Client missed an earlier "
                        "classifier version"
                    ),
                )

            # Do not send the same version again after
            # the client has already submitted an update
            # for the next round.
            if (
                client_id
                in self.pending_updates
            ):
                return pb2.SharedWeights(
                    ready=False,
                    round=version,
                    seed=self.seed,
                    message=(
                        "Waiting for other clients"
                    ),
                )

            weights_payload = (
                serialize_arrays(
                    self.global_weights
                )
            )

            targets_payload = (
                self.targets_payload
                if version == 0
                else b""
            )

            response = pb2.SharedWeights(
                weights=weights_payload,
                alignment_targets=targets_payload,
                round=version,
                ready=True,
                finished=self.completed,
                seed=self.seed,
                message=(
                    "Global classifier available"
                ),
            )

            key = (
                client_id,
                version,
            )

            if key not in (
                self.downloaded_versions
            ):

                self.downloaded_versions.add(
                    key
                )

                self.client_last_download[
                    client_id
                ] = version

                download_size = (
                    response.ByteSize()
                )

                self.total_download_bytes += (
                    download_size
                )

                append_csv(
                    self.output_dir
                    / "communication.csv",
                    {
                        "seed": self.seed,
                        "round": version,
                        "client": client_id,
                        "direction": "download",
                        "bytes": download_size,
                        "type": (
                            "classifier_and_targets"
                            if version == 0
                            else "shared_classifier"
                        ),
                    },
                )

            return response

    # ========================================================
    # FINAL SERVER SUMMARY
    # ========================================================

    def finalize(self):

        if not self.completed:

            logging.warning(
                "Experiment stopped before "
                "all rounds completed."
            )
            return

        summary = {
            "method": "AlignFed",
            "seed": self.seed,
            "completed_rounds":
                self.current_round,
            "num_clients": NUM_CLIENTS,
            "total_upload_bytes":
                self.total_upload_bytes,
            "total_download_bytes":
                self.total_download_bytes,
            "total_communication_bytes":
                (
                    self.total_upload_bytes
                    + self.total_download_bytes
                ),
            "total_runtime_seconds":
                round(
                    time.monotonic()
                    - self.started_at,
                    6,
                ),
        }

        (
            self.output_dir
            / "server_summary.json"
        ).write_text(
            json.dumps(
                summary,
                indent=2,
            ),
            encoding="utf-8",
        )

        (
            self.output_dir
            / "SERVER_COMPLETE"
        ).write_text(
            "AlignFed server completed.\n",
            encoding="utf-8",
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "AlignFed Experiment 1 "
            "Synchronous gRPC Aggregator"
        )
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=NUM_ROUNDS,
    )

    parser.add_argument(
        "--num-global-classes",
        type=int,
        default=NUM_GLOBAL_CLASSES,
    )

    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=EMBEDDING_DIM,
    )

    parser.add_argument(
        "--alignment-weight",
        type=float,
        default=ALIGNMENT_WEIGHT,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=TEMPERATURE,
    )

    parser.add_argument(
        "--target-steps",
        type=int,
        default=TARGET_STEPS,
    )

    parser.add_argument(
        "--host",
        default=SERVER_HOST,
    )

    parser.add_argument(
        "--port",
        type=int,
        default=SERVER_PORT,
    )

    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
    )

    parser.add_argument(
        "--shutdown-grace-seconds",
        type=float,
        default=SHUTDOWN_GRACE_SECONDS,
    )

    args = parser.parse_args()

    if args.rounds < 1:
        parser.error(
            "Rounds must be positive"
        )

    if args.embedding_dim < 1:
        parser.error(
            "Embedding dimension must be positive"
        )

    if args.num_global_classes < 2:
        parser.error(
            "At least two global classes required"
        )

    if args.target_steps < 1:
        parser.error(
            "Target steps must be positive"
        )

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(message)s"
        ),
    )

    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    aggregator = AlignFedAggregator(
        args
    )

    server = grpc.server(
        futures.ThreadPoolExecutor(
            max_workers=16
        ),
        options=[
            (
                "grpc.max_send_message_length",
                MAX_MESSAGE_BYTES,
            ),
            (
                "grpc.max_receive_message_length",
                MAX_MESSAGE_BYTES,
            ),
        ],
    )

    pb2_grpc.add_AggregatorServicer_to_server(
        aggregator,
        server,
    )

    address = (
        f"{args.host}:{args.port}"
    )

    if server.add_insecure_port(address) == 0:
        raise RuntimeError(
            f"Cannot bind server to {address}"
        )

    stop_event = threading.Event()

    def handle_signal(signum, frame):

        logging.warning(
            "Received shutdown signal %s",
            signum,
        )

        stop_event.set()

    signal.signal(
        signal.SIGINT,
        handle_signal,
    )

    signal.signal(
        signal.SIGTERM,
        handle_signal,
    )

    server.start()

    logging.info(
        "AlignFed server listening on %s",
        address,
    )

    try:

        while not stop_event.wait(1.0):

            if aggregator.completed:

                elapsed = (
                    time.monotonic()
                    - aggregator.completed_at
                )

                if (
                    elapsed
                    >= args.shutdown_grace_seconds
                ):
                    break

    finally:

        server.stop(
            grace=10
        ).wait()

        aggregator.finalize()

        logging.info(
            "AlignFed aggregator stopped."
        )


if __name__ == "__main__":
    main()
