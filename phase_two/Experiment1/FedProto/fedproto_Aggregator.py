#!/usr/bin/env python3.10
# -*- coding: utf-8 -*-

"""
FedProto Aggregator — Experiment 1
==================================

Strict six-client synchronous FedProto server.

Communication accounting:
- Actual serialized client upload:
      len(request.weights)
- Actual serialized server download:
      len(payload)
- Unique communication:
      one accepted upload and one post-aggregation download
      per client per round.
- Raw download traffic:
      all GetSharedWeights responses, including repeated polling.

Runtime accounting:
- aggregation_time_sec:
      server-side prototype aggregation time.
- round_duration_sec:
      time from the first accepted client update until
      aggregation completes.
- experiment_elapsed_sec:
      wall-clock time from the first accepted update.

The learning/aggregation mechanism is unchanged:
- six-client strict barrier
- 8-dimensional prototypes
- class-count-weighted prototype aggregation
"""

import os
import time
import csv
import json
import pickle
import threading
from pathlib import Path
from datetime import datetime
from concurrent import futures
from collections import defaultdict

import numpy as np
import grpc

# ============================================================
# LOCAL PROTOBUF IMPORTS
# ============================================================
# myproto_pb2.py and myproto_pb2_grpc.py are in this directory.
# Do not use PFTL_Multi_class.... when running this file directly.

import myproto_pb2 as myproto_pb2
import myproto_pb2_grpc as myproto_pb2_grpc


# ============================================================
# Configuration
# ============================================================

SERVER_ADDRESS = os.environ.get("SERVER_ADDRESS", "0.0.0.0:50052")

EXPECTED_CLIENTS = {
    "client1",
    "client2",
    "client3",
    "client4",
    "client5",
    "client6",
}

MIN_CLIENTS_TO_AGG = 6
PROTO_DIM = 8

MAX_GRPC_MSG = 50 * 1024 * 1024
MAX_WORKERS = 32

BASE_DIR = Path(os.environ.get("FEDPROTO_BASE_DIR", str(Path(__file__).resolve().parent)))
SEED = int(os.environ.get("SEED", "123"))

# Separate logs and checkpoints by seed to avoid mixing independent runs.
OUT_DIR = Path(os.environ.get("OUT_DIR", str(BASE_DIR / "fedproto_server_logs" / f"seed_{SEED}")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_MAPPING_PATH = Path(os.environ.get(
    "GLOBAL_MAPPING_PATH",
    str(BASE_DIR.parent / "config" / "global_semantic_labels.json")
))

AGG_LOG = (
    OUT_DIR
    / "server_fedproto_aggregation_log.csv"
)

UPDATE_LOG = (
    OUT_DIR
    / "server_fedproto_update_log.csv"
)

PULL_LOG = (
    OUT_DIR
    / "server_fedproto_pull_log.csv"
)

CLASS_LOG = (
    OUT_DIR
    / "server_fedproto_class_log.csv"
)

ROUND_COMM_LOG = (
    OUT_DIR
    / "server_fedproto_round_communication.csv"
)

CUMULATIVE_LOG = (
    OUT_DIR
    / "server_fedproto_cumulative_summary.csv"
)

LATEST_PKL = (
    OUT_DIR
    / "global_prototypes_latest.pkl"
)

LATEST_JSON = (
    OUT_DIR
    / "global_prototypes_latest_summary.json"
)

np.random.seed(SEED)


# ============================================================
# Utility functions
# ============================================================

def timestamp() -> str:
    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def ensure_csv(
    path: Path,
    header: list[str],
) -> None:

    if not path.exists():
        with path.open(
            "w",
            newline="",
        ) as file:

            csv.writer(file).writerow(
                header
            )


def safe_client_id(context) -> str:

    metadata = dict(
        context.invocation_metadata()
    )

    return str(
        metadata.get(
            "client_id",
            "",
        )
    ).strip()


def validate_vector(vector) -> np.ndarray:

    array = np.asarray(
        vector,
        dtype=np.float32,
    )

    if array.ndim != 1:
        raise ValueError(
            "Prototype must be one-dimensional; "
            f"got shape {array.shape}."
        )

    if array.shape[0] != PROTO_DIM:
        raise ValueError(
            "Prototype dimension mismatch: "
            f"expected {PROTO_DIM}, "
            f"got {array.shape[0]}."
        )

    if not np.all(
        np.isfinite(array)
    ):
        raise ValueError(
            "Prototype contains NaN or "
            "infinite values."
        )

    return array


def load_global_semantic_dictionary():

    if not GLOBAL_MAPPING_PATH.exists():
        raise FileNotFoundError(
            "Global semantic dictionary "
            "not found:\n"
            f"{GLOBAL_MAPPING_PATH}"
        )

    with GLOBAL_MAPPING_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    raw_id_to_semantic = data.get(
        "global_id_to_semantic",
        {},
    )

    raw_semantic_to_id = data.get(
        "semantic_to_global_id",
        {},
    )

    id_to_semantic = {
        int(global_id): str(label)
        for global_id, label
        in raw_id_to_semantic.items()
    }

    semantic_to_id = {
        str(label): int(global_id)
        for label, global_id
        in raw_semantic_to_id.items()
    }

    if (
        not id_to_semantic
        or not semantic_to_id
    ):
        raise ValueError(
            "Global semantic dictionary "
            "is missing the expected mappings."
        )

    return (
        id_to_semantic,
        semantic_to_id,
    )


# ============================================================
# Save global prototypes
# ============================================================

def save_latest(
    round_id: int,
    global_prototypes: dict,
) -> None:

    obj = {
        "round": int(round_id),
        "proto_dim": PROTO_DIM,
        "global_prototypes":
            global_prototypes,
        "timestamp":
            timestamp(),
    }

    with LATEST_PKL.open(
        "wb"
    ) as file:

        pickle.dump(
            obj,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    summary = {
        "round":
            int(round_id),

        "proto_dim":
            PROTO_DIM,

        "number_of_global_prototypes":
            len(global_prototypes),

        "classes": {
            str(global_id): {
                "semantic_label":
                    entry["semantic_label"],

                "count":
                    int(
                        entry.get(
                            "count",
                            0,
                        )
                    ),

                "contributors":
                    list(
                        entry.get(
                            "contributors",
                            [],
                        )
                    ),

                "prototype_l2_norm":
                    float(
                        np.linalg.norm(
                            np.asarray(
                                entry["prototype"],
                                dtype=np.float32,
                            )
                        )
                    ),
            }

            for global_id, entry
            in sorted(
                global_prototypes.items()
            )
        },

        "timestamp":
            timestamp(),
    }

    with LATEST_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )


def save_round_snapshot(
    round_id: int,
    global_prototypes: dict,
) -> Path:

    path = (
        OUT_DIR
        / f"global_prototypes_round_"
          f"{round_id:03d}.pkl"
    )

    obj = {
        "round":
            int(round_id),

        "proto_dim":
            PROTO_DIM,

        "global_prototypes":
            global_prototypes,

        "timestamp":
            timestamp(),
    }

    with path.open(
        "wb"
    ) as file:

        pickle.dump(
            obj,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    return path


# ============================================================
# FedProto Aggregator
# ============================================================

class FedProtoAggregator(
    myproto_pb2_grpc.AggregatorServicer
):

    def __init__(self):

        self.lock = threading.Lock()

        (
            self.id_to_semantic,
            self.semantic_to_id,
        ) = (
            load_global_semantic_dictionary()
        )

        self.current_round = 0

        self.global_prototypes = {}

        # ====================================================
        # Current-round state
        # ====================================================

        self.seen_clients = set()

        self.client_payloads = {}

        self.bytes_received_round = 0

        self.total_client_samples_round = 0

        self.round_start_time = None

        # ====================================================
        # Runtime accounting
        # ====================================================

        self.experiment_start_time = None

        self.round_runtime_info = {}

        # ====================================================
        # Communication accounting
        # ====================================================

        # Actual accepted upload traffic.
        self.unique_upload_bytes_total = 0

        # One unique post-aggregation download
        # per client per round.
        self.unique_download_bytes_total = 0

        # Every server response, including polling.
        self.raw_download_bytes_total = 0

        self.raw_pull_count_total = 0

        # round -> upload bytes
        self.completed_round_uploads = {}

        # round -> {client_id: bytes}
        self.unique_downloads = defaultdict(
            dict
        )

        # Raw traffic by server round.
        self.raw_downloads_by_round = (
            defaultdict(int)
        )

        self.raw_pull_count_by_round = (
            defaultdict(int)
        )

        # Prevent duplicate finalized communication rows.
        self.finalized_comm_rounds = set()

        # ====================================================
        # CSV logs
        # ====================================================

        ensure_csv(
            AGG_LOG,
            [
                "server_round_after_aggregation",
                "clients_used",
                "num_clients_used",
                "total_client_training_samples",
                "number_of_global_prototypes",
                "number_of_shared_classes",
                "number_of_single_contributor_classes",
                "bytes_received_round",
                "aggregation_time_sec",
                "round_duration_sec",
                "experiment_elapsed_sec",
                "snapshot_file",
                "timestamp",
            ],
        )

        ensure_csv(
            UPDATE_LOG,
            [
                "server_round",
                "client_id",
                "client_round",
                "client_training_samples",
                "prototype_classes_received",
                "prototype_values_received",
                "bytes_received",
                "accepted",
                "reason",
                "timestamp",
            ],
        )

        ensure_csv(
            PULL_LOG,
            [
                "server_round",
                "client_id",
                "global_prototype_classes_sent",
                "prototype_values_sent",
                "bytes_sent",
                "first_unique_pull_for_client_round",
                "timestamp",
            ],
        )

        ensure_csv(
            CLASS_LOG,
            [
                "server_round_after_aggregation",
                "global_id",
                "semantic_label",
                "contributors",
                "number_of_contributors",
                "total_class_samples",
                "prototype_l2_norm",
                "retained_from_previous_round",
                "timestamp",
            ],
        )

        ensure_csv(
            ROUND_COMM_LOG,
            [
                "completed_round",
                "num_clients",
                "upload_bytes_total",
                "upload_bytes_mean_per_client",
                "download_bytes_total",
                "download_bytes_mean_per_client",
                "bidirectional_bytes_total",
                "bidirectional_bytes_mean_per_client",
                "raw_download_bytes_for_round",
                "raw_pull_count_for_round",
                "aggregation_time_sec",
                "round_duration_sec",
                "experiment_elapsed_sec",
                "timestamp",
            ],
        )

        ensure_csv(
            CUMULATIVE_LOG,
            [
                "completed_rounds",
                "unique_upload_bytes_total",
                "unique_download_bytes_total",
                "unique_bidirectional_bytes_total",
                "raw_download_bytes_total",
                "raw_pull_count_total",
                "experiment_elapsed_sec",
                "timestamp",
            ],
        )

        print("=" * 80)
        print(
            "FEDPROTO EXPERIMENT 1 "
            "— STRICT SIX-CLIENT AGGREGATOR"
        )
        print("=" * 80)

        print(
            f"Address:                 "
            f"{SERVER_ADDRESS}"
        )

        print(
            f"Expected clients:        "
            f"{sorted(EXPECTED_CLIENTS)}"
        )

        print(
            f"Clients required/round:  "
            f"{MIN_CLIENTS_TO_AGG}"
        )

        print(
            f"Prototype dimension:     "
            f"{PROTO_DIM}"
        )

        print(
            f"Global semantic labels:  "
            f"{len(self.id_to_semantic)}"
        )

        print(
            f"Output directory:        "
            f"{OUT_DIR}"
        )

        print(
            "Aggregation: "
            "class-count-weighted prototype mean"
        )

        print(
            "Communication: "
            "actual serialized payload bytes"
        )

        print("=" * 80)


    # ========================================================
    # Reset current round
    # ========================================================

    def _reset_round_state(self):

        self.seen_clients.clear()

        self.client_payloads.clear()

        self.bytes_received_round = 0

        self.total_client_samples_round = 0

        self.round_start_time = None


    # ========================================================
    # Update logging
    # ========================================================

    def _log_update(
        self,
        client_id,
        client_round,
        num_samples,
        num_classes,
        bytes_received,
        accepted,
        reason,
    ):

        with UPDATE_LOG.open(
            "a",
            newline="",
        ) as file:

            csv.writer(file).writerow([
                self.current_round,
                client_id,
                client_round,
                num_samples,
                num_classes,
                num_classes * PROTO_DIM,
                bytes_received,
                int(accepted),
                reason,
                timestamp(),
            ])


    # ========================================================
    # Parse client update
    # ========================================================

    def _parse_update(
        self,
        request,
        metadata_client_id,
    ):

        try:

            payload = pickle.loads(
                request.weights
            )

        except Exception as exc:

            raise ValueError(
                "Unable to unpickle "
                f"prototype payload: {exc}"
            ) from exc

        if not isinstance(
            payload,
            dict,
        ):
            raise ValueError(
                "Prototype payload must "
                "be a dictionary."
            )

        payload_client_id = str(
            payload.get(
                "client_id",
                metadata_client_id,
            )
        ).strip()

        if not payload_client_id:
            raise ValueError(
                "Missing client_id."
            )

        if (
            payload_client_id
            != metadata_client_id
        ):
            raise ValueError(
                "client_id mismatch between "
                "metadata and payload."
            )

        payload_round = int(
            payload.get(
                "round",
                request.round,
            )
        )

        payload_proto_dim = int(
            payload.get(
                "proto_dim",
                -1,
            )
        )

        if (
            payload_proto_dim
            != PROTO_DIM
        ):
            raise ValueError(
                "proto_dim mismatch: "
                f"expected {PROTO_DIM}, "
                f"got {payload_proto_dim}."
            )

        raw_prototypes = payload.get(
            "prototypes"
        )

        if not isinstance(
            raw_prototypes,
            dict,
        ):
            raise ValueError(
                "Payload field 'prototypes' "
                "must be a dictionary."
            )

        parsed = {}

        for (
            global_id_raw,
            entry,
        ) in raw_prototypes.items():

            global_id = int(
                global_id_raw
            )

            if (
                global_id
                not in self.id_to_semantic
            ):
                raise ValueError(
                    "Unknown global semantic ID: "
                    f"{global_id}."
                )

            if not isinstance(
                entry,
                dict,
            ):
                raise ValueError(
                    "Prototype entry for "
                    f"global ID {global_id} "
                    "must be a dictionary."
                )

            semantic_label = str(
                entry.get(
                    "semantic_label",
                    self.id_to_semantic[
                        global_id
                    ],
                )
            ).strip()

            expected_semantic = (
                self.id_to_semantic[
                    global_id
                ]
            )

            if (
                semantic_label
                != expected_semantic
            ):
                raise ValueError(
                    "Semantic mismatch for "
                    f"global ID {global_id}: "
                    f"expected "
                    f"'{expected_semantic}', "
                    f"got '{semantic_label}'."
                )

            class_count = int(
                entry.get(
                    "count",
                    0,
                )
            )

            if class_count <= 0:
                raise ValueError(
                    "Class count for global ID "
                    f"{global_id} must be positive."
                )

            prototype = validate_vector(
                entry.get(
                    "prototype"
                )
            )

            parsed[global_id] = {
                "semantic_label":
                    semantic_label,

                "prototype":
                    prototype,

                "count":
                    class_count,

                "local_id":
                    int(
                        entry.get(
                            "local_id",
                            -1,
                        )
                    ),
            }

        if not parsed:
            raise ValueError(
                "The client update contains "
                "no valid prototypes."
            )

        request_num_samples = int(
            request.num_samples
        )

        if request_num_samples <= 0:
            raise ValueError(
                "request.num_samples "
                "must be positive."
            )

        return (
            parsed,
            payload_round,
            request_num_samples,
        )


    # ========================================================
    # FedProto aggregation
    # ========================================================

    def _aggregate_round(self):

        class_entries = defaultdict(
            list
        )

        for (
            client_id,
            client_data,
        ) in self.client_payloads.items():

            for (
                global_id,
                entry,
            ) in (
                client_data[
                    "prototypes"
                ].items()
            ):

                class_entries[
                    global_id
                ].append({
                    "client_id":
                        client_id,

                    "prototype":
                        entry["prototype"],

                    "count":
                        int(
                            entry["count"]
                        ),

                    "semantic_label":
                        entry[
                            "semantic_label"
                        ],
                })

        new_global = {}

        for (
            global_id,
            entries,
        ) in class_entries.items():

            total_count = sum(
                entry["count"]
                for entry in entries
            )

            weighted_sum = np.zeros(
                PROTO_DIM,
                dtype=np.float64,
            )

            contributors = []

            for entry in entries:

                weighted_sum += (
                    entry[
                        "prototype"
                    ].astype(
                        np.float64
                    )
                    * float(
                        entry["count"]
                    )
                )

                contributors.append(
                    entry[
                        "client_id"
                    ]
                )

            prototype = (
                weighted_sum
                / float(total_count)
            ).astype(
                np.float32
            )

            new_global[
                global_id
            ] = {
                "semantic_label":
                    self.id_to_semantic[
                        global_id
                    ],

                "prototype":
                    prototype,

                "count":
                    int(total_count),

                "contributors":
                    sorted(
                        contributors
                    ),
            }

        # Retain classes not observed this round.
        for (
            global_id,
            previous_entry,
        ) in (
            self.global_prototypes.items()
        ):

            if (
                global_id
                not in new_global
            ):

                new_global[
                    global_id
                ] = {
                    "semantic_label":
                        previous_entry[
                            "semantic_label"
                        ],

                    "prototype":
                        np.asarray(
                            previous_entry[
                                "prototype"
                            ],
                            dtype=np.float32,
                        ),

                    "count":
                        int(
                            previous_entry.get(
                                "count",
                                0,
                            )
                        ),

                    "contributors":
                        list(
                            previous_entry.get(
                                "contributors",
                                [],
                            )
                        ),

                    "retained_from_previous_round":
                        True,
                }

        return new_global


    # ========================================================
    # Final communication row
    # ========================================================

    def _finalize_communication_for_round(
        self,
        server_round,
    ):

        if (
            server_round
            in self.finalized_comm_rounds
        ):
            return

        downloads = (
            self.unique_downloads.get(
                server_round,
                {},
            )
        )

        # Wait until all six clients have received
        # the global prototype payload.
        if (
            len(downloads)
            < len(EXPECTED_CLIENTS)
        ):
            return

        upload_bytes = int(
            self.completed_round_uploads.get(
                server_round,
                0,
            )
        )

        download_bytes = int(
            sum(
                downloads.values()
            )
        )

        n_clients = len(
            EXPECTED_CLIENTS
        )

        upload_mean = (
            upload_bytes
            / n_clients
        )

        download_mean = (
            download_bytes
            / n_clients
        )

        bidirectional_total = (
            upload_bytes
            + download_bytes
        )

        bidirectional_mean = (
            bidirectional_total
            / n_clients
        )

        raw_download_bytes = int(
            self.raw_downloads_by_round.get(
                server_round,
                0,
            )
        )

        raw_pull_count = int(
            self.raw_pull_count_by_round.get(
                server_round,
                0,
            )
        )

        runtime_info = (
            self.round_runtime_info.get(
                server_round,
                {},
            )
        )

        aggregation_time = float(
            runtime_info.get(
                "aggregation_time_sec",
                0.0,
            )
        )

        round_duration = float(
            runtime_info.get(
                "round_duration_sec",
                0.0,
            )
        )

        elapsed = (
            time.perf_counter()
            - self.experiment_start_time
            if (
                self.experiment_start_time
                is not None
            )
            else 0.0
        )

        with ROUND_COMM_LOG.open(
            "a",
            newline="",
        ) as file:

            csv.writer(file).writerow([
                server_round,
                n_clients,
                upload_bytes,
                f"{upload_mean:.3f}",
                download_bytes,
                f"{download_mean:.3f}",
                bidirectional_total,
                f"{bidirectional_mean:.3f}",
                raw_download_bytes,
                raw_pull_count,
                f"{aggregation_time:.6f}",
                f"{round_duration:.6f}",
                f"{elapsed:.6f}",
                timestamp(),
            ])

        cumulative_bidirectional = (
            self.unique_upload_bytes_total
            + self.unique_download_bytes_total
        )

        with CUMULATIVE_LOG.open(
            "a",
            newline="",
        ) as file:

            csv.writer(file).writerow([
                server_round,
                self.unique_upload_bytes_total,
                self.unique_download_bytes_total,
                cumulative_bidirectional,
                self.raw_download_bytes_total,
                self.raw_pull_count_total,
                f"{elapsed:.6f}",
                timestamp(),
            ])

        self.finalized_comm_rounds.add(
            server_round
        )

        print("")
        print("=" * 80)
        print(
            f"FEDPROTO COMMUNICATION "
            f"SUMMARY — ROUND {server_round}"
        )
        print("=" * 80)

        print(
            f"Clients:                  "
            f"{n_clients}"
        )

        print(
            f"Upload total:             "
            f"{upload_bytes:,} B"
        )

        print(
            f"Upload/client:            "
            f"{upload_mean:.2f} B"
        )

        print(
            f"Download total:           "
            f"{download_bytes:,} B"
        )

        print(
            f"Download/client:          "
            f"{download_mean:.2f} B"
        )

        print(
            f"Bidirectional total:      "
            f"{bidirectional_total:,} B"
        )

        print(
            f"Bidirectional/client:     "
            f"{bidirectional_mean:.2f} B"
        )

        print(
            f"Raw download traffic:     "
            f"{raw_download_bytes:,} B"
        )

        print(
            f"Raw pull count:           "
            f"{raw_pull_count}"
        )

        print(
            f"Aggregation time:         "
            f"{aggregation_time:.6f} s"
        )

        print(
            f"Round duration:           "
            f"{round_duration:.3f} s"
        )

        print(
            f"Experiment elapsed:       "
            f"{elapsed / 60.0:.2f} min"
        )

        print("=" * 80)
        print("")


    # ========================================================
    # Finish FedProto round
    # ========================================================

    def _finalize_round(self):

        aggregation_start = (
            time.perf_counter()
        )

        previous_ids = set(
            self.global_prototypes
        )

        new_global = (
            self._aggregate_round()
        )

        aggregation_time = (
            time.perf_counter()
            - aggregation_start
        )

        self.global_prototypes = (
            new_global
        )

        upload_bytes = int(
            self.bytes_received_round
        )

        self.unique_upload_bytes_total += (
            upload_bytes
        )

        # Advance global server round.
        self.current_round += 1

        completed_round = (
            self.current_round
        )

        self.completed_round_uploads[
            completed_round
        ] = upload_bytes

        snapshot = (
            save_round_snapshot(
                completed_round,
                self.global_prototypes,
            )
        )

        save_latest(
            completed_round,
            self.global_prototypes,
        )

        shared_classes = 0
        single_contributor_classes = 0

        classes_seen_this_round = {
            gid

            for client_data
            in self.client_payloads.values()

            for gid
            in client_data[
                "prototypes"
            ]
        }

        for (
            global_id,
            entry,
        ) in sorted(
            self.global_prototypes.items()
        ):

            contributors = list(
                entry.get(
                    "contributors",
                    [],
                )
            )

            number_of_contributors = len(
                contributors
            )

            if (
                number_of_contributors
                >= 2
            ):
                shared_classes += 1

            elif (
                number_of_contributors
                == 1
            ):
                single_contributor_classes += 1

            retained = int(
                entry.get(
                    "retained_from_previous_round",
                    False,
                )
                or (
                    global_id
                    in previous_ids

                    and global_id
                    not in classes_seen_this_round
                )
            )

            with CLASS_LOG.open(
                "a",
                newline="",
            ) as file:

                csv.writer(file).writerow([
                    completed_round,
                    global_id,
                    entry[
                        "semantic_label"
                    ],
                    ",".join(
                        contributors
                    ),
                    number_of_contributors,
                    int(
                        entry.get(
                            "count",
                            0,
                        )
                    ),
                    (
                        f"{float(np.linalg.norm(entry['prototype'])):.8f}"
                    ),
                    retained,
                    timestamp(),
                ])

        round_duration = (
            time.perf_counter()
            - self.round_start_time

            if (
                self.round_start_time
                is not None
            )

            else aggregation_time
        )

        elapsed = (
            time.perf_counter()
            - self.experiment_start_time

            if (
                self.experiment_start_time
                is not None
            )

            else 0.0
        )

        self.round_runtime_info[
            completed_round
        ] = {
            "aggregation_time_sec":
                aggregation_time,

            "round_duration_sec":
                round_duration,
        }

        used_clients = sorted(
            self.seen_clients
        )

        with AGG_LOG.open(
            "a",
            newline="",
        ) as file:

            csv.writer(file).writerow([
                completed_round,
                ",".join(
                    used_clients
                ),
                len(
                    used_clients
                ),
                self.total_client_samples_round,
                len(
                    self.global_prototypes
                ),
                shared_classes,
                single_contributor_classes,
                upload_bytes,
                f"{aggregation_time:.6f}",
                f"{round_duration:.6f}",
                f"{elapsed:.6f}",
                snapshot.name,
                timestamp(),
            ])

        print("")
        print(
            f"[SERVER] AGGREGATION COMPLETE "
            f"-> round={completed_round}"
        )

        print(
            f"         clients="
            f"{len(used_clients)}"
        )

        print(
            f"         global_classes="
            f"{len(self.global_prototypes)}"
        )

        print(
            f"         shared_classes="
            f"{shared_classes}"
        )

        print(
            f"         single-client_classes="
            f"{single_contributor_classes}"
        )

        print(
            f"         upload_total="
            f"{upload_bytes:,} B"
        )

        print(
            f"         aggregation="
            f"{aggregation_time:.6f} s"
        )

        print(
            f"         round_duration="
            f"{round_duration:.3f} s"
        )

        self._reset_round_state()


    # ========================================================
    # Client upload
    # ========================================================

    def SendSharedUpdate(
        self,
        request,
        context,
    ):

        metadata_client_id = (
            safe_client_id(
                context
            )
        )

        # ACTUAL SERIALIZED PROTOTYPE PAYLOAD.
        bytes_received = len(
            request.weights
        )

        request_round = int(
            request.round
        )

        request_num_samples = int(
            request.num_samples
        )

        if (
            metadata_client_id
            not in EXPECTED_CLIENTS
        ):

            self._log_update(
                metadata_client_id
                or "missing",
                request_round,
                request_num_samples,
                0,
                bytes_received,
                False,
                "unknown_or_missing_client_id",
            )

            return myproto_pb2.Ack(
                ok=False
            )

        try:

            (
                parsed_prototypes,
                payload_round,
                num_samples,
            ) = self._parse_update(
                request,
                metadata_client_id,
            )

        except Exception as exc:

            self._log_update(
                metadata_client_id,
                request_round,
                request_num_samples,
                0,
                bytes_received,
                False,
                f"invalid_payload: {exc}",
            )

            print(
                f"[SERVER] REJECT "
                f"{metadata_client_id}: "
                f"{exc}"
            )

            return myproto_pb2.Ack(
                ok=False
            )

        with self.lock:

            if (
                request_round
                != self.current_round
            ):

                self._log_update(
                    metadata_client_id,
                    request_round,
                    num_samples,
                    len(
                        parsed_prototypes
                    ),
                    bytes_received,
                    False,
                    "request_round_mismatch",
                )

                return myproto_pb2.Ack(
                    ok=False
                )

            if (
                payload_round
                != self.current_round
            ):

                self._log_update(
                    metadata_client_id,
                    payload_round,
                    num_samples,
                    len(
                        parsed_prototypes
                    ),
                    bytes_received,
                    False,
                    "payload_round_mismatch",
                )

                return myproto_pb2.Ack(
                    ok=False
                )

            # Duplicate accepted update:
            # acknowledge but do NOT count twice.
            if (
                metadata_client_id
                in self.seen_clients
            ):

                self._log_update(
                    metadata_client_id,
                    request_round,
                    num_samples,
                    len(
                        parsed_prototypes
                    ),
                    bytes_received,
                    True,
                    "duplicate_already_accepted",
                )

                return myproto_pb2.Ack(
                    ok=True
                )

            if (
                self.experiment_start_time
                is None
            ):

                self.experiment_start_time = (
                    time.perf_counter()
                )

            if (
                self.round_start_time
                is None
            ):

                self.round_start_time = (
                    time.perf_counter()
                )

            self.seen_clients.add(
                metadata_client_id
            )

            self.client_payloads[
                metadata_client_id
            ] = {
                "prototypes":
                    parsed_prototypes,

                "num_samples":
                    num_samples,
            }

            self.bytes_received_round += (
                bytes_received
            )

            self.total_client_samples_round += (
                num_samples
            )

            self._log_update(
                metadata_client_id,
                request_round,
                num_samples,
                len(
                    parsed_prototypes
                ),
                bytes_received,
                True,
                "accepted",
            )

            print(
                f"[SERVER] ACCEPT "
                f"{metadata_client_id} | "
                f"round={self.current_round} | "
                f"classes="
                f"{len(parsed_prototypes)} | "
                f"upload="
                f"{bytes_received} B | "
                f"clients="
                f"{len(self.seen_clients)}/"
                f"{MIN_CLIENTS_TO_AGG}"
            )

            if (
                len(
                    self.seen_clients
                )
                >= MIN_CLIENTS_TO_AGG
            ):

                missing = (
                    EXPECTED_CLIENTS
                    - self.seen_clients
                )

                if missing:

                    print(
                        "[SERVER] Waiting because "
                        "expected clients are "
                        f"missing: {sorted(missing)}"
                    )

                else:

                    self._finalize_round()

            return myproto_pb2.Ack(
                ok=True
            )


    # ========================================================
    # Client download
    # ========================================================

    def GetSharedWeights(
        self,
        request,
        context,
    ):

        client_id = (
            safe_client_id(
                context
            )
            or "unknown"
        )

        with self.lock:

            response_object = {
                "round":
                    int(
                        self.current_round
                    ),

                "proto_dim":
                    PROTO_DIM,

                "prototypes":
                    self.global_prototypes,
            }

            payload = pickle.dumps(
                response_object,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

            server_round = int(
                self.current_round
            )

            # ACTUAL SERIALIZED DOWNLOAD PAYLOAD.
            bytes_sent = len(
                payload
            )

            number_of_classes = len(
                self.global_prototypes
            )

            # --------------------------------------------
            # Raw traffic
            # --------------------------------------------

            self.raw_download_bytes_total += (
                bytes_sent
            )

            self.raw_pull_count_total += 1

            self.raw_downloads_by_round[
                server_round
            ] += bytes_sent

            self.raw_pull_count_by_round[
                server_round
            ] += 1

            # --------------------------------------------
            # Unique communication
            # --------------------------------------------

            first_unique_pull = 0

            if (
                client_id
                in EXPECTED_CLIENTS

                and server_round > 0

                and client_id
                not in self.unique_downloads[
                    server_round
                ]
            ):

                self.unique_downloads[
                    server_round
                ][client_id] = (
                    bytes_sent
                )

                self.unique_download_bytes_total += (
                    bytes_sent
                )

                first_unique_pull = 1

        with PULL_LOG.open(
            "a",
            newline="",
        ) as file:

            csv.writer(file).writerow([
                server_round,
                client_id,
                number_of_classes,
                number_of_classes
                * PROTO_DIM,
                bytes_sent,
                first_unique_pull,
                timestamp(),
            ])

        if first_unique_pull:

            print(
                f"[SERVER] UNIQUE PULL | "
                f"client={client_id} | "
                f"round={server_round} | "
                f"classes="
                f"{number_of_classes} | "
                f"download="
                f"{bytes_sent} B"
            )

            # If all clients downloaded this
            # completed round, finalize communication.
            with self.lock:
                self._finalize_communication_for_round(
                    server_round
                )

        return myproto_pb2.SharedWeights(
            weights=payload,
            round=server_round,
        )


# ============================================================
# Server
# ============================================================

def serve():

    server = grpc.server(
        futures.ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ),
        options=[
            (
                "grpc.max_send_message_length",
                MAX_GRPC_MSG,
            ),
            (
                "grpc.max_receive_message_length",
                MAX_GRPC_MSG,
            ),
        ],
    )

    if (OUT_DIR / "global_prototypes_latest.pkl").exists() and os.environ.get("ALLOW_OVERWRITE", "0") != "1":
        raise FileExistsError(
            f"Existing FedProto server checkpoint: {OUT_DIR}. "
            "Use a fresh OUT_DIR or set ALLOW_OVERWRITE=1 for an intentional reset."
        )

    if os.environ.get("ALLOW_OVERWRITE", "0") == "1":
        for stale in OUT_DIR.glob("server_fedproto_*.csv"):
            stale.unlink()
        for stale in OUT_DIR.glob("global_prototypes_*.pkl"):
            stale.unlink()
        latest_summary = OUT_DIR / "global_prototypes_latest_summary.json"
        if latest_summary.exists():
            latest_summary.unlink()

    servicer = (
        FedProtoAggregator()
    )

    (
        myproto_pb2_grpc
        .add_AggregatorServicer_to_server(
            servicer,
            server,
        )
    )

    bound_port = (
        server.add_insecure_port(
            SERVER_ADDRESS
        )
    )

    if bound_port == 0:

        raise RuntimeError(
            "Failed to bind gRPC server "
            f"on {SERVER_ADDRESS}."
        )

    server.start()

    print("")
    print(
        "[SERVER] FedProto server running "
        f"on {SERVER_ADDRESS}"
    )
    print("")

    try:

        while True:
            time.sleep(
                3600
            )

    except KeyboardInterrupt:

        print(
            "\n[SERVER] Shutting down..."
        )

        server.stop(
            grace=5
        )


if __name__ == "__main__":
    serve()