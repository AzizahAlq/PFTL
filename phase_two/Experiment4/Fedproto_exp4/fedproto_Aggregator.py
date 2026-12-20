import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
#!/usr/bin/env python3.10
# -*- coding: utf-8 -*-

"""
FedProto Aggregator — CIC-IDS-2017
Strict 5-client barrier, shared BENIGN / disjoint attack labels.

Expected clients:
    client1, client2, client3, client4, client5

Global semantic IDs:
     0 BENIGN
     1 Bot
     2 DDoS
     3 DoS GoldenEye
     4 DoS Hulk
     5 DoS Slowhttptest
     6 DoS slowloris
     7 FTP-Patator
     8 PortScan
     9 SSH-Patator
    10 Web Attack - Brute Force

Expected gRPC protobuf interface:
    rpc GetSharedWeights(EmptyRequest) returns (SharedWeights)
    rpc SendSharedUpdate(SharedUpdate) returns (Ack)

SharedWeights fields:
    bytes weights
    int32/int64 round

SharedUpdate fields:
    bytes weights
    int32/int64 round
    int32/int64 num_samples

Ack field:
    bool ok

Client identity is supplied as gRPC metadata:
    ("client_id", "client1")

Expected pickled client payload:
{
    "client_id": "client1",
    "round": 0,
    "proto_dim": 8,
    "prototypes": {
        0: {
            "semantic_label": "BENIGN",
            "prototype": np.ndarray(shape=(8,), dtype=np.float32),
            "count": 700,
            "local_id": 0
        },
        ...
    }
}

Important:
- Prototype dictionary keys are GLOBAL semantic IDs.
- Local classifier IDs must never be used as server semantic keys.
- Only BENIGN is shared by all five clients.
- Attack classes are disjoint.
- Prototypes are aggregated independently by global semantic ID.
"""

import csv
import json
import pickle
import threading
import time
from collections import defaultdict
from concurrent import futures
from datetime import datetime
import os
from pathlib import Path

import grpc
import numpy as np

import myproto_pb2
import myproto_pb2_grpc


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
}

NUM_EXPECTED_CLIENTS = len(EXPECTED_CLIENTS)
PROTO_DIM = 8
MAX_WORKERS = 20
MAX_GRPC_MSG = 50 * 1024 * 1024

CLASS_NAMES = fp.CLASSES

ID_TO_SEMANTIC = {
    i: label for i, label in enumerate(CLASS_NAMES)
}

SEMANTIC_TO_ID = {
    label: i for i, label in ID_TO_SEMANTIC.items()
}

EXPECTED_CLASS_IDS_BY_CLIENT = {c:set(ids) for c,ids in fp.GLOBAL_IDS.items()}

BASE_DIR = Path(os.environ.get("EXP4_OUTPUT_ROOT", str(fp.OUTPUT)))

OUT_DIR = Path(os.environ.get("OUT_DIR", str(BASE_DIR / "server_logs")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGG_LOG = OUT_DIR / "aggregation_log.csv"
UPDATE_LOG = OUT_DIR / "client_update_log.csv"
PULL_LOG = OUT_DIR / "client_pull_log.csv"
CLASS_LOG = OUT_DIR / "class_aggregation_log.csv"
LATEST_JSON = OUT_DIR / "latest_global_prototypes.json"


# ============================================================
# Utilities
# ============================================================

def timestamp():
    return datetime.now().isoformat(timespec="seconds")


def ensure_csv(path: Path, header):
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)


def safe_client_id(context):
    """Read client_id from gRPC metadata."""
    try:
        metadata = dict(context.invocation_metadata())
        value = metadata.get("client_id")
        if value is None:
            value = metadata.get("client-id")
        if value is None:
            return None
        return str(value).strip()
    except Exception:
        return None


def save_latest_json(server_round, global_prototypes):
    summary = {
        "server_round": int(server_round),
        "proto_dim": PROTO_DIM,
        "global_label_mapping": ID_TO_SEMANTIC,
        "global_prototypes": {},
        "timestamp": timestamp(),
    }

    for global_id, entry in sorted(global_prototypes.items()):
        proto = np.asarray(entry["prototype"], dtype=np.float32)

        summary["global_prototypes"][str(global_id)] = {
            "semantic_label": entry["semantic_label"],
            "count": int(entry["count"]),
            "contributors": list(entry.get("contributors", [])),
            "num_contributors": len(entry.get("contributors", [])),
            "prototype_l2_norm": float(np.linalg.norm(proto)),
        }

    with LATEST_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def save_round_snapshot(server_round, global_prototypes):
    path = OUT_DIR / f"global_prototypes_round_{server_round:03d}.pkl"

    obj = {
        "round": int(server_round),
        "proto_dim": PROTO_DIM,
        "global_prototypes": global_prototypes,
        "timestamp": timestamp(),
    }

    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

    return path


# ============================================================
# FedProto Aggregator
# ============================================================

class FedProtoAggregator(myproto_pb2_grpc.AggregatorServicer):

    def __init__(self):
        self.lock = threading.Lock()

        # Round 0 means clients train their first local epoch with
        # no global prototypes, then submit round-0 prototypes.
        self.current_round = 0

        # {
        #   global_id: {
        #       "semantic_label": str,
        #       "prototype": np.ndarray(8,),
        #       "count": int,
        #       "contributors": [client_id, ...]
        #   }
        # }
        self.global_prototypes = {}

        self._reset_round_state()

        ensure_csv(
            AGG_LOG,
            [
                "submitted_round",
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
                "snapshot_file",
                "timestamp",
            ],
        )

        ensure_csv(
            UPDATE_LOG,
            [
                "server_round",
                "client_id",
                "request_round",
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
                "number_of_global_prototypes",
                "prototype_values_sent",
                "bytes_sent",
                "timestamp",
            ],
        )

        ensure_csv(
            CLASS_LOG,
            [
                "submitted_round",
                "global_id",
                "semantic_label",
                "contributors",
                "num_contributors",
                "total_class_samples",
                "shared_across_clients",
                "timestamp",
            ],
        )

        print("=" * 80)
        print("FEDPROTO CIC-IDS-2017 STRICT 5-CLIENT SERVER")
        print("=" * 80)
        print(f"Address       : {SERVER_ADDRESS}")
        print(f"Proto dim     : {PROTO_DIM}")
        print(f"Clients       : {sorted(EXPECTED_CLIENTS)}")
        print(f"Output        : {OUT_DIR}")
        print("\nGlobal semantic dictionary:")
        for class_id, label in ID_TO_SEMANTIC.items():
            print(f"  {class_id:2d} -> {label}")

        print("\nExpected prototype IDs:")
        for client_id in sorted(EXPECTED_CLASS_IDS_BY_CLIENT):
            print(
                f"  {client_id}: "
                f"{sorted(EXPECTED_CLASS_IDS_BY_CLIENT[client_id])}"
            )
        print("=" * 80)

    # --------------------------------------------------------
    # Round state
    # --------------------------------------------------------

    def _reset_round_state(self):
        self.seen_clients = set()
        self.client_payloads = {}
        self.bytes_received_round = 0
        self.total_client_samples_round = 0
        self.round_start_time = None

    # --------------------------------------------------------
    # Logging
    # --------------------------------------------------------

    def _log_update(
        self,
        client_id,
        request_round,
        num_samples,
        num_classes,
        bytes_received,
        accepted,
        reason,
    ):
        with UPDATE_LOG.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    self.current_round,
                    client_id,
                    request_round,
                    num_samples,
                    num_classes,
                    num_classes * PROTO_DIM,
                    bytes_received,
                    int(bool(accepted)),
                    reason,
                    timestamp(),
                ]
            )

    # --------------------------------------------------------
    # Payload parsing and validation
    # --------------------------------------------------------

    def _parse_update(self, request, metadata_client_id):
        try:
            payload = pickle.loads(request.weights)
        except Exception as exc:
            raise ValueError(
                f"Could not unpickle request.weights: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise ValueError("Payload must be a dictionary.")

        payload_client_id = str(
            payload.get("client_id", metadata_client_id)
        ).strip()

        if payload_client_id != metadata_client_id:
            raise ValueError(
                "Payload client_id does not match gRPC metadata: "
                f"{payload_client_id!r} != {metadata_client_id!r}"
            )

        payload_round = int(payload.get("round", request.round))

        if payload_round != int(request.round):
            raise ValueError(
                "Payload round does not match request.round: "
                f"{payload_round} != {int(request.round)}"
            )

        payload_proto_dim = int(payload.get("proto_dim", PROTO_DIM))

        if payload_proto_dim != PROTO_DIM:
            raise ValueError(
                f"proto_dim={payload_proto_dim}; expected {PROTO_DIM}."
            )

        raw_prototypes = payload.get("prototypes")

        if not isinstance(raw_prototypes, dict) or not raw_prototypes:
            raise ValueError(
                "Payload 'prototypes' must be a non-empty dictionary."
            )

        expected_ids = EXPECTED_CLASS_IDS_BY_CLIENT[metadata_client_id]
        received_ids = set()

        parsed = {}

        for raw_global_id, raw_entry in raw_prototypes.items():

            try:
                global_id = int(raw_global_id)
            except Exception as exc:
                raise ValueError(
                    f"Invalid prototype key {raw_global_id!r}."
                ) from exc

            if global_id not in ID_TO_SEMANTIC:
                raise ValueError(
                    f"Unknown global semantic class ID: {global_id}."
                )

            received_ids.add(global_id)

            if not isinstance(raw_entry, dict):
                raise ValueError(
                    f"Prototype entry for class {global_id} "
                    "must be a dictionary."
                )

            semantic_label = str(
                raw_entry.get(
                    "semantic_label",
                    ID_TO_SEMANTIC[global_id],
                )
            ).strip()

            expected_semantic = ID_TO_SEMANTIC[global_id]

            if semantic_label != expected_semantic:
                raise ValueError(
                    f"Class {global_id} semantic mismatch: "
                    f"{semantic_label!r} != {expected_semantic!r}."
                )

            if "prototype" not in raw_entry:
                raise ValueError(
                    f"Class {global_id} has no 'prototype'."
                )

            prototype = np.asarray(
                raw_entry["prototype"],
                dtype=np.float32,
            ).reshape(-1)

            if prototype.shape != (PROTO_DIM,):
                raise ValueError(
                    f"Class {global_id} prototype shape "
                    f"{prototype.shape}; expected ({PROTO_DIM},)."
                )

            if not np.all(np.isfinite(prototype)):
                raise ValueError(
                    f"Class {global_id} prototype contains NaN/Inf."
                )

            count = int(raw_entry.get("count", 0))

            if count <= 0:
                raise ValueError(
                    f"Class {global_id} count must be positive; "
                    f"received {count}."
                )

            local_id = raw_entry.get("local_id", None)

            if local_id is not None:
                local_id = int(local_id)

            parsed[global_id] = {
                "semantic_label": expected_semantic,
                "prototype": prototype,
                "count": count,
                "local_id": local_id,
            }

        # This catches the exact bug we want to avoid:
        # using local 0/1/2 as semantic prototype IDs.
        if received_ids != expected_ids:
            raise ValueError(
                f"{metadata_client_id} sent global IDs "
                f"{sorted(received_ids)}, but expected "
                f"{sorted(expected_ids)}."
            )

        request_num_samples = int(request.num_samples)

        if request_num_samples <= 0:
            raise ValueError(
                "request.num_samples must be positive."
            )

        sum_class_counts = sum(
            entry["count"] for entry in parsed.values()
        )

        if sum_class_counts != request_num_samples:
            raise ValueError(
                "Sum of prototype class counts does not match "
                f"request.num_samples: {sum_class_counts} != "
                f"{request_num_samples}."
            )

        return parsed, payload_round, request_num_samples

    # --------------------------------------------------------
    # Class-wise FedProto aggregation
    # --------------------------------------------------------

    def _aggregate_round(self):
        """
        Aggregate each GLOBAL semantic class independently.

        Weight:
            p_c = sum_i(n_i,c * p_i,c) / sum_i(n_i,c)

        In this experiment:
        - BENIGN (0) has five contributors.
        - Every attack class has one contributor.

        Therefore unrelated attack classes are never averaged.
        """

        class_entries = defaultdict(list)

        for client_id, client_data in sorted(self.client_payloads.items()):
            for global_id, entry in client_data["prototypes"].items():
                class_entries[global_id].append(
                    {
                        "client_id": client_id,
                        "prototype": entry["prototype"],
                        "count": int(entry["count"]),
                        "semantic_label": entry["semantic_label"],
                    }
                )

        new_global = {}

        for global_id, entries in sorted(class_entries.items()):

            total_count = sum(
                entry["count"] for entry in entries
            )

            if total_count <= 0:
                raise RuntimeError(
                    f"Invalid total count for class {global_id}."
                )

            weighted_sum = np.zeros(
                PROTO_DIM,
                dtype=np.float64,
            )

            contributors = []

            for entry in entries:
                weighted_sum += (
                    entry["prototype"].astype(np.float64)
                    * float(entry["count"])
                )
                contributors.append(entry["client_id"])

            prototype = (
                weighted_sum / float(total_count)
            ).astype(np.float32)

            contributors = sorted(contributors)

            new_global[global_id] = {
                "semantic_label": ID_TO_SEMANTIC[global_id],
                "prototype": prototype,
                "count": int(total_count),
                "contributors": contributors,
            }

            with CLASS_LOG.open(
                "a", newline="", encoding="utf-8"
            ) as f:
                csv.writer(f).writerow(
                    [
                        self.current_round,
                        global_id,
                        ID_TO_SEMANTIC[global_id],
                        ",".join(contributors),
                        len(contributors),
                        total_count,
                        int(len(contributors) > 1),
                        timestamp(),
                    ]
                )

        # Defensive retention: normally all 11 classes are represented
        # every round once all five expected clients have submitted.
        for global_id, previous in self.global_prototypes.items():
            if global_id not in new_global:
                new_global[global_id] = {
                    "semantic_label": previous["semantic_label"],
                    "prototype": np.asarray(
                        previous["prototype"],
                        dtype=np.float32,
                    ).copy(),
                    "count": int(previous["count"]),
                    "contributors": list(
                        previous.get("contributors", [])
                    ),
                }

        return new_global

    # --------------------------------------------------------
    # Finish one strict-barrier round
    # --------------------------------------------------------

    def _finalize_round(self):
        missing = EXPECTED_CLIENTS - self.seen_clients

        if missing:
            raise RuntimeError(
                "Cannot finalize round; missing clients: "
                f"{sorted(missing)}"
            )

        submitted_round = self.current_round

        aggregation_start = time.perf_counter()

        new_global = self._aggregate_round()

        aggregation_time = (
            time.perf_counter() - aggregation_start
        )

        round_duration = (
            time.perf_counter() - self.round_start_time
            if self.round_start_time is not None
            else aggregation_time
        )

        used_clients = sorted(self.seen_clients)

        self.global_prototypes = new_global

        # The new prototypes are available for the next client round.
        self.current_round += 1

        snapshot = save_round_snapshot(
            self.current_round,
            self.global_prototypes,
        )

        save_latest_json(
            self.current_round,
            self.global_prototypes,
        )

        shared_classes = sum(
            1
            for entry in self.global_prototypes.values()
            if len(entry.get("contributors", [])) > 1
        )

        single_contributor_classes = sum(
            1
            for entry in self.global_prototypes.values()
            if len(entry.get("contributors", [])) == 1
        )

        with AGG_LOG.open(
            "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow(
                [
                    submitted_round,
                    self.current_round,
                    ",".join(used_clients),
                    len(used_clients),
                    self.total_client_samples_round,
                    len(self.global_prototypes),
                    shared_classes,
                    single_contributor_classes,
                    self.bytes_received_round,
                    f"{aggregation_time:.6f}",
                    f"{round_duration:.6f}",
                    snapshot.name,
                    timestamp(),
                ]
            )

        print(
            f"[SERVER] ROUND {submitted_round} COMPLETE -> "
            f"server_round={self.current_round} | "
            f"clients={len(used_clients)} | "
            f"global_classes={len(self.global_prototypes)} | "
            f"shared_classes={shared_classes} | "
            f"single-client_classes={single_contributor_classes} | "
            f"duration={round_duration:.2f}s"
        )

        self._reset_round_state()

    # --------------------------------------------------------
    # gRPC: client uploads prototypes
    # --------------------------------------------------------

    def SendSharedUpdate(self, request, context):

        metadata_client_id = safe_client_id(context)

        bytes_received = len(request.weights)
        request_round = int(request.round)
        request_num_samples = int(request.num_samples)

        if metadata_client_id not in EXPECTED_CLIENTS:
            self._log_update(
                metadata_client_id or "missing",
                request_round,
                request_num_samples,
                0,
                bytes_received,
                False,
                "unknown_or_missing_client_id",
            )

            print(
                "[SERVER] REJECT unknown/missing client_id: "
                f"{metadata_client_id!r}"
            )

            return myproto_pb2.Ack(ok=False)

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
                f"[SERVER] REJECT {metadata_client_id}: {exc}"
            )

            return myproto_pb2.Ack(ok=False)

        with self.lock:

            if request_round != self.current_round:
                self._log_update(
                    metadata_client_id,
                    request_round,
                    num_samples,
                    len(parsed_prototypes),
                    bytes_received,
                    False,
                    (
                        "request_round_mismatch: "
                        f"client={request_round}, "
                        f"server={self.current_round}"
                    ),
                )

                print(
                    f"[SERVER] REJECT {metadata_client_id}: "
                    f"request round {request_round}, "
                    f"server round {self.current_round}"
                )

                return myproto_pb2.Ack(ok=False)

            if payload_round != self.current_round:
                self._log_update(
                    metadata_client_id,
                    payload_round,
                    num_samples,
                    len(parsed_prototypes),
                    bytes_received,
                    False,
                    (
                        "payload_round_mismatch: "
                        f"payload={payload_round}, "
                        f"server={self.current_round}"
                    ),
                )

                return myproto_pb2.Ack(ok=False)

            if metadata_client_id in self.seen_clients:
                # Safe idempotent retry.
                self._log_update(
                    metadata_client_id,
                    request_round,
                    num_samples,
                    len(parsed_prototypes),
                    bytes_received,
                    True,
                    "duplicate_already_accepted",
                )

                print(
                    f"[SERVER] DUPLICATE {metadata_client_id} "
                    f"round={self.current_round}; already accepted."
                )

                return myproto_pb2.Ack(ok=True)

            if self.round_start_time is None:
                self.round_start_time = time.perf_counter()

            self.seen_clients.add(metadata_client_id)

            self.client_payloads[metadata_client_id] = {
                "prototypes": parsed_prototypes,
                "num_samples": num_samples,
            }

            self.bytes_received_round += bytes_received
            self.total_client_samples_round += num_samples

            self._log_update(
                metadata_client_id,
                request_round,
                num_samples,
                len(parsed_prototypes),
                bytes_received,
                True,
                "accepted",
            )

            print(
                f"[SERVER] ACCEPT {metadata_client_id} | "
                f"round={self.current_round} | "
                f"global_ids={sorted(parsed_prototypes.keys())} | "
                f"clients={len(self.seen_clients)}/"
                f"{NUM_EXPECTED_CLIENTS}"
            )

            if self.seen_clients == EXPECTED_CLIENTS:
                self._finalize_round()

            return myproto_pb2.Ack(ok=True)

    # --------------------------------------------------------
    # gRPC: clients pull current global prototypes
    # --------------------------------------------------------

    def GetSharedWeights(self, request, context):

        client_id = safe_client_id(context) or "unknown"

        with self.lock:

            response_object = {
                "round": int(self.current_round),
                "proto_dim": PROTO_DIM,
                "prototypes": self.global_prototypes,
                "global_label_mapping": ID_TO_SEMANTIC,
            }

            payload = pickle.dumps(
                response_object,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

            server_round = int(self.current_round)
            number_of_classes = len(self.global_prototypes)
            bytes_sent = len(payload)

        with PULL_LOG.open(
            "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow(
                [
                    server_round,
                    client_id,
                    number_of_classes,
                    number_of_classes * PROTO_DIM,
                    bytes_sent,
                    timestamp(),
                ]
            )

        return myproto_pb2.SharedWeights(
            weights=payload,
            round=server_round,
        )


# ============================================================
# Server entry point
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

    servicer = FedProtoAggregator()

    myproto_pb2_grpc.add_AggregatorServicer_to_server(
        servicer,
        server,
    )

    bound_port = server.add_insecure_port(
        SERVER_ADDRESS
    )

    if bound_port == 0:
        raise RuntimeError(
            f"Failed to bind gRPC server to {SERVER_ADDRESS}."
        )

    server.start()

    print(
        f"\n[SERVER] FedProto server running on "
        f"{SERVER_ADDRESS}"
    )
    print(
        "[SERVER] Waiting for client1-client5..."
    )

    try:
        server.wait_for_termination()

    except KeyboardInterrupt:
        print("\n[SERVER] Shutting down...")
        server.stop(grace=5)


if __name__ == "__main__":
    serve()
