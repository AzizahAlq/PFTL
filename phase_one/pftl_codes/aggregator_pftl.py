#!/usr/bin/env python3.10
# PFTL Aggregator: aggregate ONLY shared_dense [W,b] using weighted FedAvg.
# Fresh process per seed; seed is supplied by run_30_seeds_pftl.sh.

import os
import random
import time
import csv
import pickle
import threading
from concurrent import futures

SEED = int(os.environ.get("SEED", "32"))
NUM_CLIENTS = int(os.environ.get("NUM_CLIENTS", "6"))
PORT = int(os.environ.get("PORT", "50051"))

os.environ["PYTHONHASHSEED"] = str(SEED)

import numpy as np
random.seed(SEED)
np.random.seed(SEED)

import grpc
import myproto_pb2
import myproto_pb2_grpc

SHARED_LAYER_NAME = "shared_dense"


class AggregatorService(myproto_pb2_grpc.AggregatorServicer):
    def __init__(self, num_clients=6, save_dir=None):
        self.num_clients = int(num_clients)
        self.current_round = 0
        self.client_updates = {}
        self.lock = threading.Lock()
        self.round_start_time = None

        if save_dir is None:
            save_dir = os.path.join("agg_pftl_shared_dense", f"seed_{SEED}")
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.comm_log_path = os.path.join(self.save_dir, "aggregator_comm_log.csv")
        # Each seed has its own folder/log.
        with open(self.comm_log_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "round", "client_id", "bytes_received", "num_samples",
                "round_duration_sec", "timestamp"
            ])

        self.global_shared = None
        self.shared_shapes = None

        print(
            f"[Aggregator] PFTL shared_dense | SEED={SEED} | "
            f"num_clients={self.num_clients} | save_dir={self.save_dir}"
        )

    def _weighted_average(self, updates):
        total = sum(int(n) for _, n in updates)
        if total <= 0:
            print("[Aggregator] WARNING: total_samples <= 0; keeping previous shared_dense.")
            return self.global_shared

        W_sum = None
        b_sum = None
        for w, n in updates:
            n = int(n)
            W = np.nan_to_num(w[0])
            b = np.nan_to_num(w[1])
            if W_sum is None:
                W_sum = n * W
                b_sum = n * b
            else:
                W_sum += n * W
                b_sum += n * b

        return [W_sum / total, b_sum / total]

    def _persist_global_shared(self, round_number_finished):
        if self.global_shared is None:
            return
        path = os.path.join(
            self.save_dir,
            f"global_{SHARED_LAYER_NAME}_round_{round_number_finished:06d}.pkl"
        )
        with open(path, "wb") as f:
            pickle.dump(self.global_shared, f)

    def SendSharedUpdate(self, request, context):
        md = dict(context.invocation_metadata())
        client_id = md.get("client_id", "")
        if not client_id:
            return myproto_pb2.Ack(
                status="ERROR: Missing client_id",
                current_round=self.current_round
            )

        req_round = int(request.round)
        if req_round != int(self.current_round):
            return myproto_pb2.Ack(
                status=f"ERROR: Round mismatch (got {req_round}, expected {self.current_round})",
                current_round=self.current_round
            )

        try:
            weights = pickle.loads(request.weights)
        except Exception as e:
            print(f"[Aggregator] Unpickle error from {client_id}: {e}")
            return myproto_pb2.Ack(
                status="ERROR: Bad weights",
                current_round=self.current_round
            )

        if not isinstance(weights, (list, tuple)) or len(weights) != 2:
            print(f"[Aggregator] Bad format from {client_id}: expected [W,b]")
            return myproto_pb2.Ack(
                status="ERROR: Bad format",
                current_round=self.current_round
            )

        try:
            W = np.asarray(weights[0])
            b = np.asarray(weights[1])
            if np.isnan(W).any() or np.isnan(b).any():
                print(f"[Aggregator] NaN weights from {client_id}, rejecting.")
                return myproto_pb2.Ack(
                    status="ERROR: NaN in weights",
                    current_round=self.current_round
                )
        except Exception:
            return myproto_pb2.Ack(
                status="ERROR: Non-numpy weights",
                current_round=self.current_round
            )

        num_samples = int(request.num_samples)

        with self.lock:
            if len(self.client_updates) == 0:
                self.round_start_time = time.time()

            if self.global_shared is None:
                self.global_shared = [W.copy(), b.copy()]
                self.shared_shapes = (W.shape, b.shape)
                print(
                    f"[Aggregator] Initialized global {SHARED_LAYER_NAME}: "
                    f"shapes={self.shared_shapes}"
                )

            exp_W, exp_b = self.shared_shapes
            if W.shape != exp_W or b.shape != exp_b:
                print(
                    f"[Aggregator] Shape mismatch from {client_id}: "
                    f"got {W.shape}/{b.shape}, expected {exp_W}/{exp_b}"
                )
                return myproto_pb2.Ack(
                    status="ERROR: Shape mismatch",
                    current_round=self.current_round
                )

            self.client_updates[client_id] = ([W.copy(), b.copy()], num_samples)

            with open(self.comm_log_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    self.current_round,
                    client_id,
                    len(request.weights),
                    num_samples,
                    "",
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                ])

            print(
                f"[Aggregator] Round {self.current_round}: received "
                f"{client_id} ({len(self.client_updates)}/{self.num_clients})"
            )

            if len(self.client_updates) < self.num_clients:
                return myproto_pb2.Ack(
                    status="WAITING",
                    current_round=self.current_round
                )

            finished_round = self.current_round
            print(f"[Aggregator] Aggregating {SHARED_LAYER_NAME} for round {finished_round}...")

            self.global_shared = self._weighted_average(
                list(self.client_updates.values())
            )

            self.current_round += 1
            self.client_updates.clear()
            self._persist_global_shared(finished_round)

            dur = time.time() - self.round_start_time

            try:
                with open(self.comm_log_path, "r", newline="") as f:
                    rows = list(csv.reader(f))
                with open(self.comm_log_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    for row in rows:
                        if (
                            row
                            and row[0] == str(finished_round)
                            and len(row) > 4
                            and row[4] == ""
                        ):
                            row[4] = f"{dur:.3f}"
                        writer.writerow(row)
            except Exception as e:
                print(f"[Aggregator] NOTE: could not backfill duration: {e}")

            print(
                f"[Aggregator] Round {finished_round} complete in {dur:.2f}s. "
                f"Now current_round={self.current_round}"
            )

            return myproto_pb2.Ack(
                status="OK",
                current_round=self.current_round
            )

    def GetSharedWeights(self, request, context):
        if self.global_shared is None:
            return myproto_pb2.SharedResponse(
                weights=b"",
                round=self.current_round
            )

        return myproto_pb2.SharedResponse(
            weights=pickle.dumps(self.global_shared),
            round=self.current_round
        )


if __name__ == "__main__":
    print(f"[Aggregator] Running with SEED = {SEED}")

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=16)
    )

    myproto_pb2_grpc.add_AggregatorServicer_to_server(
        AggregatorService(num_clients=NUM_CLIENTS),
        server
    )

    bound_port = server.add_insecure_port(f"[::]:{PORT}")
    if bound_port == 0:
        raise RuntimeError(f"Could not bind gRPC server to port {PORT}")

    server.start()
    print(f"[Aggregator] Listening on :{PORT} ...")
    server.wait_for_termination()
