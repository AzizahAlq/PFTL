#!/usr/bin/env python3.10
"""Six-client strict-barrier, shared_dense-only weighted PFTL aggregator.

Protocol: clients train locally for round 1, submit with request.round=0;
server publishes its first global only after all six distinct updates arrive.
Run a NEW server process and OUT_DIR for each experimental seed.
"""
import os
import csv
import pickle
import threading
import time
from datetime import datetime
from concurrent import futures
from pathlib import Path

import grpc
import numpy as np
import myproto_pb2
import myproto_pb2_grpc

SERVER_ADDRESS = os.environ.get('SERVER_ADDRESS', '0.0.0.0:50051')
MIN_CLIENTS_TO_AGG = int(os.environ.get('MIN_CLIENTS_TO_AGG', '6'))
SEED = int(os.environ.get('SEED', '456'))
EXPECTED_CLIENTS = set(os.environ.get('EXPECTED_CLIENTS', 'client1,client2,client3,client4,client5,client6').split(','))
BASE_DIR = Path(os.environ.get('PFTL_ROOT', str(Path(__file__).resolve().parent)))
OUT_DIR = Path(os.environ.get('SERVER_OUT_DIR', str(BASE_DIR / 'results' / f'seed_{SEED}' / 'server')))
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import study_config as _study
_STUDY = _study.read_env()
SHARED_KERNEL_SHAPE = (16, _STUDY['shared_dim'])
SHARED_BIAS_SHAPE = (_STUDY['shared_dim'],)
MAX_GRPC_MSG = 50 * 1024 * 1024

if MIN_CLIENTS_TO_AGG != len(EXPECTED_CLIENTS):
    raise ValueError('MIN_CLIENTS_TO_AGG must equal the number of EXPECTED_CLIENTS')
if MIN_CLIENTS_TO_AGG != 6:
    raise ValueError('This experiment requires exactly six clients')
if OUT_DIR.exists() and (OUT_DIR / 'server_agg_log.csv').exists() and os.environ.get('ALLOW_OVERWRITE') != '1':
    raise RuntimeError(f'Server results already exist in {OUT_DIR}. Use a fresh seed or ALLOW_OVERWRITE=1.')
OUT_DIR.mkdir(parents=True, exist_ok=True)
_study.write_actual(OUT_DIR,_STUDY,'server',SEED,int(os.environ.get('NUM_ROUNDS','20')))
AGG_LOG = OUT_DIR / 'server_agg_log.csv'
UPDATE_LOG = OUT_DIR / 'server_update_log.csv'
PULL_LOG = OUT_DIR / 'server_pull_log.csv'


def stamp():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def log_row(path, row):
    with path.open('a', newline='') as fh:
        csv.writer(fh).writerow(row)


def valid_weights(obj):
    if not isinstance(obj, (list, tuple)) or len(obj) != 2:
        return None
    try:
        kernel, bias = (np.asarray(x) for x in obj)
        if kernel.shape != SHARED_KERNEL_SHAPE or bias.shape != SHARED_BIAS_SHAPE:
            return None
        if not np.issubdtype(kernel.dtype, np.number) or not np.issubdtype(bias.dtype, np.number):
            return None
        if not np.isfinite(kernel).all() or not np.isfinite(bias).all():
            return None
        return [kernel.astype(np.float64), bias.astype(np.float64)]
    except (TypeError, ValueError, OverflowError):
        return None


def save_snapshot(round_id, weights):
    obj = {'round': round_id, 'global_shared': weights, 'seed': SEED, 'timestamp': stamp()}
    dest = OUT_DIR / f'global_shared_round_{round_id:03d}.pkl'
    with dest.open('wb') as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    latest_tmp = OUT_DIR / 'global_shared_latest.pkl.tmp'
    with latest_tmp.open('wb') as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    latest_tmp.replace(OUT_DIR / 'global_shared_latest.pkl')
    return dest.name


class PFTLSharedAggregator(myproto_pb2_grpc.AggregatorServicer):
    def __init__(self):
        self.lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.current_round = 0
        self.global_shared = None
        self.seen_clients = set()
        self.total_samples = 0
        self.weighted_sums = None
        self.bytes_received = 0
        for path, header in (
            (AGG_LOG, ['server_round_after_agg','num_clients_used','total_samples_used','bytes_received_round','saved_round_pkl','timestamp']),
            (UPDATE_LOG, ['server_round','client_id','client_round','num_samples','bytes_received','accepted','reason','timestamp']),
            (PULL_LOG, ['server_round','client_id','bytes_sent','timestamp']),
        ):
            if not path.exists():
                log_row(path, header)
        print(f'[SERVER] seed={SEED} address={SERVER_ADDRESS} clients={sorted(EXPECTED_CLIENTS)} output={OUT_DIR}', flush=True)

    def _log_update(self, client_id, client_round, n, payload_len, accepted, reason):
        # Caller holds self.lock; serialize with GetSharedWeights log writes too.
        with self.log_lock:
            log_row(UPDATE_LOG, [self.current_round, client_id, client_round, n, payload_len, int(accepted), reason, stamp()])

    def SendSharedUpdate(self, request, context):
        client_id = dict(context.invocation_metadata()).get('client_id', '')
        client_round = int(request.round)
        n = int(request.num_samples)
        payload_len = len(request.weights)
        with self.lock:
            if client_id not in EXPECTED_CLIENTS:
                self._log_update(client_id, client_round, n, payload_len, False, 'unknown_client')
                return myproto_pb2.Ack(ok=False)
            if client_round != self.current_round:
                self._log_update(client_id, client_round, n, payload_len, False, 'round_mismatch')
                return myproto_pb2.Ack(ok=False)
            if client_id in self.seen_clients:
                self._log_update(client_id, client_round, n, payload_len, True, 'duplicate_ignored')
                return myproto_pb2.Ack(ok=True)
            if n <= 0 or not request.weights or payload_len > MAX_GRPC_MSG:
                self._log_update(client_id, client_round, n, payload_len, False, 'invalid_payload_or_samples')
                return myproto_pb2.Ack(ok=False)
            try:
                decoded = pickle.loads(request.weights)
            except Exception:
                decoded = None
            arrays = valid_weights(decoded)
            if arrays is None:
                self._log_update(client_id, client_round, n, payload_len, False, 'invalid_shared_shape_or_values')
                return myproto_pb2.Ack(ok=False)

            # Validate completely before changing accumulated state.
            if self.weighted_sums is None:
                new_sums = [a * n for a in arrays]
            else:
                new_sums = [s + a * n for s, a in zip(self.weighted_sums, arrays)]
            if not all(np.isfinite(s).all() for s in new_sums):
                self._log_update(client_id, client_round, n, payload_len, False, 'nonfinite_accumulation')
                return myproto_pb2.Ack(ok=False)
            self.weighted_sums = new_sums
            self.total_samples += n
            self.bytes_received += payload_len
            self.seen_clients.add(client_id)
            self._log_update(client_id, client_round, n, payload_len, True, 'accepted')
            print(f'[SERVER] round={self.current_round} accepted={client_id} ({len(self.seen_clients)}/6)', flush=True)

            if self.seen_clients == EXPECTED_CLIENTS:
                averaged = [(s / self.total_samples).astype(np.float32) for s in self.weighted_sums]
                new_round = self.current_round + 1
                snapshot = save_snapshot(new_round, averaged)
                with self.log_lock:
                    log_row(AGG_LOG, [new_round, len(self.seen_clients), self.total_samples, self.bytes_received, snapshot, stamp()])
                self.global_shared = averaged
                self.current_round = new_round
                self.seen_clients = set()
                self.weighted_sums = None
                self.total_samples = 0
                self.bytes_received = 0
                print(f'[SERVER] AGG DONE -> server_round={new_round}', flush=True)
            return myproto_pb2.Ack(ok=True)

    def GetSharedWeights(self, request, context):
        client_id = dict(context.invocation_metadata()).get('client_id', '')
        with self.lock:
            payload = pickle.dumps([] if self.global_shared is None else self.global_shared,
                                   protocol=pickle.HIGHEST_PROTOCOL)
            round_id = self.current_round
        with self.log_lock:
            log_row(PULL_LOG, [round_id, client_id, len(payload), stamp()])
        return myproto_pb2.SharedWeights(weights=payload, round=round_id)


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16), options=[
        ('grpc.max_send_message_length', MAX_GRPC_MSG),
        ('grpc.max_receive_message_length', MAX_GRPC_MSG),
    ])
    myproto_pb2_grpc.add_AggregatorServicer_to_server(PFTLSharedAggregator(), server)
    if server.add_insecure_port(SERVER_ADDRESS) == 0:
        raise RuntimeError(f'Cannot bind to {SERVER_ADDRESS}')
    server.start()
    print(f'[SERVER] Running on {SERVER_ADDRESS}', flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=0).wait()


if __name__ == '__main__':
    serve()
