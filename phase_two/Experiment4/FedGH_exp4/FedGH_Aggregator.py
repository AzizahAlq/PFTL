#!/usr/bin/env python3.10
"""FedGH global classifier server: trains on client-uploaded class-wise mean embeddings and labels.
No backbone or local classifier parameters are aggregated. Strict 5-client barrier.
Uses existing protobuf RPCs; the serialized payload is FedGH-specific.
"""
import os, csv, pickle, threading, time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
from pathlib import Path
from concurrent import futures
from datetime import datetime, timezone
import grpc
import numpy as np
import myproto_pb2, myproto_pb2_grpc

SEED=int(os.getenv('SEED','32'))
N=5
PORT=int(os.getenv('PORT','50051'))
DIM=8
CLASSES=11
EPOCHS=int(os.getenv('HEADER_EPOCHS','1'))
LR=float(os.getenv('HEADER_LR','0.01'))
OUT=fp.output_dir('FedGH','server')
OUT.mkdir(parents=True,exist_ok=True)

def stamp(): return datetime.now(timezone.utc).isoformat()
CSV_LOCK=threading.Lock()
def write_csv(name,header,row):
    with CSV_LOCK:
        p=OUT/name
        with p.open('a',newline='') as f:
            w=csv.writer(f)
            if f.tell()==0:w.writerow(header)
            w.writerow(row)

class Server(myproto_pb2_grpc.AggregatorServicer):
    def __init__(self):
        if N < 1 or EPOCHS < 1 or LR <= 0: raise ValueError('Invalid FedGH server configuration')
        self.lock=threading.RLock();self.round=0;self.updates={}
        self.rng=np.random.default_rng(SEED)
        self.W=self.rng.normal(0,0.02,(DIM,CLASSES)).astype('float32')
        self.b=np.zeros(CLASSES,dtype='float32')
        self.ready=False
    def GetSharedWeights(self,request,context):
        with self.lock:
            payload=pickle.dumps({'kind':'fedgh_header','W':self.W,'b':self.b,'classes':CLASSES},protocol=pickle.HIGHEST_PROTOCOL) if self.ready else b''
            r=self.round
        write_csv('server_pull_log.csv',['server_round','client_id','bytes_sent','timestamp'],[r,dict(context.invocation_metadata()).get('client_id','unknown'),len(payload),stamp()])
        return myproto_pb2.SharedWeights(weights=payload,round=r)
    def SendSharedUpdate(self,request,context):
        cid=dict(context.invocation_metadata()).get('client_id','unknown')
        if cid not in {f'client{i}' for i in range(1,N+1)}:
            print('Rejected unknown client ID:',cid,flush=True)
            return myproto_pb2.Ack(ok=False)
        try:
            packet=pickle.loads(request.weights)
            if not isinstance(packet,dict) or packet.get('kind')!='fedgh_class_means':raise ValueError('invalid payload kind')
            x=np.asarray(packet['features'],dtype=np.float32);y=np.asarray(packet['labels'],dtype=np.int64)
            if x.ndim!=2 or x.shape[1]!=DIM or y.ndim!=1 or len(x)!=len(y) or not len(x):raise ValueError('feature shape')
            counts=np.asarray(packet['counts'],dtype=np.int64)
            if len(x)>CLASSES or len(np.unique(y))!=len(y):raise ValueError('expected at most one mean per class')
            if counts.shape!=(len(y),) or (counts<=0).any():raise ValueError('invalid class counts')
            if set(y.tolist())!=set(fp.GLOBAL_IDS[cid]) or not (counts==700).all():raise ValueError("unexpected semantic IDs or class counts")
            if not np.isfinite(x).all() or (y<0).any() or (y>=CLASSES).any():raise ValueError('invalid values')
        except Exception as e:
            print('Rejected',cid,str(e),flush=True)
            return myproto_pb2.Ack(ok=False)
        with self.lock:
            if int(request.round)!=self.round:return myproto_pb2.Ack(ok=False)
            if cid in self.updates:return myproto_pb2.Ack(ok=True)
            self.updates[cid]=(x,y)
            write_csv('server_update_log.csv',['round','client_id','features','bytes_received','timestamp'],[self.round,cid,len(x),len(request.weights),stamp()])
            if len(self.updates)==N:
                t=time.perf_counter()
                ordered=sorted(self.updates, key=lambda c: int(c.removeprefix('client')))
                X=np.concatenate([self.updates[c][0] for c in ordered])
                Y=np.concatenate([self.updates[c][1] for c in ordered])
                # Original FedGH: each (client, class) mean is one training
                # example for the server header, regardless of class sample count.
                # SGD on individual prototypes matches the official update unit.
                for _ in range(EPOCHS):
                    for idx in range(len(Y)):
                        a=X[idx];label=int(Y[idx])
                        z=a@self.W+self.b;z-=np.max(z)
                        probs=np.exp(z);probs/=probs.sum()
                        probs[label]-=1.0
                        self.W-=LR*np.outer(a,probs)
                        self.b-=LR*probs
                if not (np.isfinite(self.W).all() and np.isfinite(self.b).all()):
                    raise FloatingPointError('Global header diverged; refusing to broadcast nonfinite weights')
                self.round+=1;self.ready=True
                (OUT/f'global_header_round_{self.round:03d}.pkl').write_bytes(pickle.dumps({'W':self.W,'b':self.b,'round':self.round}))
                write_csv('server_agg_log.csv',['server_round_after_agg','num_clients_used','features_used','header_train_time_sec','timestamp'],[self.round,N,len(Y),time.perf_counter()-t,stamp()])
                self.updates.clear()
                print(f'[FedGH] aggregated round {self.round} with {len(Y)} class means',flush=True)
        return myproto_pb2.Ack(ok=True)

if __name__=='__main__':
    server=grpc.server(futures.ThreadPoolExecutor(max_workers=32),options=[('grpc.max_receive_message_length',50*1024*1024),('grpc.max_send_message_length',50*1024*1024)])
    myproto_pb2_grpc.add_AggregatorServicer_to_server(Server(),server)
    server.add_insecure_port(f'127.0.0.1:{PORT}');server.start()
    print(f'FedGH server listening on {PORT}, clients={N}, seed={SEED}',flush=True)
    server.wait_for_termination()
