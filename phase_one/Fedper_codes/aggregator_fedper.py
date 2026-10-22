#!/usr/bin/env python3.10
import os, time, csv, pickle, threading
from concurrent import futures
import numpy as np, grpc
import myproto_pb2, myproto_pb2_grpc

SEED=int(os.environ.get("SEED","32"))
os.environ["PYTHONHASHSEED"]=str(SEED); np.random.seed(SEED)
SHARED_LAYER_NAMES=["input_adapter","feat1","shared_dense"]

class AggregatorService(myproto_pb2_grpc.AggregatorServicer):
    def __init__(self,num_clients=6):
        self.num_clients=int(num_clients); self.current_round=0; self.client_updates={}
        self.lock=threading.Lock(); self.global_shared=None; self.expected_shapes=None
        self.seed_dir=os.path.join("agg_fedper",f"seed_{SEED}"); os.makedirs(self.seed_dir,exist_ok=True)
        self.comm_log_path=os.path.join(self.seed_dir,"aggregator_comm_log.csv")
        if not os.path.exists(self.comm_log_path):
            with open(self.comm_log_path,"w",newline="") as f: csv.writer(f).writerow(["round","client_id","bytes_received","timestamp"])
        print(f"[Aggregator] FedPer seed={SEED} | shared={SHARED_LAYER_NAMES}")
    def _validate(self,d):
        if not isinstance(d,dict): return False,"Payload not dict"
        shapes={}
        for n in SHARED_LAYER_NAMES:
            if n not in d or not isinstance(d[n],(list,tuple)) or not d[n]: return False,f"Bad/missing {n}"
            if any(np.isnan(np.asarray(a)).any() for a in d[n]): return False,f"NaN in {n}"
            shapes[n]=[tuple(np.asarray(a).shape) for a in d[n]]
        if self.expected_shapes is None: self.expected_shapes=shapes
        elif shapes!=self.expected_shapes: return False,"Shape mismatch"
        return True,"OK"
    def _avg(self,u):
        total=sum(int(n) for _,n in u); out={}
        for ln in SHARED_LAYER_NAMES:
            sums=[np.zeros_like(np.asarray(a),dtype=np.float64) for a in u[0][0][ln]]
            for d,n in u:
                for j,a in enumerate(d[ln]): sums[j]+=int(n)*np.asarray(a)
            out[ln]=[s/float(total) for s in sums]
        return out
    def SendSharedUpdate(self,request,context):
        cid=dict(context.invocation_metadata()).get("client_id","")
        if not cid: return myproto_pb2.Ack(status="ERROR: Missing client_id",current_round=self.current_round)
        if int(request.round)!=self.current_round: return myproto_pb2.Ack(status="ERROR: Round mismatch",current_round=self.current_round)
        try: d=pickle.loads(request.weights)
        except Exception: return myproto_pb2.Ack(status="ERROR: Bad weights",current_round=self.current_round)
        ok,msg=self._validate(d)
        if not ok: return myproto_pb2.Ack(status=f"ERROR: {msg}",current_round=self.current_round)
        with self.lock:
            self.client_updates[cid]=(d,int(request.num_samples))
            with open(self.comm_log_path,"a",newline="") as f: csv.writer(f).writerow([self.current_round,cid,len(request.weights),time.strftime("%Y-%m-%d %H:%M:%S")])
            print(f"[Aggregator] Round {self.current_round}: got {cid} ({len(self.client_updates)}/{self.num_clients})")
            if len(self.client_updates)<self.num_clients: return myproto_pb2.Ack(status="WAITING",current_round=self.current_round)
            self.global_shared=self._avg(list(self.client_updates.values())); finished=self.current_round
            self.current_round+=1; self.client_updates.clear()
            with open(os.path.join(self.seed_dir,f"aggregated_round_{finished}.pkl"),"wb") as f: pickle.dump(self.global_shared,f,pickle.HIGHEST_PROTOCOL)
            return myproto_pb2.Ack(status="OK",current_round=self.current_round)
    def GetSharedWeights(self,request,context):
        if self.global_shared is None: return myproto_pb2.SharedResponse(weights=b"",round=self.current_round)
        return myproto_pb2.SharedResponse(weights=pickle.dumps(self.global_shared,pickle.HIGHEST_PROTOCOL),round=self.current_round)

if __name__=="__main__":
    port=os.environ.get("PORT","50051"); n=int(os.environ.get("NUM_CLIENTS","6"))
    server=grpc.server(futures.ThreadPoolExecutor(max_workers=20))
    myproto_pb2_grpc.add_AggregatorServicer_to_server(AggregatorService(n),server)
    if server.add_insecure_port(f"[::]:{port}")==0: raise RuntimeError(f"Could not bind port {port}")
    server.start(); print(f"[Aggregator] Listening on :{port} | FedPer | seed={SEED}"); server.wait_for_termination()
