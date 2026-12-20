#!/usr/bin/env python3
"""Local gRPC FedProto aggregator; all client prototypes travel over gRPC."""
import argparse, json, threading
from concurrent import futures
from pathlib import Path
import grpc
import numpy as np

def dumps(x): return json.dumps(x,allow_nan=False).encode()
def loads(x): return json.loads(x.decode())
class Aggregator:
    def __init__(self,output):
        self.output=Path(output); self.output.mkdir(parents=True,exist_ok=True)
        self.updates={}
        self.completed={}
        self.lock=threading.Lock()
    def submit(self,req,ctx):
        rnd=int(req['round']); cid=int(req['client'])
        prototypes=req['prototypes']
        with self.lock:
            self.updates.setdefault(rnd,{})[cid]=prototypes
            dest=self.output/f'round_{rnd:03d}_client{cid}.npz'
            payload={}
            for c,entry in prototypes.items():
                payload[f'proto_{c}']=np.asarray(entry['vector'],dtype=np.float32)
                payload[f'count_{c}']=np.asarray(entry['count'],dtype=np.int64)
            np.savez_compressed(dest,**payload)
        return {'ok':True}
    def aggregate(self,req,ctx):
        rnd=int(req['round']); rule=req['rule']
        with self.lock:
            updates=self.updates.get(rnd,{})
            if len(updates)!=9:
                ctx.abort(grpc.StatusCode.FAILED_PRECONDITION,
                          f'round {rnd}: expected 9 clients, got {len(updates)}')
            classes=sorted(set().union(*(u.keys() for u in updates.values())),key=int)
            result={}
            for c in classes:
                entries=[u[c] for u in updates.values() if c in u]
                arr=np.stack([np.asarray(e['vector'],dtype=np.float64) for e in entries])
                counts=np.asarray([e['count'] for e in entries],dtype=np.float64)
                if rule=='mean': vec=np.average(arr,axis=0,weights=counts)
                elif rule=='median': vec=np.median(arr,axis=0)
                elif rule=='trimmed_mean':
                    k=int(np.floor(len(entries)*.2))
                    if 2*k>=len(entries): ctx.abort(grpc.StatusCode.INVALID_ARGUMENT,'trim too large')
                    vec=np.sort(arr,axis=0)[k:len(entries)-k].mean(axis=0)
                else: ctx.abort(grpc.StatusCode.INVALID_ARGUMENT,'unknown aggregator')
                result[c]=vec.astype(np.float32).tolist()
        with self.lock:
            self.completed[rnd]=result
        return {'global_prototypes':result}
    def get(self,req,ctx):
        rnd=int(req['round'])
        with self.lock:
            if rnd in self.completed:
                return {'ready':True,'global_prototypes':self.completed[rnd]}
            updates=self.updates.get(rnd,{})
            if len(updates)==9:
                # Avoid recursive locking: compute after leaving the lock.
                pass
            else:
                return {'ready':False}
        result=self.aggregate({'round':rnd,'rule':req.get('rule','mean')},ctx)
        return {'ready':True,**result}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=50054)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    svc=Aggregator(a.output)
    server=grpc.server(futures.ThreadPoolExecutor(max_workers=12))
    handlers={
      'Submit':grpc.unary_unary_rpc_method_handler(svc.submit,request_deserializer=loads,response_serializer=dumps),
      'Get':grpc.unary_unary_rpc_method_handler(svc.get,request_deserializer=loads,response_serializer=dumps),
      'Aggregate':grpc.unary_unary_rpc_method_handler(svc.aggregate,request_deserializer=loads,response_serializer=dumps),
    }
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler('FedProtoAggregator',handlers),))
    bound=server.add_insecure_port(f'127.0.0.1:{a.port}')
    if bound==0: raise RuntimeError(f'Cannot bind 127.0.0.1:{a.port}; port busy')
    server.start()
    print(f'FedProto gRPC server listening on 127.0.0.1:{a.port}',flush=True)
    server.wait_for_termination()
if __name__=='__main__': main()
