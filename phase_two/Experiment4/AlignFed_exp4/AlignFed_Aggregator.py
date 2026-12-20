#!/usr/bin/env python3.10
"""AlignFed: fixed hypersphere target points (paper Eq. 6) and weighted head averaging (Eq. 7)."""
import os,csv,pickle,threading,time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
from pathlib import Path
from concurrent import futures
from datetime import datetime,timezone
import grpc,numpy as np
from scipy.optimize import minimize
import myproto_pb2,myproto_pb2_grpc
SEED=int(os.getenv('SEED','32'));N=5
PORT=int(os.getenv('PORT','50051'));DIM=8;CLASSES=11
OUT=fp.output_dir('AlignFed','server');OUT.mkdir(parents=True,exist_ok=True)
def stamp():return datetime.now(timezone.utc).isoformat()
CSV_LOCK=threading.Lock()
def write_csv(name,header,row):
 with CSV_LOCK:
  with (OUT/name).open('a',newline='') as f:
   w=csv.writer(f)
   if f.tell()==0:w.writerow(header)
   w.writerow(row)
def targets(seed):
 rng=np.random.default_rng(seed);init=rng.normal(size=(CLASSES,DIM))
 init/=np.linalg.norm(init,axis=1,keepdims=True)
 a=float(os.getenv('TARGET_A','0.1'))
 def obj(flat):
  z=flat.reshape(CLASSES,DIM);z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
  sims=z@z.T/a
  return float(np.mean(np.logaddexp.reduce(sims,axis=1)))
 res=minimize(obj,init.ravel(),method='L-BFGS-B',options={'maxiter':int(os.getenv('TARGET_OPT_STEPS','2000')),'ftol':1e-12})
 z=res.x.reshape(CLASSES,DIM);z/=np.linalg.norm(z,axis=1,keepdims=True)
 return z.astype('float32')
class Server(myproto_pb2_grpc.AggregatorServicer):
 def __init__(self):
  self.lock=threading.RLock();self.round=0;self.seen=set();self.updates={}
  rng=np.random.default_rng(SEED)
  self.W=rng.normal(0,0.02,(DIM,CLASSES)).astype('float32');self.b=np.zeros(CLASSES,dtype='float32')
  self.targets=targets(SEED)
  np.save(OUT/'global_target_points.npy',self.targets)
 def GetSharedWeights(self,request,context):
  with self.lock:
   payload=pickle.dumps({'kind':'alignfed_header','W':self.W,'b':self.b,'targets':self.targets},protocol=pickle.HIGHEST_PROTOCOL)
   r=self.round
  write_csv('server_pull_log.csv',['server_round','client_id','bytes_sent','timestamp'],[r,dict(context.invocation_metadata()).get('client_id','unknown'),len(payload),stamp()])
  return myproto_pb2.SharedWeights(weights=payload,round=r)
 def SendSharedUpdate(self,request,context):
  cid=dict(context.invocation_metadata()).get('client_id','unknown')
  if cid not in fp.CLIENTS:return myproto_pb2.Ack(ok=False)
  try:
   p=pickle.loads(request.weights)
   if not isinstance(p,dict) or p.get('kind')!='alignfed_classifier':raise ValueError('invalid payload')
   W=np.asarray(p['W'],np.float32);b=np.asarray(p['b'],np.float32)
   n=int(request.num_samples)
   if W.shape!=(DIM,CLASSES) or b.shape!=(CLASSES,) or not np.isfinite(W).all() or not np.isfinite(b).all() or n<=0:raise ValueError('invalid header or count')
  except Exception as e:
   print('Rejected',cid,e,flush=True);return myproto_pb2.Ack(ok=False)
  with self.lock:
   if request.round!=self.round:return myproto_pb2.Ack(ok=False)
   if cid in self.seen:return myproto_pb2.Ack(ok=True)
   self.seen.add(cid);self.updates[cid]=(W,b,n)
   write_csv('server_update_log.csv',['round','client_id','samples','bytes_received','timestamp'],[self.round,cid,n,len(request.weights),stamp()])
   if len(self.seen)==N:
    t=time.perf_counter();ordered=[self.updates[c] for c in fp.CLIENTS];total=sum(x[2] for x in ordered)
    self.W=sum(w*(n/total) for w,b,n in ordered).astype('float32')
    self.b=sum(b*(n/total) for w,b,n in ordered).astype('float32')
    self.round+=1
    (OUT/f'global_header_round_{self.round:03d}.pkl').write_bytes(pickle.dumps({'W':self.W,'b':self.b,'round':self.round}))
    write_csv('server_agg_log.csv',['server_round_after_agg','num_clients_used','samples_used','agg_time_sec','timestamp'],[self.round,N,total,time.perf_counter()-t,stamp()])
    self.seen.clear();self.updates.clear()
    print(f'[AlignFed] aggregated round {self.round}, {total} samples',flush=True)
  return myproto_pb2.Ack(ok=True)
if __name__=='__main__':
 server=grpc.server(futures.ThreadPoolExecutor(max_workers=32),options=[('grpc.max_receive_message_length',50*1024*1024),('grpc.max_send_message_length',50*1024*1024)])
 myproto_pb2_grpc.add_AggregatorServicer_to_server(Server(),server)
 server.add_insecure_port(f'127.0.0.1:{PORT}');server.start()
 print(f'AlignFed server listening on {PORT}, clients={N}, seed={SEED}',flush=True)
 server.wait_for_termination()
