#!/usr/bin/env python3.10
"""AlignFed client 8 (Transformer): personalized original backbone and sample-weighted shared classifier.
Implements paper Eq. (3), Eq. (5), Eq. (6), Eq. (7) with fixed global targets.
"""
import os, sys, time, csv, json, uuid, pickle, importlib.util, traceback, fcntl
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import tensorflow as tf
import grpc
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, log_loss
import myproto_pb2, myproto_pb2_grpc

ROOT=Path(__file__).resolve().parent
SEEDS=fp.SEEDS
CANON=['Benign','xss','password','injection','ransomware','scanning','backdoor','mitm','ddos','dos']
NAMES=['MLP','CNN','LSTM','Transformer','MLP','CNN','LSTM','Transformer','MLP']
SCHEMAS=json.loads((ROOT/'csv_schemas.json').read_text())

def stamp():return datetime.now(timezone.utc).isoformat()
def append(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=SCHEMAS[path.name]
    with path.open('a+',newline='',encoding='utf-8') as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX)
        try:
            f.seek(0,2);empty=f.tell()==0
            if not empty:
                f.seek(0)
                if next(csv.reader(f),[])!=fields:raise RuntimeError('CSV schema mismatch: '+str(path))
                f.seek(0,2)
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            if empty:w.writeheader()
            w.writerow(row);f.flush();os.fsync(f.fileno())
        finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def scores(y,probs):
    labels=np.arange(10);pred=np.argmax(probs,axis=1)
    mp,mr,mf,_=precision_recall_fscore_support(y,pred,labels=labels,average='macro',zero_division=0)
    wp,wr,wf,_=precision_recall_fscore_support(y,pred,labels=labels,average='weighted',zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)),macro_precision=float(mp),macro_recall=float(mr),macro_f1=float(mf),weighted_precision=float(wp),weighted_recall=float(wr),weighted_f1=float(wf),loss=float(log_loss(y,probs,labels=labels)),predictions=pred)

def softmax(z):
    z=z-z.max(axis=1,keepdims=True);e=np.exp(z);return e/e.sum(axis=1,keepdims=True)

class Client:
    def __init__(self,num):
        self.num=num;self.cid=f'client{num}';self.arch=NAMES[num-1]
        self.seed=int(os.getenv('SEED',str(SEEDS[int(os.getenv('SEED_INDEX','0'))])))
        tf.keras.utils.set_random_seed(self.seed)
        if self.seed not in SEEDS:raise ValueError(f'Invalid seed {self.seed}')
        self.rounds=int(os.getenv('NUM_ROUNDS','50'))
        self.out=Path(os.getenv('OUT_DIR',str(ROOT/'results'/self.cid)))
        self.out.mkdir(parents=True,exist_ok=True)
        self.runid=f'{self.cid}_seed{self.seed}_{uuid.uuid4().hex[:12]}'
        self.start=stamp();self.done=0
        self.up=0;self.down=0;self.upmsg=0;self.downmsg=0
        self._counted_header_rounds=set()
        self.training_time=0.;self.round_time=0.
        # Load the local AlignFed model/data module without invoking PFTL training.
        # OUT_DIR is overridden so no PFTL results files are written.
        os.environ['OUT_DIR']=str(self.out)
        from types import SimpleNamespace
        p=ROOT/'models'/f'client{num}_{self.arch}.py'
        spec=importlib.util.spec_from_file_location(f'alignfed_model_{num}',p)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        data=fp.load_client(SimpleNamespace(),self.cid,self.out)
        self.data=data;self.mod=mod
        build=getattr(mod,'build_'+self.arch.lower())
        self.model=build(data.input_shape,10)
        self.feature_model=tf.keras.Model(self.model.input,self.model.get_layer('shared_dense').output)
        self.stub_channel=grpc.insecure_channel(os.getenv('SERVER_ADDRESS','localhost:50051'),options=[('grpc.max_send_message_length',50*1024*1024),('grpc.max_receive_message_length',50*1024*1024)])
        self.stub=myproto_pb2_grpc.AggregatorStub(self.stub_channel)
        self.server_round=0;self.header=None;self.targets=None
        self.lambda_start=float(os.getenv("ALIGN_LAMBDA_START","20"))
        self.lambda_end=float(os.getenv("ALIGN_LAMBDA_END","2"))
        self.temperature=float(os.getenv("ALIGN_TAU","1"))
        self.rng=np.random.default_rng(self.seed+num*1000)
        self.local_epochs=int(os.getenv('EPOCHS_PER_ROUND','1'))
        self.batch=int(os.getenv('BATCH_SIZE','128'))
        self.rpc_timeout=float(os.getenv('RPC_TIMEOUT_SEC','120'))
        self.barrier_timeout=float(os.getenv('BARRIER_TIMEOUT_SEC','900'))
        self.check_dataset()
    def check_dataset(self):
        print(f'[{self.cid}] {self.arch} train={len(self.data.y_train)} val={len(self.data.y_val)} test={len(self.data.y_test)} seed={self.seed}',flush=True)
    def log(self,name,row):append(self.out/name,dict(run_id=self.runid,seed=self.seed,client_id=self.cid,timestamp=stamp(),**row))
    def rpc(self,op,req,round_id,attempt=1):
        """Account only application weight payloads, never polling or protobuf envelopes."""
        t=time.perf_counter();response=None;ok=False
        try:
            if op=='send_update':
                response=self.stub.SendSharedUpdate(req,metadata=[('client_id',self.cid)],timeout=self.rpc_timeout)
                ok=bool(response.ok)
            else:
                response=self.stub.GetSharedWeights(req,metadata=[('client_id',self.cid)],timeout=self.rpc_timeout)
                ok=True
            return response
        finally:
            duration=time.perf_counter()-t
            upload=0;download=0
            if ok and op=='send_update':
                upload=len(req.weights)  # serialized local classifier only
            if ok and op!='send_update' and response is not None and response.weights:
                version=int(response.round)
                if version not in self._counted_header_rounds:
                    download=len(response.weights)  # new global payload, once per version
                    self._counted_header_rounds.add(version)
            self.up+=upload;self.down+=download
            self.upmsg+=int(upload>0);self.downmsg+=int(download>0)
            self.log('communication_all_seeds.csv',dict(round=round_id,operation=op,attempt=attempt,
                request_bytes=upload,response_bytes=download,upload_bytes=upload,download_bytes=download,
                total_bytes=upload+download,duration_sec=duration,server_round=int(response.round) if op!='send_update' and response is not None else self.server_round,success=int(ok)))
    def pull(self,op,r):
        response=self.rpc(op,myproto_pb2.EmptyRequest(),r)
        h=pickle.loads(response.weights) if response.weights else None
        if h is not None:
            if h.get('kind')!='alignfed_header' or np.asarray(h['W']).shape!=(8,10) or np.asarray(h['b']).shape!=(10,) or np.asarray(h['targets']).shape!=(10,8):raise ValueError('Invalid global header')
        return int(response.round),h
    def probabilities(self,X,header=None):
        # y_out is the shared classifier; predictions always use the actual model.
        logits=self.model.predict(X,batch_size=1024,verbose=0)
        return softmax(np.asarray(logits))

    def set_header(self,h):
        if h is None: return
        self.model.get_layer('y_out').set_weights([np.asarray(h['W'],np.float32),np.asarray(h['b'],np.float32)])
        self.targets=tf.constant(np.asarray(h['targets'],np.float32))

    def local_update(self,round_number):
        # Eq. (3): per-class average of log (sum_all exp(cos(z_i,t_c)/tau)
        # / exp(cos(z_i,t_c)/tau)), with the original paper's batch denominator.
        # Gradient of alignment loss acts only on the personalized extractor.
        # Classification CE updates both extractor and classifier (Eq. 5).
        opt=tf.keras.optimizers.SGD(learning_rate=float(os.getenv('ALIGN_LR','0.01')),
                                    momentum=float(os.getenv('ALIGN_MOMENTUM','0.5')))
        feature_vars=self.feature_model.trainable_variables
        head=self.model.get_layer('y_out')
        head_vars=head.trainable_variables
        vars_all=list(self.model.trainable_variables)
        lam=self.lambda_end+(self.lambda_start-self.lambda_end)*np.exp(-3.0*(round_number-1)/max(1,self.rounds-1))
        indices=np.arange(len(self.data.y_train));epoch_loss=[];epoch_acc=[]
        for _ in range(self.local_epochs):
            self.rng.shuffle(indices)
            for ids in np.array_split(indices,max(1,(len(indices)+self.batch-1)//self.batch)):
                xb=tf.convert_to_tensor(self.data.X_train[ids],dtype=tf.float32)
                yb=tf.convert_to_tensor(self.data.y_train[ids],dtype=tf.int32)
                with tf.GradientTape() as tape:
                    z=self.feature_model(xb,training=True)
                    logits=head(z,training=True)
                    ce=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=yb,logits=logits))
                    zn=tf.math.l2_normalize(z,axis=1)
                    tn=tf.math.l2_normalize(self.targets,axis=1)
                    sim=tf.matmul(zn,tn,transpose_b=True)/self.temperature # [B,C]
                    # logsumexp over all examples for each class target (paper Eq. 3).
                    lse=tf.reduce_logsumexp(sim,axis=0,keepdims=True)
                    losses=tf.transpose(lse-sim)
                    class_means=[]
                    for c in range(10):
                        mask=tf.equal(yb,c)
                        count=tf.reduce_sum(tf.cast(mask,tf.float32))
                        class_means.append(tf.reduce_sum(tf.boolean_mask(losses[c],mask))/tf.maximum(count,1.0) if tf.reduce_any(mask) else tf.constant(0.,tf.float32))
                    align=tf.add_n(class_means)
                    loss=ce+lam*align
                grads=tape.gradient(loss,vars_all)
                opt.apply_gradients([(g,v) for g,v in zip(grads,vars_all) if g is not None])
                epoch_loss.append(float(ce.numpy()));epoch_acc.append(float(tf.reduce_mean(tf.cast(tf.equal(tf.argmax(logits,axis=1,output_type=tf.int32),yb),tf.float32)).numpy()))
        return {'loss':float(np.mean(epoch_loss)), 'accuracy':float(np.mean(epoch_acc)),'lambda':lam}

    def run(self):
        start=time.perf_counter()
        try:
            wait=time.perf_counter()
            while True:
                try:self.server_round,self.header=self.pull('server_reachability',0);break
                except grpc.RpcError:
                    if time.perf_counter()-wait>600:raise
                    time.sleep(2)
            if self.server_round!=0:raise RuntimeError('Server must start fresh at round 0')
            if self.header is None:raise RuntimeError('Missing initial global header/targets')
            self.set_header(self.header)
            for r in range(1,self.rounds+1):
                rt=time.perf_counter()
                srv,h=self.pull('round_start_sync',r)
                if srv!=self.server_round:raise RuntimeError(f'Server round mismatch {srv}!={self.server_round}')
                self.set_header(h)
                t=time.perf_counter();hist=self.local_update(r)
                tr=time.perf_counter()-t;self.training_time+=tr
                local=scores(self.data.y_val,self.probabilities(self.data.X_val))
                W,b=self.model.get_layer('y_out').get_weights()
                payload=pickle.dumps({'kind':'alignfed_classifier','W':W.astype(np.float32),'b':b.astype(np.float32)},protocol=pickle.HIGHEST_PROTOCOL)
                req=myproto_pb2.SharedUpdate(weights=payload,round=self.server_round,num_samples=len(self.data.y_train))
                if not self.rpc('send_update',req,r).ok:raise RuntimeError(f'Update rejected at round {r}')
                deadline=time.perf_counter()+self.barrier_timeout
                while True:
                    srv,newheader=self.pull('barrier_poll',r)
                    if srv==self.server_round+1:
                        if newheader is None:raise RuntimeError('Server advanced without header')
                        self.server_round=srv;self.header=newheader;break
                    if srv>self.server_round+1:raise RuntimeError('Skipped server round')
                    if time.perf_counter()>deadline:raise TimeoutError(f'Barrier timeout at round {r}')
                    time.sleep(1)
                self.set_header(self.header)
                global_metrics=scores(self.data.y_val,self.probabilities(self.data.X_val))
                elapsed=time.perf_counter()-rt;self.round_time+=elapsed
                training={'train_loss':hist['loss'],'train_accuracy':hist['accuracy'],'fit_val_loss':local['loss'],'fit_val_accuracy':local['accuracy']}
                for stage,m in [('LOCAL',local),('GLOBAL_CLASSIFIER',global_metrics)]:
                    self.log('round_metrics_all_seeds.csv',dict(round=r,server_round=srv,stage=stage,**training,validation_loss=m['loss'],validation_accuracy=m['accuracy'],macro_precision=m['macro_precision'],macro_recall=m['macro_recall'],macro_f1=m['macro_f1'],weighted_precision=m['weighted_precision'],weighted_recall=m['weighted_recall'],weighted_f1=m['weighted_f1'],local_training_time_sec=tr,mix_time_sec=0,round_total_time_sec=elapsed))
                self.log('personalization_all_seeds.csv',dict(round=r,local_macro_f1=local['macro_f1'],mixed_macro_f1=global_metrics['macro_f1'],delta_macro_f1=global_metrics['macro_f1']-local['macro_f1'],gate_margin='',switch_on='',selected_model='global_classifier',gamma_local_before='',gamma_global_before='',gamma_local_after='',gamma_global_after='',eps='',eta='',tau=self.temperature))
                self.done=r
                print(f'[{self.cid}] round {r}/{self.rounds} local F1={local["macro_f1"]:.5f} AlignFed F1={global_metrics["macro_f1"]:.5f} lambda={hist["lambda"]:.3f}',flush=True)
            duration=time.perf_counter()-start
            self.final_test(duration);self.manifest('completed','')
        except Exception:
            self.manifest('failed',traceback.format_exc());raise
        finally:self.stub_channel.close()
    def manifest(self,status,error):
        self.log('run_manifest.csv',dict(method='AlignFed',architecture=self.arch,dataset=str(self.mod.CSV_PATH),status=status,rounds_completed=self.done,start_timestamp=self.start,end_timestamp=stamp(),error_message=error[:2000]))
    def final_test(self,duration):
        m=scores(self.data.y_test,self.probabilities(self.data.X_test))
        _,_,_,supports=precision_recall_fscore_support(self.data.y_test,m['predictions'],labels=np.arange(10),average=None,zero_division=0)
        p,rec,f,_=precision_recall_fscore_support(self.data.y_test,m['predictions'],labels=np.arange(10),average=None,zero_division=0)
        for i,name in enumerate(CANON):self.log('per_class_all_seeds.csv',dict(class_id=i,class_name=name,support=int(supports[i]),precision=float(p[i]),recall=float(rec[i]),f1=float(f[i])))
        self.log('final_test_all_seeds.csv',dict(method='AlignFed',architecture=self.arch,dataset=str(self.mod.CSV_PATH),rounds=self.rounds,epochs_per_round=self.local_epochs,batch_size=self.batch,learning_rate=float(os.getenv('ALIGN_LR','0.01')),private_dim=int(self.mod.PRIVATE_DIM),shared_dim=8,num_classes=10,num_features=int(self.data.input_shape[0]),train_samples=len(self.data.y_train),val_samples=len(self.data.y_val),test_samples=len(self.data.y_test),total_parameters=self.model.count_params(),test_accuracy=m['accuracy'],test_macro_precision=m['macro_precision'],test_macro_recall=m['macro_recall'],test_macro_f1=m['macro_f1'],test_weighted_precision=m['weighted_precision'],test_weighted_recall=m['weighted_recall'],test_weighted_f1=m['weighted_f1'],test_loss=m['loss'],total_pftl_time_sec=duration,total_local_training_time_sec=self.training_time,total_round_time_sec=self.round_time,total_upload_bytes=self.up,total_download_bytes=self.down,total_communication_bytes=self.up+self.down,total_upload_messages=self.upmsg,total_download_messages=self.downmsg,final_gamma_local='',final_gamma_global='',accepted_rounds='',rejected_rounds=''))
        print(f'[{self.cid}] FINAL AlignFed macro F1={m["macro_f1"]:.6f}, accuracy={m["accuracy"]:.6f}, time={duration:.1f}s',flush=True)

if __name__=='__main__':
    Client(8).run()
