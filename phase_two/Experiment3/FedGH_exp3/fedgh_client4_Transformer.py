#!/usr/bin/env python3.10
"""FedGH Experiment 3 — complete Client 4 (Transformer).

Contains the original PFTL Experiment 3 architecture and data preprocessing,
plus FedGH local training, class-wise mean extraction, server-header sync,
validation/test metrics, communication tracking and six comparable CSV logs.
No imports from fedgh_client_common or external backbone files.
"""

# ========== CLIENT-SPECIFIC MODEL AND DATA =========
# FedGH Experiment 3 — isolated architecture and preprocessing from supplied PFTL client.
# This module contains ONLY the model builder and data loader; no PFTL network loop.
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
SEED = int(os.getenv('SEED','32'))
CLIENT_ID = 'client4'

LR = float(os.environ.get('LR', '0.001'))
PRIVATE_DIM = 8
SHARED_DIM = 8
EMBED_DIM = 32
NUM_HEADS = 4
KEY_DIM = 8
FF_DIM = 64
PRIVATE_DENSE = 32
TRANSFORMER_DROPOUT = 0.1
CSV_PATH = fp.dataset_path('client4')
LABEL_COL = 'Attack'
CLASS_NAMES = fp.CLASSES
CLASS_TO_ID = {name:i for i,name in enumerate(fp.CLASSES)}
TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.17647058823529413

class FeatureIdentityEmbedding(layers.Layer):
    """Learned identity embedding for each IDS feature."""

    def __init__(self, num_features, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_features = int(num_features)
        self.embed_dim = int(embed_dim)

    def build(self, input_shape):
        self.feature_embeddings = self.add_weight(name='feature_embeddings', shape=(1, self.num_features, self.embed_dim), initializer='glorot_uniform', trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.feature_embeddings

    def get_config(self):
        return dict(super().get_config(),num_features=self.num_features,embed_dim=self.embed_dim)

def transformer_block(x, embed_dim, num_heads, key_dim, ff_dim, dropout_rate):
    attention_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout_rate, name='private_multihead_attention')(x, x)
    attention_output = layers.Dropout(dropout_rate, name='private_attention_dropout')(attention_output)
    x = layers.Add(name='private_attention_residual')([x, attention_output])
    x = layers.LayerNormalization(epsilon=1e-06, name='private_attention_norm')(x)
    ff_output = layers.Dense(ff_dim, activation='relu', name='private_transformer_ff1')(x)
    ff_output = layers.Dropout(dropout_rate, name='private_transformer_ff_dropout')(ff_output)
    ff_output = layers.Dense(embed_dim, activation=None, name='private_transformer_ff2')(ff_output)
    x = layers.Add(name='private_ff_residual')([x, ff_output])
    x = layers.LayerNormalization(epsilon=1e-06, name='private_ff_norm')(x)
    return x

def build_transformer(input_shape, num_classes):
    inp = layers.Input(shape=input_shape, name='input')
    x = layers.Dense(EMBED_DIM, activation=None, name='private_feature_projection')(inp)
    x = FeatureIdentityEmbedding(num_features=input_shape[0], embed_dim=EMBED_DIM, name='private_feature_identity')(x)
    x = transformer_block(x=x, embed_dim=EMBED_DIM, num_heads=NUM_HEADS, key_dim=KEY_DIM, ff_dim=FF_DIM, dropout_rate=TRANSFORMER_DROPOUT)
    x = layers.GlobalAveragePooling1D(name='private_transformer_pool')(x)
    x = layers.Dense(PRIVATE_DENSE, activation='relu', name='private_transformer_dense')(x)
    x = layers.Dropout(0.25, name='private_transformer_dropout')(x)
    x = layers.Dense(PRIVATE_DIM, activation='relu', name='private_adapter')(x)
    x = layers.Dense(SHARED_DIM, activation='relu', name='shared_dense')(x)
    out = layers.Dense(num_classes, activation=None, name='y_out')(x)
    model = models.Model(inp, out, name=f'PFTL_{CLIENT_ID}_Transformer')
    model.compile(optimizer=optimizers.Adam(learning_rate=LR, clipnorm=1.0), loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')])
    return model

class DataLoader:

    def load_data(self):
        fp.load_client(self,CLIENT_ID,fp.output_dir('FedGH',CLIENT_ID))


# ========== FEDGH CLIENT RUNTIME AND LOGGING =========
#!/usr/bin/env python3.10
"""FedGH client, retaining each PFTL source's backbone, data split and local training.
Uploads one class-wise mean representation per observed class (not model weights).
Global header is learned on the server; final test uses the global header.
"""
import os, sys, time, csv, json, uuid, pickle, importlib.util, traceback, fcntl
from pathlib import Path
from datetime import datetime, timezone
import random
# Seed before importing TensorFlow for reproducible initializers and shuffling.
_INITIAL_SEED = int(os.environ.get('SEED', '32'))
os.environ['PYTHONHASHSEED'] = str(_INITIAL_SEED)
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
import numpy as np
import tensorflow as tf
random.seed(_INITIAL_SEED)
np.random.seed(_INITIAL_SEED)
tf.keras.utils.set_random_seed(_INITIAL_SEED)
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
        if num != 4: raise ValueError('This file implements client4 only')
        self.num=num;self.cid='client4';self.arch='Transformer'
        self.seed=int(os.getenv('SEED',str(SEEDS[int(os.getenv('SEED_INDEX','0'))])))
        if self.seed not in SEEDS:raise ValueError(f'Invalid seed {self.seed}')
        self.rounds=int(os.getenv('NUM_ROUNDS','50'))
        self.out=Path(os.getenv('OUT_DIR',str(ROOT/'results'/self.cid)))
        self.out.mkdir(parents=True,exist_ok=True)
        self.runid=f'{self.cid}_seed{self.seed}_{uuid.uuid4().hex[:12]}'
        self.start=stamp();self.done=0
        self.up=0;self.down=0;self.upmsg=0;self.downmsg=0
        self._counted_header_rounds=set()
        self.training_time=0.;self.round_time=0.
        # Import original backbone script without calling its federated client constructor.
        # OUT_DIR is overridden so no PFTL results files are written.
        os.environ['OUT_DIR']=str(self.out)
        mod=sys.modules[__name__]
        cls=DataLoader
        data=cls()
        data.load_data()
        self.data=data;self.mod=mod
        # Client2 originally maps labels alphabetically in uppercase. Convert IDs
        # into the canonical 10-class order used by the global header.
        source_names=getattr(data,'class_names',None)
        if source_names is None:
            source_names=mod.CLASS_NAMES
        if source_names is None:raise ValueError('Cannot determine label mapping')
        lookup={str(x).strip().lower():i for i,x in enumerate(CANON)}
        if len(source_names)!=10 or set(str(x).strip().lower() for x in source_names)!=set(lookup):
            raise ValueError(f'{self.cid} labels incompatible with canonical header: {source_names}')
        remap=np.array([lookup[str(x).strip().lower()] for x in source_names],dtype=np.int32)
        data.y_train=remap[data.y_train];data.y_val=remap[data.y_val];data.y_test=remap[data.y_test]
        # Preserve per-class balanced weights, but adjust IDs to canonical mapping.
        data.class_weight={int(remap[int(k)]):v for k,v in data.class_weight.items()}
        data.num_classes=10
        build=build_transformer
        self.model=build(data.input_shape,10)
        if self.model.get_layer('shared_dense').output.shape[-1] != 8:
            raise ValueError('Expected an 8-dimensional shared interface')
        self.feature_model=tf.keras.Model(self.model.input,self.model.get_layer('shared_dense').output)
        self.stub_channel=grpc.insecure_channel(os.getenv('SERVER_ADDRESS','localhost:50051'),options=[('grpc.max_send_message_length',50*1024*1024),('grpc.max_receive_message_length',50*1024*1024)])
        self.stub=myproto_pb2_grpc.AggregatorStub(self.stub_channel)
        self.server_round=0;self.header=None
        self.classifier=self.model.get_layer('y_out')
        if tuple(self.classifier.get_weights()[0].shape)!=(8,10):
            raise ValueError(f'{self.cid}: classifier must be Dense(8,10)')
        self.local_epochs=int(os.getenv('EPOCHS_PER_ROUND','1'))
        self.batch=int(os.getenv('BATCH_SIZE','128'))
        self.rpc_timeout=float(os.getenv('RPC_TIMEOUT_SEC','120'))
        self.barrier_timeout=float(os.getenv('BARRIER_TIMEOUT_SEC','900'))
        self.check_dataset()
    def check_dataset(self):
        print(f'[{self.cid}] {self.arch} train={len(self.data.y_train)} val={len(self.data.y_val)} test={len(self.data.y_test)} seed={self.seed}',flush=True)
    def log(self,name,row):append(self.out/name,dict(run_id=self.runid,seed=self.seed,client_id=self.cid,timestamp=stamp(),**row))
    def rpc(self,op,req,round_id,attempt=1):
        t=time.perf_counter();response=None;ok=False
        try:
            if op=='send_update':response=self.stub.SendSharedUpdate(req,metadata=[('client_id',self.cid)],timeout=self.rpc_timeout);ok=bool(response.ok)
            else:response=self.stub.GetSharedWeights(req,metadata=[('client_id',self.cid)],timeout=self.rpc_timeout);ok=True
            return response
        finally:
            duration=time.perf_counter()-t
            # Count application model payloads, not protobuf envelopes or control traffic.
            # A failed RPC is not counted as a delivered update.
            up = len(req.weights) if op == 'send_update' and ok else 0
            down = 0
            if op != 'send_update' and response is not None and response.weights:
                header_round = int(response.round)
                if header_round not in self._counted_header_rounds:
                    header = pickle.loads(response.weights)
                    if isinstance(header, dict) and header.get('kind') == 'fedgh_header':
                        down = len(response.weights)
                        self._counted_header_rounds.add(header_round)
            self.up += up;self.down += down
            self.upmsg += int(up > 0);self.downmsg += int(down > 0)
            self.log('communication_all_seeds.csv',dict(round=round_id,operation=op,attempt=attempt,request_bytes=up,response_bytes=down,upload_bytes=up,download_bytes=down,total_bytes=up+down,duration_sec=duration,server_round=self.server_round,success=int(ok)))
    def pull(self,op,r):
        response=self.rpc(op,myproto_pb2.EmptyRequest(),r)
        h=pickle.loads(response.weights) if response.weights else None
        if h is not None:
            if h.get('kind')!='fedgh_header' or np.asarray(h['W']).shape!=(8,10) or np.asarray(h['b']).shape!=(10,):raise ValueError('Invalid global header')
        return int(response.round),h
    def probabilities(self,X,header=None):
        if header is None:return tf.nn.softmax(self.model.predict(X,batch_size=1024,verbose=0),axis=1).numpy()
        feats=self.feature_model.predict(X,batch_size=1024,verbose=0)
        return softmax(feats@header['W']+header['b'])
    def class_mean_features(self):
        """Original FedGH: one client-level mean representation for each present class.

        Streaming batches avoid retaining all feature vectors in memory. Each
        class mean is computed across the full local training split.
        """
        totals=np.zeros((10,8),dtype=np.float64)
        counts=np.zeros(10,dtype=np.int64)
        for start in range(0,len(self.data.y_train),self.batch):
            end=min(start+self.batch,len(self.data.y_train))
            features=np.asarray(self.feature_model.predict(
                self.data.X_train[start:end],batch_size=self.batch,verbose=0),dtype=np.float64)
            labels=np.asarray(self.data.y_train[start:end],dtype=np.int64)
            np.add.at(totals,labels,features)
            np.add.at(counts,labels,1)
        observed=np.flatnonzero(counts)
        if not len(observed):raise RuntimeError('No local training labels')
        means=(totals[observed]/counts[observed,None]).astype(np.float32)
        return means,observed.astype(np.int32),counts[observed]
    def install_global_header(self,header):
        """Official FedGH: use the downloaded global predictor for local training."""
        self.classifier.set_weights([np.asarray(header['W'],dtype=np.float32),
                                     np.asarray(header['b'],dtype=np.float32)])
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
            for r in range(1,self.rounds+1):
                rt=time.perf_counter()
                srv,h=self.pull('round_start_sync',r)
                if srv!=self.server_round:raise RuntimeError(f'Server round mismatch {srv}!={self.server_round}')
                if r>1 and h is not None:self.header=h
                # At each round after the first, initialize local classifier from
                # the previous global header, matching official FedGH.py.
                if r>1:
                    if h is None:raise RuntimeError('Missing global header at round start')
                    self.install_global_header(h)
                # Train local backbone and current classifier end-to-end.
                t=time.perf_counter()
                hist=self.model.fit(self.data.X_train,self.data.y_train,validation_data=(self.data.X_val,self.data.y_val),epochs=self.local_epochs,batch_size=self.batch,class_weight=self.data.class_weight,verbose=1)
                tr=time.perf_counter()-t;self.training_time+=tr
                local=scores(self.data.y_val,self.probabilities(self.data.X_val))
                t=time.perf_counter();x,y,counts=self.class_mean_features();feat_time=time.perf_counter()-t
                payload=pickle.dumps({'kind':'fedgh_class_means','features':x,'labels':y,'counts':counts},protocol=pickle.HIGHEST_PROTOCOL)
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
                global_metrics=scores(self.data.y_val,self.probabilities(self.data.X_val,self.header))
                elapsed=time.perf_counter()-rt;self.round_time+=elapsed
                training={'train_loss':float(hist.history['loss'][-1]),'train_accuracy':float(hist.history['accuracy'][-1]),'fit_val_loss':float(hist.history['val_loss'][-1]),'fit_val_accuracy':float(hist.history['val_accuracy'][-1])}
                for stage,m in [('LOCAL',local),('GLOBAL_HEADER',global_metrics)]:
                    self.log('round_metrics_all_seeds.csv',dict(round=r,server_round=srv,stage=stage,**training,validation_loss=m['loss'],validation_accuracy=m['accuracy'],macro_precision=m['macro_precision'],macro_recall=m['macro_recall'],macro_f1=m['macro_f1'],weighted_precision=m['weighted_precision'],weighted_recall=m['weighted_recall'],weighted_f1=m['weighted_f1'],local_training_time_sec=tr,mix_time_sec=feat_time,round_total_time_sec=elapsed))
                self.log('personalization_all_seeds.csv',dict(round=r,local_macro_f1=local['macro_f1'],mixed_macro_f1=global_metrics['macro_f1'],delta_macro_f1=global_metrics['macro_f1']-local['macro_f1'],gate_margin='',switch_on='',selected_model='global_header',gamma_local_before='',gamma_global_before='',gamma_local_after='',gamma_global_after='',eps='',eta='',tau=''))
                self.done=r
                print(f'[{self.cid}] round {r}/{self.rounds} local F1={local["macro_f1"]:.5f} FedGH F1={global_metrics["macro_f1"]:.5f} time={elapsed:.1f}s',flush=True)
            duration=time.perf_counter()-start
            self.final_test(duration)
            self.manifest('completed','')
        except Exception:
            self.manifest('failed',traceback.format_exc());raise
        finally:self.stub_channel.close()
    def manifest(self,status,error):
        self.log('run_manifest.csv',dict(method='FedGH',architecture=self.arch,dataset=str(self.mod.CSV_PATH),status=status,rounds_completed=self.done,start_timestamp=self.start,end_timestamp=stamp(),error_message=error[:2000]))
    def final_test(self,duration):
        m=scores(self.data.y_test,self.probabilities(self.data.X_test,self.header))
        _,_,_,supports=precision_recall_fscore_support(self.data.y_test,m['predictions'],labels=np.arange(10),average=None,zero_division=0)
        p,rec,f,_=precision_recall_fscore_support(self.data.y_test,m['predictions'],labels=np.arange(10),average=None,zero_division=0)
        for i,name in enumerate(CANON):self.log('per_class_all_seeds.csv',dict(class_id=i,class_name=name,support=int(supports[i]),precision=float(p[i]),recall=float(rec[i]),f1=float(f[i])))
        self.log('final_test_all_seeds.csv',dict(method='FedGH',architecture=self.arch,dataset=str(self.mod.CSV_PATH),rounds=self.rounds,epochs_per_round=self.local_epochs,batch_size=self.batch,learning_rate=float(self.mod.LR),private_dim=int(self.mod.PRIVATE_DIM),shared_dim=8,num_classes=10,num_features=int(self.data.input_shape[0]),train_samples=len(self.data.y_train),val_samples=len(self.data.y_val),test_samples=len(self.data.y_test),total_parameters=self.model.count_params(),test_accuracy=m['accuracy'],test_macro_precision=m['macro_precision'],test_macro_recall=m['macro_recall'],test_macro_f1=m['macro_f1'],test_weighted_precision=m['weighted_precision'],test_weighted_recall=m['weighted_recall'],test_weighted_f1=m['weighted_f1'],test_loss=m['loss'],total_pftl_time_sec="",total_fedgh_time_sec=duration,total_local_training_time_sec=self.training_time,total_round_time_sec=self.round_time,total_upload_bytes=self.up,total_download_bytes=self.down,total_communication_bytes=self.up+self.down,total_upload_messages=self.upmsg,total_download_messages=self.downmsg,final_gamma_local='',final_gamma_global='',accepted_rounds='',rejected_rounds=''))
        print(f'[{self.cid}] FINAL FedGH macro F1={m["macro_f1"]:.6f}, accuracy={m["accuracy"]:.6f}, time={duration:.1f}s',flush=True)

def main():
    Client(4).run()

if __name__ == '__main__':
    main()
