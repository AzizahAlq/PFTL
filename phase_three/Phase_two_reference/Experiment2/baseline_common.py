"""Aligned-label FedGH and AlignFed adaptations of the Experiment 1 implementations.
One-process synchronous simulation: only declared messages reach the server logic.
Communication counts are logical float32 tensor bytes, not measured gRPC traffic.
"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH","true")
os.environ.setdefault("TF_DETERMINISTIC_OPS","1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import fixed_protocol as fp
L=tf.keras.layers

def metrics(y,p):
    a,b,c,_=precision_recall_fscore_support(y,p,labels=np.arange(10),average="macro",zero_division=0)
    d,e,f,_=precision_recall_fscore_support(y,p,labels=np.arange(10),average="weighted",zero_division=0)
    return dict(accuracy=accuracy_score(y,p),macro_precision=a,macro_recall=b,macro_f1=c,weighted_precision=d,weighted_recall=e,weighted_f1=f)

def append(path,row):
    pd.DataFrame([row]).to_csv(path,mode="a",header=not path.exists(),index=False)

def generate_targets(seed):
    rng=np.random.default_rng(seed)
    with tf.device("/CPU:0"):
        v=tf.Variable(rng.normal(size=(10,8)).astype(np.float32))
        opt=tf.keras.optimizers.Adam(.03)
        for _ in range(300):
            with tf.GradientTape() as tape:
                z=tf.math.l2_normalize(v,axis=1)
                loss=tf.reduce_mean(tf.reduce_logsumexp(tf.matmul(z,z,transpose_b=True)/.1,axis=1))
            opt.apply_gradients([(tape.gradient(loss,v),v)])
        return tf.math.l2_normalize(v,axis=1).numpy()

class Client:
    def __init__(self,idx,seed,out,method,targets):
        self.idx=idx; self.id=f"client{idx}"; self.seed=seed; self.out=out/self.id
        self.method=method; self.targets=tf.convert_to_tensor(targets,dtype=tf.float32) if targets is not None else None
        self.out.mkdir(exist_ok=False)
        self.x,self.v,self.t,self.y,self.vy,self.ty,self.scaler,cw=fp.load_data(self.id,self.out)
        self.cw=tf.constant([cw[j] for j in range(10)],tf.float32)
        # Same model-init seed as scripts launched in separate processes.
        tf.keras.utils.set_random_seed(seed)
        inputs=L.Input(shape=self.x.shape[1:])
        z=inputs
        for j,width in enumerate(fp.FILTERS[idx-1],1):
            z=L.Conv1D(width,3,padding="valid",activation="relu",name=f"private_conv{j}")(z)
            z=L.BatchNormalization(name=f"private_bn{j}")(z)
            if j==1:
                z=L.MaxPooling1D(2)(z);z=L.Dropout(.25)(z)
        z=L.GlobalAveragePooling1D()(z)
        z=L.Dense(8,activation="relu",name="private_dense")(z)
        z=L.Dense(8,activation="relu",name="embedding")(z)
        self.encoder=tf.keras.Model(inputs,z)
        self.head=L.Dense(10,name="shared_classifier")
        self.head(tf.zeros((1,8)))
        self.opt=tf.keras.optimizers.Adam(.001,clipnorm=1.)
        self.loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True,reduction="none")
        self.variables=self.encoder.trainable_variables+self.head.trainable_variables
        self.opt.build(self.variables)
        self.step=tf.function(self._step,reduce_retracing=True)
    def _step(self,x,y):
        with tf.GradientTape() as tape:
            z=self.encoder(x,training=True); logits=self.head(z)
            ce=tf.reduce_mean(self.loss(y,logits)*tf.gather(self.cw,y))
            loss=ce
            if self.method=="AlignFed":
                loss+=tf.reduce_mean(tf.reduce_sum(tf.square(z-tf.gather(self.targets,y)),axis=1))
        g=tape.gradient(loss,self.variables)
        self.opt.apply_gradients(zip(g,self.variables))
        return loss
    def local_train(self,rnd):
        rng=np.random.default_rng(self.seed+rnd)
        indices=rng.permutation(len(self.y)); total=0.
        for start in range(0,len(indices),128):
            ix=indices[start:start+128]
            loss=float(self.step(tf.convert_to_tensor(self.x[ix]),tf.convert_to_tensor(self.y[ix])).numpy())
            if not np.isfinite(loss): raise FloatingPointError(f"{self.id}: nonfinite loss")
            total+=loss*len(ix)
        return total/len(indices)
    def embeddings(self,x):
        return np.concatenate([self.encoder(x[i:i+1024],training=False).numpy() for i in range(0,len(x),1024)])
    def prototypes(self):
        z=self.embeddings(self.x)
        return np.stack([z[self.y==c].mean(axis=0) for c in range(10)]).astype(np.float32)
    def predict(self,x):
        return np.argmax(self.head(self.embeddings(x)).numpy(),axis=1)
    def finalize(self,rounds):
        p=self.predict(self.t); row=dict(seed=self.seed,client_id=self.id,rounds=rounds,**metrics(self.ty,p))
        pd.DataFrame([row]).to_csv(self.out/f"{self.id}_final_test_results.csv",index=False)
        pd.DataFrame(classification_report(self.ty,p,labels=np.arange(10),target_names=fp.CLASSES,output_dict=True,zero_division=0)).T.to_csv(self.out/"classification_report.csv")
        pd.DataFrame(confusion_matrix(self.ty,p,labels=np.arange(10)),index=fp.CLASSES,columns=fp.CLASSES).to_csv(self.out/"confusion_matrix.csv")
        self.encoder.save(self.out/"private_encoder.keras")
        np.savez(self.out/"classifier.npz",*self.head.get_weights())

def run(method):
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,required=True);ap.add_argument("--rounds",type=int,default=40);ap.add_argument("--output-dir",type=Path,required=True);a=ap.parse_args()
    if a.seed not in fp.SEEDS or a.rounds<1:ap.error("invalid seed or rounds")
    tf.config.threading.set_intra_op_parallelism_threads(1);tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(a.seed)
    out=a.output_dir.resolve()
    if (out/"COMPLETE").exists():raise FileExistsError(out)
    targets=generate_targets(a.seed) if method=="AlignFed" else None
    if targets is not None: np.save(out/"global_alignment_targets.npy",targets)
    with tf.device("/CPU:0"):
        tf.keras.utils.set_random_seed(a.seed)
        header=L.Dense(10);header(tf.zeros((1,8)))
        opt=tf.keras.optimizers.Adam(.001);opt.build(header.trainable_variables)
    clients=[Client(i,a.seed,out,method,targets) for i in range(1,10)]
    for c in clients:c.head.set_weights(header.get_weights())
    for rnd in range(1,a.rounds+1):
        st=time.monotonic(); payloads=[]; weights=[]; losses=[]
        for c in clients:
            loss=c.local_train(rnd);losses.append(loss)
            payload=(c.prototypes() if method=="FedGH" else c.head.get_weights())
            payloads.append(payload);weights.append(len(c.y))
            upload=payload.nbytes if method=="FedGH" else sum(w.nbytes for w in payload)
            down=sum(w.nbytes for w in header.get_weights())*(2 if rnd==1 else 1)
            if rnd==1 and targets is not None:down+=targets.nbytes
            append(out/"communication.csv",dict(seed=a.seed,round=rnd,client_id=c.id,upload_tensor_bytes=upload,download_tensor_bytes=down))
        with tf.device("/CPU:0"):
            if method=="FedGH":
                # Equal weighting of each client-class mean, as in Exp1.
                z=tf.convert_to_tensor(np.concatenate(payloads),tf.float32)
                y=tf.convert_to_tensor(np.tile(np.arange(10,dtype=np.int32),9))
                for _ in range(5):
                    with tf.GradientTape() as tape:
                        loss=tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y,header(z),from_logits=True))
                    opt.apply_gradients(zip(tape.gradient(loss,header.trainable_variables),header.trainable_variables))
            else:
                header.set_weights([np.average(np.stack(parts),axis=0,weights=weights).astype(np.float32) for parts in zip(*payloads)])
        for c,loss in zip(clients,losses):
            c.head.set_weights(header.get_weights())
            append(c.out/"round_metrics.csv",dict(seed=a.seed,round=rnd,train_loss=loss,**metrics(c.vy,c.predict(c.v))))
        append(out/"server_rounds.csv",dict(seed=a.seed,round=rnd,seconds=time.monotonic()-st,clients=9))
        print(method,a.seed,"round",rnd,"/",a.rounds,flush=True)
    for c in clients:c.finalize(a.rounds)
    np.savez(out/"global_classifier.npz",*header.get_weights())
    (out/"COMPLETE").write_text("all nine clients completed\n")
