#!/usr/bin/env python3
"""Experiment 1 FedGH, TensorFlow CNNs matching the six original PFTL client extractors.
Single-process simulation. Fine-grained semantic mapping; no raw examples transmitted.
"""
import argparse, csv, json, os, random, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fixed_protocol as fp
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

DATASETS = {1:'D1_CIC-ToN-IoT_FedProto_mapped.csv',2:'D2_CIC-IoT-2023_FedProto_mapped.csv',3:'D3_UNSW-NB15_FedProto_mapped.csv',4:'D4_CIC-IDS-2017_FedProto_mapped.csv',5:'D5_CIC-BCCC-NRC-2024_FedProto_mapped.csv',6:'D6_CIC-IoT-IDAD-2024_FedProto_mapped.csv'}
# Exact extractor architecture variants inspected from the uploaded PFTL Experiment 1 code.
ARCH = {1:(128,True),2:(64,True),3:(None,False),4:(128,True),5:(128,True),6:(128,True)}
BATCH = {1:1024,2:1024,3:512,4:2048,5:256,6:256}

def append_csv(path, row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    exists=path.exists() and path.stat().st_size>0
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if not exists:w.writeheader()
        w.writerow(row)

def build_extractor(tf, idx, features, dim):
    from tensorflow.keras import layers
    third,drop=ARCH[idx]
    inp=layers.Input(shape=(features,1),name=f'client{idx}_input')
    x=layers.Conv1D(64,3,padding='valid',activation='relu')(inp)
    x=layers.BatchNormalization()(x);x=layers.MaxPooling1D(2)(x)
    if drop:x=layers.Dropout(.25)(x)
    x=layers.Conv1D(128,3,padding='valid',activation='relu')(x)
    x=layers.BatchNormalization()(x);x=layers.MaxPooling1D(2)(x)
    if drop:x=layers.Dropout(.25)(x)
    if third is not None:
        x=layers.Conv1D(third,3,padding='valid',activation='relu')(x)
        x=layers.BatchNormalization()(x)
    x=layers.GlobalAveragePooling1D()(x)
    x=layers.Dense(16,activation='relu',name='private_dense')(x)
    x=layers.Dense(dim,activation='relu',name='shared_dense')(x)
    return tf.keras.Model(inp,x,name=f'fedgh_client{idx}_pftl_cnn_extractor')

def metric_row(y,p,labels):
    pr,re,f,s=precision_recall_fscore_support(y,p,labels=labels,zero_division=0)
    wp,wr,wf,_=precision_recall_fscore_support(y,p,average='weighted',zero_division=0)
    return dict(accuracy=float(accuracy_score(y,p)),macro_precision=float(pr.mean()),macro_recall=float(re.mean()),macro_f1=float(f.mean()),weighted_precision=float(wp),weighted_recall=float(wr),weighted_f1=float(wf)),(pr,re,f,s)

def load_client_data(idx,path,mapping,args):
    """The real data path, independently testable without GPU/model construction."""
    lookup={int(k):int(v['global_id']) for k,v in mapping['local_to_global'].items()}
    allowed=sorted(set(lookup.values()))
    client_id=f"client{idx}"
    out_dir=Path(args.output_dir)/f"seed_{args.seed}"/client_id
    df=fp.read_frame(client_id,path,out_dir)
    local=df.local_label_id.to_numpy(dtype=np.int64)
    if set(local)!=set(lookup):raise ValueError(f"{path}: label mapping mismatch")
    if len(allowed)!=len(lookup) or min(allowed)<0 or max(allowed)>=args.num_global_classes:
        raise ValueError("Invalid global class mapping")
    y=np.asarray([lookup[int(v)] for v in local],dtype=np.int64)
    X=fp.features(df).to_numpy(dtype=np.float32)
    tr,va,te,co=fp._cache[client_id][2]
    scaler=StandardScaler().fit(X[tr])
    X=scaler.transform(X).astype(np.float32)
    splits={k:(X[ids,:,None],y[ids]) for k,ids in [('train',tr),('val',va),('test',te)]}
    from sklearn.utils.class_weight import compute_class_weight
    classes=np.unique(y[tr])
    weights=compute_class_weight(class_weight="balanced",classes=classes,y=y[tr])
    cw=np.zeros(args.num_global_classes,dtype=np.float32)
    cw[classes]=weights
    return out_dir,splits,te,te[co],cw,X.shape[1]

class BaseFedGHClient:
    def __init__(self,idx,path,mapping,args,tf):
        self.idx=idx;self.args=args;self.tf=tf
        self.lookup={int(k):int(v['global_id']) for k,v in mapping['local_to_global'].items()}
        self.allowed=sorted(set(self.lookup.values()))
        self.out_dir,self.splits,self.test_indices,self.common_indices,cw,feature_count=load_client_data(idx,path,mapping,args)
        self.class_weights=tf.constant(cw)
        self.extractor=build_extractor(tf,idx,feature_count,args.embedding_dim)
        self.header=tf.keras.layers.Dense(args.num_global_classes,name='global_header')
        self.header(tf.zeros((1,args.embedding_dim)))
        self.optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr,clipnorm=1.0)
        self.allowed_mask=tf.constant(np.isin(np.arange(args.num_global_classes),self.allowed))
        self.batch=BATCH[idx] if args.batch_size is None else args.batch_size
        self.train_step=tf.function(self._train_step, reduce_retracing=True)
    def logits(self,x,training=False):
        z=self.extractor(x,training=training)
        logits=self.header(z,training=training)
        return self.tf.where(self.allowed_mask[None,:],logits,self.tf.constant(-1e9,dtype=logits.dtype))
    def _train_step(self,bx,by):
        tf=self.tf
        with tf.GradientTape() as tape:
            logits=self.logits(bx,training=True)
            loss=tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(by,logits,from_logits=True)*tf.gather(self.class_weights,by))
        variables=self.extractor.trainable_variables+self.header.trainable_variables
        self.optimizer.apply_gradients(zip(tape.gradient(loss,variables),variables))
        return loss
    def local_train(self):
        tf=self.tf; X,y=self.splits['train']; loss_total=0.;n=0
        ds=tf.data.Dataset.from_tensor_slices((X,y)).shuffle(min(len(y),10000),seed=self.args.seed).batch(self.batch)
        opts=tf.data.Options(); opts.threading.private_threadpool_size=2
        ds=ds.with_options(opts).prefetch(1)
        for _ in range(self.args.local_epochs):
            for bx,by in ds:
                loss=self.train_step(bx,by)
                loss_total+=float(loss.numpy())*len(by);n+=len(by)
        return loss_total/max(n,1)
    def prototypes(self):
        X,y=self.splits['train']; sums={};counts={}
        for start in range(0,len(y),self.batch):
            z=self.extractor(X[start:start+self.batch],training=False).numpy()
            lab=y[start:start+self.batch]
            for c in np.unique(lab):
                c=int(c);chunk=z[lab==c]
                sums[c]=sums.get(c,np.zeros(z.shape[1],dtype=np.float64))+chunk.sum(axis=0,dtype=np.float64)
                counts[c]=counts.get(c,0)+len(chunk)
        return [(k,(sums[k]/counts[k]).astype(np.float32),counts[k]) for k in sorted(counts)]
    def evaluate(self,split):
        tf=self.tf;X,y=self.splits[split];pred=[];loss_sum=0
        for start in range(0,len(y),self.batch):
            bx=X[start:start+self.batch];by=y[start:start+self.batch]
            logits=self.logits(bx,training=False)
            loss=tf.reduce_sum(tf.keras.losses.sparse_categorical_crossentropy(by,logits,from_logits=True))
            loss_sum+=float(loss.numpy());pred.extend(tf.argmax(logits,axis=1).numpy().tolist())
        p=np.asarray(pred,dtype=np.int64);m,cls=metric_row(y,p,self.allowed)
        return dict(loss=loss_sum/max(len(y),1),**m),(y,p,*cls)

