#!/usr/bin/env python3
"""Independent FedProto CNN client; gRPC prototype exchange and strict nine-client barrier."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import grpc
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import random
CLASSES = ['BENIGN', 'DoS Hulk', 'DDoS', 'PortScan', 'DoS GoldenEye', 'FTP-Patator', 'DoS slowloris', 'DoS Slowhttptest']
DATA_DIR = Path(os.getenv("DATA_DIR","/nfs/aalqahtani/PFTL/datasets/phase_three_datasets"))
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)
def cnn(n_features,n_classes,method):
    L=tf.keras.layers
    inp=L.Input(shape=(n_features,1))
    x=L.Conv1D(32,3,activation="relu",name="private_conv1")(inp)
    x=L.BatchNormalization(name="private_bn1")(x)
    x=L.MaxPooling1D(2,name="private_pool1")(x)
    x=L.Dropout(.25,name="private_dropout1")(x)
    x=L.Conv1D(64,3,activation="relu",name="private_conv2")(x)
    x=L.BatchNormalization(name="private_bn2")(x)
    x=L.GlobalAveragePooling1D(name="private_global_average_pool")(x)
    x=L.Dense(8,activation="relu",name="private_adapter")(x)
    x=L.Dense(8,activation="relu",name="representation")(x)
    out=L.Dense(n_classes,name="y_out")(x)
    model=tf.keras.Model(inp,out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3,clipnorm=1.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),metrics=["accuracy"])
    return model
def eval_model(model,X,y):
    pred=np.argmax(model.predict(X,batch_size=1024,verbose=0),axis=1)
    p,r,f,_=precision_recall_fscore_support(y,pred,average="macro",zero_division=0)
    cm=confusion_matrix(y,pred,labels=np.arange(len(CLASSES)))
    fpr=(cm[0].sum()-cm[0,0])/cm[0].sum() if cm[0].sum() else float("nan")
    return dict(accuracy=float(accuracy_score(y,pred)),macro_precision=float(p),macro_recall=float(r),macro_f1=float(f),fpr_benign_as_attack=float(fpr)),cm

from privacy_property import apply_privacy_property

CID=int(os.environ["CLIENT_ID"].replace("client",""))
SEED=int(os.getenv("SEED","64"))
SPLIT_SEED=int(os.getenv("SPLIT_SEED","42"))
ROUNDS=int(os.getenv("NUM_ROUNDS","30"))
PORT=int(os.getenv("PORT","50054"))
OUT=Path(os.environ["OUT_DIR"])
OUT.mkdir(parents=True,exist_ok=True)
ROOT=Path(__file__).resolve().parent

def load_data():
    path=DATA_DIR/f"cic2017_client{CID:02d}.csv"
    df=pd.read_csv(path,low_memory=False)
    df.columns=df.columns.astype(str).str.replace("\ufeff","",regex=False).str.strip()
    labels=(df["Attack"].astype(str).str.replace("\ufeff","",regex=False)
            .str.replace("�","-",regex=False).str.replace(r"\s+"," ",regex=True).str.strip())
    unknown=set(labels.unique())-set(CLASSES)
    if unknown: raise ValueError(f"Unknown labels {unknown}")
    y=labels.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int32)
    excluded={"Attack","source_row_id","Label","binary_label","local_label_id","semantic_label","original_label"}
    features=df.drop(columns=list(excluded & set(df.columns))).select_dtypes(include=[np.number])
    X=features.replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(dtype=np.float32)
    ids=np.arange(len(y))
    tr,te=train_test_split(ids,test_size=.15,random_state=SPLIT_SEED,stratify=y)
    tr,va=train_test_split(tr,test_size=.15/.85,random_state=SPLIT_SEED,stratify=y[tr])
    xtr,ytr=X[tr],y[tr]
    if os.getenv("PIA_ENABLED","0")=="1" and CID==int(os.getenv("TARGET_CLIENT","1")):
        xtr,ytr=apply_privacy_property(xtr,ytr,client_id=f"client{CID}",
          seed=SEED,run_group=os.environ["RUN_GROUP"],
          property_value=int(os.environ["PROPERTY_VALUE"]),out_dir=OUT,
          sample_size=int(os.getenv("SAMPLE_SIZE","2000")),injection_label=CLASSES.index("DDoS"))
    scaler=StandardScaler().fit(xtr)
    audit={"client":CID,"seed":SEED,"split_seed":SPLIT_SEED,
           "dataset":str(path),"feature_names":features.columns.tolist(),
           "n_train":len(ytr),"n_val":len(va),"n_test":len(te)}
    (OUT/"split_audit.json").write_text(json.dumps(audit,indent=2))
    return (scaler.transform(xtr).astype(np.float32)[...,None],ytr,
            scaler.transform(X[va]).astype(np.float32)[...,None],y[va],
            scaler.transform(X[te]).astype(np.float32)[...,None],y[te])

def rpc(channel,name):
    return channel.unary_unary("/FedProtoAggregator/"+name,
      request_serializer=lambda obj:json.dumps(obj,allow_nan=False).encode(),
      response_deserializer=lambda b:json.loads(b.decode()))

def main():
    seed_everything(SEED)
    X,y,Xv,yv,Xt,yt=load_data()
    model=cnn(X.shape[1],len(CLASSES),"fedproto")
    rep=tf.keras.Model(model.input,model.get_layer("representation").output)
    channel=grpc.insecure_channel(f"127.0.0.1:{PORT}")
    grpc.channel_ready_future(channel).result(timeout=90)
    submit=rpc(channel,"Submit");get=rpc(channel,"Get")
    rows=[]
    proto_lambda=float(os.getenv("PROTO_LAMBDA","0.01"))
    proto_batch=int(os.getenv("PROTO_BATCH","512"))
    for rnd in range(1,ROUNDS+1):
        t=time.monotonic()
        hist=model.fit(X,y,epochs=1,batch_size=int(os.getenv("BATCH_SIZE","128")),
                       validation_data=(Xv,yv),verbose=0)
        emb=rep.predict(X,batch_size=1024,verbose=0)
        local={}
        for c in np.unique(y):
            mask=y==c
            local[str(int(c))]={"vector":emb[mask].mean(axis=0).astype(np.float32).tolist(),
                                "count":int(mask.sum())}
        ack=submit({"round":rnd,"client":CID,"prototypes":local},timeout=90)
        if not ack.get("ok"):raise RuntimeError(f"Server rejected client{CID} round{rnd}")
        deadline=time.monotonic()+3600
        while True:
            response=get({"round":rnd,"rule":os.getenv("AGGREGATOR","mean")},timeout=90)
            if response.get("ready"):break
            if time.monotonic()>deadline:raise TimeoutError(f"Round {rnd} barrier")
            time.sleep(1)
        global_proto={int(k):np.asarray(v,dtype=np.float32)
                      for k,v in response["global_prototypes"].items()}
        subset=np.flatnonzero(np.isin(y,list(global_proto)))
        if len(subset):
            rng=np.random.default_rng(SEED*1000+rnd)
            if len(subset)>proto_batch:
                subset=rng.choice(subset,proto_batch,replace=False)
            target=np.stack([global_proto[int(c)] for c in y[subset]]).astype(np.float32)
            with tf.GradientTape() as tape:
                prediction=rep(X[subset],training=True)
                loss=proto_lambda*tf.reduce_mean(tf.square(prediction-target))
            grads=tape.gradient(loss,rep.trainable_variables)
            model.optimizer.apply_gradients([(g,v) for g,v in zip(grads,rep.trainable_variables) if g is not None])
        rows.append(dict(round=rnd,train_loss=float(hist.history["loss"][-1]),
             val_loss=float(hist.history["val_loss"][-1]),round_time_sec=time.monotonic()-t))
        print(f"client{CID} FedProto round {rnd}/{ROUNDS}",flush=True)
    metrics,cm=eval_model(model,Xt,yt)
    pd.DataFrame([dict(client=f"client{CID}",seed=SEED,method="FedProto",
         rounds=ROUNDS,**metrics)]).to_csv(OUT/f"client{CID}_fedproto_final_metrics.csv",index=False)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(OUT/f"client{CID}_confusion_matrix.csv")
    pd.DataFrame(rows).to_csv(OUT/f"client{CID}_fedproto_rounds.csv",index=False)
    model.save_weights(str(OUT/f"client{CID}_final.weights.h5"))
    if os.getenv("MIA_ENABLED","0")=="1":
        from mia_export import export
        export(model,X,y,Xt,yt,OUT/"mia_predictions.npz",SEED,f"client{CID}","FedProto")
    print(f"COMPLETE client{CID}",flush=True)
    channel.close()

if __name__=="__main__":main()
