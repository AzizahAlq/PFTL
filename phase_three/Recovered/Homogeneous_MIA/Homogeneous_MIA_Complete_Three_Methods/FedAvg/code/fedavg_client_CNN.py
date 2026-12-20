#!/usr/bin/env python3
"""Nine-client, full-model synchronous FedAvg CNN (no PFTL/gate/gamma)."""
import os, time, csv, pickle, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import grpc
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import myproto_pb2 as myproto_pb2, myproto_pb2_grpc as myproto_pb2_grpc

SEED=int(os.getenv("SEED","64"))
SPLIT_SEED=int(os.getenv("SPLIT_SEED","42"))
CLIENT_ID=os.getenv("CLIENT_ID","client1")
ROUNDS=int(os.getenv("NUM_ROUNDS","30"))
EPOCHS=int(os.getenv("EPOCHS_PER_ROUND","1"))
BATCH=int(os.getenv("BATCH_SIZE","128"))
LR=float(os.getenv("LR","0.001"))
OUT=Path(os.getenv("OUT_DIR","./fedavg_logs"));OUT.mkdir(parents=True,exist_ok=True)
CSV=Path(os.getenv("CSV_PATH",f"client{int(CLIENT_ID.replace('client','')):02d}.csv"))
LABEL_COL=os.getenv("LABEL_COL","Attack")
from class_mapping import get_class_names
CLASS_NAMES=get_class_names()
tf.keras.utils.set_random_seed(SEED)
os.environ["TF_DETERMINISTIC_OPS"]="1"
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

def load_data():
    df=pd.read_csv(CSV,low_memory=False)
    df.columns=df.columns.astype(str).str.replace("\ufeff","",regex=False).str.strip()
    label_col = LABEL_COL
    if label_col not in df: raise ValueError(f"Missing {label_col} in {CSV}")
    labels=(df[label_col].astype(str).str.replace("\ufeff","",regex=False)
        .str.replace("�","-",regex=False).str.replace(r"\s+"," ",regex=True).str.strip())
    unknown=set(labels.unique())-set(CLASS_NAMES)
    if unknown: raise ValueError(f"Unknown labels: {unknown}")
    y=labels.map({c:i for i,c in enumerate(CLASS_NAMES)}).to_numpy(dtype=np.int32)
    excluded={label_col,"Attack","attack","Label","label","Class","class",
              "source_row_id","binary_label","local_label_id","semantic_label","original_label"}
    xdf=df.drop(columns=list(excluded & set(df.columns))).select_dtypes(include=[np.number])
    x=xdf.replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(dtype=np.float32)
    xtr,xt,yt,yy=train_test_split(x,y,test_size=.15,random_state=SPLIT_SEED,stratify=y)
    xtr,xv,yt,yv=train_test_split(xtr,yt,test_size=0.17647058823529413,random_state=SPLIT_SEED,stratify=yt)
    if os.getenv("PIA_ENABLED","0") == "1" and CLIENT_ID == os.getenv("PIA_TARGET_CLIENT","client1"):
        from PFTL.phase_three.Membership_Inference.Homogeneous_MIA_Three_Methods.FedAvg.fedavg_base.code.privacy_property import apply_privacy_property
        property_label = os.environ["PIA_PROPERTY_LABEL"]
        if property_label not in CLASS_NAMES:
            raise ValueError(f"PIA_PROPERTY_LABEL={property_label!r} not found. Available: {CLASS_NAMES}")
        xtr,yt = apply_privacy_property(
            xtr,yt,client_id=CLIENT_ID,seed=SEED,
            run_group=os.environ["PIA_GROUP"],
            property_value=int(os.environ["PIA_VALUE"]),
            out_dir=OUT,
            sample_size=int(os.getenv("PIA_SAMPLE_SIZE","2000")),
            injection_label=CLASS_NAMES.index(property_label))
    scaler=StandardScaler()
    xtr=scaler.fit_transform(xtr).astype("float32")[...,None]
    xv=scaler.transform(xv).astype("float32")[...,None]
    xt=scaler.transform(xt).astype("float32")[...,None]
    classes=np.unique(yt)
    cw=compute_class_weight(class_weight="balanced",classes=classes,y=yt)
    weights={int(k):float(v) for k,v in zip(classes,cw)}
    (OUT/"split_manifest.txt").write_text(f"csv={CSV}\nsplit_seed={SPLIT_SEED}\ntrain={len(yt)}\nval={len(yv)}\ntest={len(yy)}\nfeatures={xtr.shape[1]}\n")
    return xtr,yt,xv,yv,xt,yy,weights

def build_cnn(shape):
    """Shared homogeneous backbone aligned to PFTL (method-specific aggregation unchanged)."""
    inp=layers.Input(shape=shape)
    x=layers.Conv1D(32,3,activation="relu",name="private_conv1")(inp)
    x=layers.BatchNormalization(name="private_bn1")(x)
    x=layers.MaxPooling1D(2,name="private_pool1")(x)
    x=layers.Dropout(.25,name="private_dropout1")(x)
    x=layers.Conv1D(64,3,activation="relu",name="private_conv2")(x)
    x=layers.BatchNormalization(name="private_bn2")(x)
    x=layers.GlobalAveragePooling1D(name="private_global_average_pool")(x)
    x=layers.Dense(8,activation="relu",name="private_adapter")(x)
    x=layers.Dense(8,activation="relu",name="shared_dense")(x)
    out=layers.Dense(len(CLASS_NAMES),activation=None,name="y_out")(x)
    model=tf.keras.Model(inp,out,name="FedAvg_Homogeneous_CNN")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR,clipnorm=1.0),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model

def check_weights(received,reference):
    if not isinstance(received,list) or len(received)!=len(reference):
        raise RuntimeError(f"Expected {len(reference)} full-model tensors, got {len(received) if isinstance(received,list) else type(received)}")
    for i,(a,b) in enumerate(zip(received,reference)):
        if np.shape(a)!=np.shape(b) or not np.all(np.isfinite(a)):
            raise RuntimeError(f"Bad full-model tensor {i}")

def main():
    xtr,ytr,xv,yv,xt,yt,cw=load_data()
    model=build_cnn(xtr.shape[1:])
    initial=model.get_weights()
    channel=grpc.insecure_channel(os.getenv("SERVER_ADDRESS","localhost:50157"),
        options=[("grpc.max_send_message_length",50*1024*1024),
                 ("grpc.max_receive_message_length",50*1024*1024)])
    grpc.channel_ready_future(channel).result(timeout=600)
    stub=myproto_pb2_grpc.AggregatorStub(channel)
    metadata=[("client_id",CLIENT_ID)]
    def pull():
        response=stub.GetSharedWeights(myproto_pb2.EmptyRequest(),metadata=metadata)
        return pickle.loads(response.weights),int(response.round),len(response.weights)
    def send(weights,round_id):
        payload=pickle.dumps(weights,protocol=pickle.HIGHEST_PROTOCOL)
        ack=stub.SendSharedUpdate(myproto_pb2.SharedUpdate(
            weights=payload,round=round_id,num_samples=len(ytr)),metadata=metadata)
        if not ack.ok:
            raise RuntimeError(
                f"Server rejected {CLIENT_ID} round {round_id}; "
                f"check aggregator stdout for the rejection reason."
            )
        return len(payload)
    def await_round(target):
        start=time.monotonic()
        while time.monotonic()-start<3600:
            weights,r,nb=pull()
            if r==target:return weights,nb
            if r>target:raise RuntimeError(f"Skipped server round {target}, got {r}")
            time.sleep(1)
        raise TimeoutError(f"Waiting for server round {target}")
    # Initialization barrier: all nine initial CNNs averaged to a common global model.
    sent=send(initial,-1)
    weights,nb=await_round(0)
    check_weights(weights,initial)
    model.set_weights(weights)
    received=nb
    rows=[]
    start=time.monotonic()
    for r in range(ROUNDS):
        t=time.monotonic()
        hist=model.fit(xtr,ytr,validation_data=(xv,yv),epochs=EPOCHS,
                       batch_size=BATCH,class_weight=cw,verbose=0)
        local=model.get_weights()
        sent+=send(local,r)
        global_weights,nb=await_round(r+1)
        check_weights(global_weights,initial)
        model.set_weights(global_weights)
        received+=nb
        rows.append(dict(round=r+1,train_loss=float(hist.history["loss"][-1]),
            train_accuracy=float(hist.history["accuracy"][-1]),
            val_loss=float(hist.history["val_loss"][-1]),
            val_accuracy=float(hist.history["val_accuracy"][-1]),
            round_time_sec=time.monotonic()-t))
        print(f"[{CLIENT_ID}] full-model FedAvg round {r+1}/{ROUNDS}",flush=True)
    pd.DataFrame(rows).to_csv(OUT/f"{CLIENT_ID}_fedavg_rounds.csv",index=False)
    pred=np.argmax(model.predict(xt,batch_size=1024,verbose=0),axis=1)
    p,rec,f1,_=precision_recall_fscore_support(yt,pred,average="macro",zero_division=0)
    wp,wr,wf1,_=precision_recall_fscore_support(yt,pred,average="weighted",zero_division=0)
    cm=confusion_matrix(yt,pred,labels=np.arange(len(CLASS_NAMES)))
    benign_total=cm[0].sum()
    result=dict(seed=SEED,client_id=CLIENT_ID,method="FedAvg",rounds=ROUNDS,
        accuracy=float(accuracy_score(yt,pred)),macro_precision=float(p),
        macro_recall=float(rec),macro_f1=float(f1),weighted_precision=float(wp),
        weighted_recall=float(wr),weighted_f1=float(wf1),
        fpr_benign_as_attack=float((benign_total-cm[0,0])/benign_total) if benign_total else np.nan,
        wall_time_sec=time.monotonic()-start,model_tensors=len(initial),
        model_parameters=int(sum(np.size(w) for w in initial)),
        total_upload_bytes=sent,total_download_bytes=received,
        total_communication_bytes=sent+received)
    pd.DataFrame([result]).to_csv(OUT/f"{CLIENT_ID}_fedavg_final_metrics.csv",index=False)
    pd.DataFrame(cm,index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(OUT/f"{CLIENT_ID}_confusion_matrix.csv")
    model.save_weights(str(OUT/f"{CLIENT_ID}_final.weights.h5"))
    if os.getenv("MIA_ENABLED","0")=="1":
        from mia_export import export
        export(model,xtr,ytr,xt,yt,OUT/"mia_predictions.npz",SEED,CLIENT_ID,"FedAvg")
    print(f"[{CLIENT_ID}] COMPLETE: macro-F1={f1:.5f}, tensors={len(initial)}",flush=True)

if __name__=="__main__":main()
