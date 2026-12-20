"""Disjoint-label adaptations: FedGH and AlignFed. All evaluations use local 3-class masks."""
import argparse, csv, json, os, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import grpc
import fixed_protocol as fp
import baseline_models as bm
from sklearn.metrics import (accuracy_score,precision_recall_fscore_support,log_loss,confusion_matrix)
import sys

def scores(y,logits):
    prob=tf.nn.softmax(logits,axis=1).numpy()
    pred=prob.argmax(axis=1);lab=np.arange(3)
    mp,mr,mf,_=precision_recall_fscore_support(y,pred,labels=lab,average="macro",zero_division=0)
    wp,wr,wf,_=precision_recall_fscore_support(y,pred,labels=lab,average="weighted",zero_division=0)
    return dict(accuracy=accuracy_score(y,pred),macro_precision=mp,macro_recall=mr,macro_f1=mf,weighted_precision=wp,weighted_recall=wr,weighted_f1=wf,loss=log_loss(y,prob,labels=lab)),pred

def append(path,row):
    with path.open("a",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if f.tell()==0:w.writeheader()
        w.writerow(row)

def main():
    p=argparse.ArgumentParser();p.add_argument("method",choices=["FedGH","AlignFed"]);p.add_argument("client",choices=fp.CLIENTS);a=p.parse_args()
    method,c=a.method,a.client
    sys.path.insert(0,str(fp.EXP/f"{method}_exp4"))
    import myproto_pb2 as pb, myproto_pb2_grpc as rpc
    seed=int(os.getenv("SEED","123"));rounds=int(os.getenv("NUM_ROUNDS","50"));batch=128
    out=Path(os.getenv("OUT_DIR",str(fp.OUTPUT/"direct"/method/c)))/f"seed_{seed}";out.mkdir(parents=True,exist_ok=True)
    tf.keras.utils.set_random_seed(seed);tf.config.experimental.enable_op_determinism()
    rng=np.random.default_rng(seed)
    X,V,T,y,v,t,_=fp.load_data(c,out)
    arch=fp.ARCHITECTURES[int(c[6:])-1]
    if arch!="MLP":X,V,T=(z[...,None] for z in (X,V,T))
    ids=np.array(fp.GLOBAL_IDS[c],dtype=np.int32)
    model=getattr(bm,f"build_{c}")(X.shape[1])
    feat=tf.keras.Model(model.input,model.get_layer("shared_dense").output)
    head=model.get_layer("clf")
    opt=tf.keras.optimizers.Adam(learning_rate=.001,clipnorm=1.)
    channel=grpc.insecure_channel(os.getenv("SERVER_ADDRESS","127.0.0.1:50051"))
    stub=rpc.AggregatorStub(channel);md=(("client_id",c),)
    counted=set();up=down=0
    def pull():
        nonlocal down
        resp=stub.GetSharedWeights(pb.EmptyRequest(),timeout=30,metadata=md)
        if resp.weights and resp.round not in counted:
            counted.add(resp.round);down+=len(resp.weights)
        return int(resp.round),pickle.loads(resp.weights) if resp.weights else None
    def install(h):
        if h is not None:
            if np.asarray(h["W"]).shape!=(8,11) or np.asarray(h["b"]).shape!=(11,):raise ValueError("Header shape")
            head.set_weights([h["W"],h["b"]])
    def logits_local(arr):
        return tf.gather(model.predict(arr,batch_size=batch,verbose=0),ids,axis=1)
    def evaluate(arr,labels):
        return scores(labels,logits_local(arr))
    start=time.perf_counter()
    try:
        grpc.channel_ready_future(channel).result(timeout=90)
        srv,h=pull()
        if srv!=0:raise RuntimeError("Server must begin at round 0")
        if method=="AlignFed" and h is None:raise RuntimeError("Missing AlignFed initial targets")
        for r in range(1,rounds+1):
            before=time.perf_counter()
            install(h)
            if method=="AlignFed":
                targets=tf.constant(h["targets"],dtype=tf.float32)
                if targets.shape!=(11,8):raise ValueError("Target shape")
                optimizer=tf.keras.optimizers.SGD(.01,momentum=.5)
                lam=2.+18.*np.exp(-3.*(r-1)/max(1,rounds-1))
            else:optimizer=opt;lam=0.
            order=rng.permutation(len(y))
            losses=[]
            for k in range(0,len(y),batch):
                i=order[k:k+batch];xb=tf.convert_to_tensor(X[i]);yb=tf.convert_to_tensor(y[i])
                with tf.GradientTape() as tape:
                    z=feat(xb,training=True)
                    local_logits=tf.gather(head(z,training=True),ids,axis=1)
                    ce=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=yb,logits=local_logits))
                    if method=="AlignFed":
                        norm_z=tf.math.l2_normalize(z,axis=1)
                        norm_t=tf.math.l2_normalize(tf.gather(targets,ids),axis=1)
                        sim=norm_z@tf.transpose(norm_t)
                        # Same per-target batch logsumexp and per-class mean as Exp3.
                        per=tf.reduce_logsumexp(sim,axis=0,keepdims=True)-sim
                        one=tf.one_hot(yb,3);counts=tf.reduce_sum(one,axis=0)
                        align=tf.reduce_sum(tf.math.divide_no_nan(tf.reduce_sum(per*one,axis=0),counts))
                        loss=ce+lam*align
                    else:loss=ce
                grad=tape.gradient(loss,model.trainable_variables)
                optimizer.apply_gradients([(g,w) for g,w in zip(grad,model.trainable_variables) if g is not None])
                losses.append(float(loss.numpy()))
            local,_=evaluate(V,v)
            if method=="FedGH":
                emb=feat.predict(X,batch_size=batch,verbose=0)
                payload=dict(kind="fedgh_class_means",features=np.stack([emb[y==i].mean(axis=0) for i in range(3)]).astype(np.float32),labels=ids,counts=np.bincount(y,minlength=3))
            else:
                W,b=head.get_weights();payload=dict(kind="alignfed_classifier",W=W,b=b)
            raw=pickle.dumps(payload,protocol=pickle.HIGHEST_PROTOCOL)
            ack=stub.SendSharedUpdate(pb.SharedUpdate(weights=raw,round=srv,num_samples=len(y)),timeout=60,metadata=md)
            if not ack.ok:raise RuntimeError(f"{c}: round {r} rejected")
            up+=len(raw)
            deadline=time.monotonic()+900
            while True:
                nr,nh=pull()
                if nr==srv+1 and nh is not None:srv,h=nr,nh;break
                if nr>srv+1:raise RuntimeError("Skipped server round")
                if time.monotonic()>deadline:raise TimeoutError("Aggregation barrier timed out")
                time.sleep(.5)
            install(h)
            glob,_=evaluate(V,v)
            for stage,m in (("local",local),("global_header",glob)):
                append(out/"round_metrics.csv",dict(seed=seed,client_id=c,round=r,stage=stage,train_loss=float(np.mean(losses)),alignment_lambda=lam,elapsed_seconds=time.perf_counter()-before,**m))
            print(f"{method} {c} {r}/{rounds} validation Macro-F1={glob['macro_f1']:.5f}",flush=True)
        m,pred=evaluate(T,t)
        pd.DataFrame([dict(method=method,client_id=c,architecture=arch,seed=seed,epochs=rounds,communication_rounds=rounds,batch_size=batch,input_features=X.shape[1],num_classes=3,num_global_classes=11,samples_train=len(y),samples_val=len(v),samples_test=len(t),total_parameters=model.count_params(),training_time_sec=time.perf_counter()-start,upload_bytes=up,download_bytes=down,total_communication_bytes=up+down,**{"test_"+k:val for k,val in m.items()})]).to_csv(out/"final_metrics.csv",index=False)
        p,r,f,s=precision_recall_fscore_support(t,pred,labels=np.arange(3),zero_division=0)
        pd.DataFrame(dict(local_id=np.arange(3),global_id=ids,semantic_label=fp.LOCAL_LABELS[c],precision=p,recall=r,f1=f,support=s)).to_csv(out/"per_class_metrics.csv",index=False)
        pd.DataFrame(confusion_matrix(t,pred,labels=np.arange(3)),index=fp.LOCAL_LABELS[c],columns=fp.LOCAL_LABELS[c]).to_csv(out/"confusion_matrix.csv")
        pd.DataFrame(dict(true_local_id=t,predicted_local_id=pred,true_global_id=ids[t],predicted_global_id=ids[pred])).to_csv(out/"test_predictions.csv",index=False)
        model.save(out/"model.keras")
    finally:channel.close()
if __name__=="__main__":main()
