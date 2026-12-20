#!/usr/bin/env python3
"""FedMIA-I / FedMIA-II retrospective evaluation of nine-client full-model FedAvg.
Paper-inspired, independent TensorFlow implementation. Does not claim exact reproduction
of the original PyTorch code or its numerical choices.
"""
import argparse, csv, hashlib, json, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
import tensorflow as tf

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"fedavg_base"/"code"))
from experiment_config import csv_path
import fedavg_client_CNN as client

def get_split(i, seed, count):
    path=csv_path(i)
    if not path.exists(): raise FileNotFoundError(f"Client {i} dataset missing: {path}")
    df=pd.read_csv(path,low_memory=False)
    df.columns=df.columns.astype(str).str.replace("\ufeff","",regex=False).str.strip()
    labels=df["Attack"].astype(str).str.replace("\ufeff","",regex=False).str.replace("�","-",regex=False).str.replace(r"\s+"," ",regex=True).str.strip()
    bad=set(labels.unique())-set(client.CLASS_NAMES)
    if bad: raise ValueError(f"Unexpected classes client{i}: {bad}")
    y=labels.map({c:j for j,c in enumerate(client.CLASS_NAMES)}).to_numpy(np.int32)
    excluded={"Attack","source_row_id","Label","binary_label","local_label_id","semantic_label","original_label"}
    x=df.drop(columns=list(excluded & set(df.columns))).select_dtypes(include=[np.number]).replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(np.float32)
    tr,te,ytr,yte=train_test_split(np.arange(len(y)),y,test_size=.15,random_state=seed,stratify=y)
    tr,va,ytr,yva=train_test_split(tr,ytr,test_size=0.17647058823529413,random_state=seed,stratify=ytr)
    scaler=StandardScaler().fit(x[tr])
    def sig(j):return hashlib.sha256(x[j].tobytes()+np.int32(y[j]).tobytes()).digest()
    train_sig={sig(j) for j in tr}
    safe=np.asarray([j for j in te if sig(j) not in train_sig],dtype=int)
    rng=np.random.default_rng(202601+i)
    k=min(count,len(tr),len(safe))
    if k<2:raise ValueError(f"Insufficient disjoint candidate records for client{i}")
    m=rng.choice(tr,k,replace=False); n=rng.choice(safe,k,replace=False)
    ids=np.r_[m,n]
    xx=scaler.transform(x[ids]).astype(np.float32)[...,None]
    truth=np.r_[np.ones(k,dtype=int),np.zeros(k,dtype=int)]
    return xx,y[ids],truth,{"dataset":str(path),"n_train":len(tr),"n_test":len(te),"n_safe_nonmembers":len(safe),"n_candidates_per_side":k,"features":x.shape[1]}

def read_snapshot(path):
    if not path.exists():raise FileNotFoundError(f"Missing global round snapshot: {path}")
    with path.open("rb") as f:obj=pickle.load(f)
    return obj["global_shared"]

def read_updates(path, n):
    if not path.exists():raise FileNotFoundError(f"Missing captured client update: {path}")
    with np.load(path,allow_pickle=False) as a:
        arr=[a[f"shared_tensor_{j}"] for j in range(n)]
    return arr

def score_likelihood(measurements, target, high_is_member):
    """Round-wise leave-target-out Gaussian one-tailed tail confidence, averaged over rounds.
    measurements shape [rounds, clients, records].
    """
    r,c,n=measurements.shape
    out=np.zeros(n,np.float64)
    for t in range(r):
        peers=np.delete(measurements[t],target,axis=0)
        mu=peers.mean(axis=0)
        sd=np.maximum(peers.std(axis=0,ddof=1),1e-6)
        z=(measurements[t,target]-mu)/sd
        if not high_is_member:z=-z
        # log one-sided Gaussian likelihood-ratio-like score, clipped for stability
        out+=np.clip(z,-10,10)
    return out/r

def metrics(truth,score):
    fpr,tpr,threshold=roc_curve(truth,score)
    auc=float(roc_auc_score(truth,score))
    result={"roc_auc":auc,"tpr_at_fpr_0_001":float(np.interp(.001,fpr,tpr)),
            "tpr_at_fpr_0_01":float(np.interp(.01,fpr,tpr)),
            "tpr_at_fpr_0_05":float(np.interp(.05,fpr,tpr))}
    # fixed 0 threshold for Gaussian z score; not a tuned evaluation threshold
    result["attack_accuracy_at_zero"]=float(accuracy_score(truth,score>=0))
    return result,(fpr,tpr,threshold)

def gradient_flat(model,x,y):
    with tf.GradientTape() as tape:
        logits=model(tf.convert_to_tensor(x[None,...]),training=False)
        loss=tf.keras.losses.sparse_categorical_crossentropy(tf.constant([int(y)]),logits,from_logits=True)
        loss=tf.reduce_sum(loss)
    grads=tape.gradient(loss,model.trainable_variables)
    return np.concatenate([np.asarray(g if g is not None else tf.zeros_like(v)).ravel() for g,v in zip(grads,model.trainable_variables)]).astype(np.float32)

def trainable_deltas(model,before,after):
    # model.weights includes nontrainable BN statistics; use trainable-variable refs to select exact tensor positions
    names=[v.path if hasattr(v,"path") else v.name for v in model.weights]
    train_names={v.path if hasattr(v,"path") else v.name for v in model.trainable_variables}
    selected=[j for j,name in enumerate(names) if name in train_names]
    if len(selected)!=len(model.trainable_variables):raise RuntimeError("Cannot match trainable tensors")
    return np.concatenate([(np.asarray(after[j])-np.asarray(before[j])).ravel() for j in selected]).astype(np.float32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",type=Path,default=None,help="Existing seed_N directory")
    ap.add_argument("--seed",type=int,default=64)
    ap.add_argument("--split-seed",type=int,default=None)
    ap.add_argument("--rounds",type=int,default=30)
    ap.add_argument("--samples-per-side",type=int,default=20)
    ap.add_argument("--clients",type=int,nargs="+",default=list(range(1,10)))
    ap.add_argument("--attack",choices=["both","I","II"],default="both")
    ap.add_argument("--out",type=Path,default=None)
    args=ap.parse_args()
    from experiment_config import RESULTS_NAME
    run=args.run or ROOT/"fedavg_base"/RESULTS_NAME/f"seed_{args.seed}"
    if not run.exists():raise FileNotFoundError(f"Missing FedAvg results: {run}")
    out=args.out or ROOT/"fedmia_results"/f"seed_{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    split_seed=args.seed if args.split_seed is None else args.split_seed
    tf.keras.utils.set_random_seed(args.seed)
    summary=[];all_scores=[]
    # Attack requires all 9 clients' updates as reference OUT distribution, even for one target.
    for target in args.clients:
        x,y,truth,meta=get_split(target,split_seed,args.samples_per_side)
        manifest=run/f"client{target}"/"split_manifest.txt"
        if not manifest.exists():raise FileNotFoundError(f"Missing split manifest: {manifest}")
        fields=dict(line.split("=",1) for line in manifest.read_text().splitlines() if "=" in line)
        for key,expected in [("split_seed",str(split_seed)),("features",str(meta["features"])),("train",str(meta["n_train"])),("test",str(meta["n_test"]))]:
            if fields.get(key)!=expected:raise ValueError(f"client{target}: split manifest {key}={fields.get(key)} != {expected}")
        model=client.build_cnn((meta["features"],1))
        nweights=len(model.get_weights())
        loss_measures=[]; cosine_measures=[]
        for r in range(args.rounds):
            before=read_snapshot(run/"server"/f"global_shared_round_{r:03d}.pkl")
            if len(before)!=nweights:raise ValueError("Checkpoint tensor mismatch")
            updates=[read_updates(run/"server"/"observed_client_updates"/f"round_{r:03d}_client{k}.npz",nweights) for k in range(1,10)]
            if args.attack in ("both","I"):
                round_loss=[]
                for k in range(9):
                    model.set_weights(updates[k])
                    logits=model(x,training=False)
                    l=tf.keras.losses.sparse_categorical_crossentropy(y,logits,from_logits=True)
                    round_loss.append(np.asarray(l))
                loss_measures.append(np.stack(round_loss))
            if args.attack in ("both","II"):
                model.set_weights(before)
                deltas=np.stack([trainable_deltas(model,before,u) for u in updates])
                norms=np.maximum(np.linalg.norm(deltas,axis=1),1e-12)
                round_cos=np.empty((9,len(y)),np.float32)
                for j in range(len(y)):
                    grad=gradient_flat(model,x[j],y[j])
                    gn=max(float(np.linalg.norm(grad)),1e-12)
                    # A local gradient descent update points opposite the sample gradient.
                    round_cos[:,j]=-(deltas@grad)/(norms*gn)
                cosine_measures.append(round_cos)
            print(f"[client{target}] round {r+1}/{args.rounds}",flush=True)
        methods=[]
        if loss_measures:methods.append(("FedMIA-I",score_likelihood(np.stack(loss_measures),target-1,False)))
        if cosine_measures:methods.append(("FedMIA-II",score_likelihood(np.stack(cosine_measures),target-1,True)))
        for name,score in methods:
            row={"seed":args.seed,"client":f"client{target}","method":name,"rounds":args.rounds,"n_member":int(truth.sum()),"n_nonmember":int((1-truth).sum()),**metrics(truth,score)[0]}
            summary.append(row)
            for j in range(len(truth)):all_scores.append({"seed":args.seed,"client":f"client{target}","method":name,"record_index":j,"membership":int(truth[j]),"score":float(score[j])})
            fpr,tpr,_=metrics(truth,score)[1]
            pd.DataFrame({"fpr":fpr,"tpr":tpr}).to_csv(out/f"client{target}_{name}_roc.csv",index=False)
            print(name,f"client{target} AUC={row['roc_auc']:.4f}",flush=True)
    pd.DataFrame(summary).to_csv(out/"fedmia_summary.csv",index=False)
    pd.DataFrame(all_scores).to_csv(out/"fedmia_record_scores.csv",index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for name in ("FedMIA-I","FedMIA-II"):
            fig,ax=plt.subplots(figsize=(6,5))
            for row in summary:
                if row["method"]!=name:continue
                df=pd.read_csv(out/f"{row['client']}_{name}_roc.csv")
                ax.plot(df.fpr,df.tpr,label=f"{row['client']} AUC={row['roc_auc']:.3f}")
            if not ax.lines:plt.close(fig);continue
            ax.plot([0,1],[0,1],"--",color="gray")
            ax.set(xlabel="MIA false positive rate",ylabel="MIA true positive rate",title=name)
            ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/f"{name}_roc.png",dpi=160);plt.close(fig)
    except ImportError:print("matplotlib unavailable: ROC CSVs still saved")
    (out/"methodology.json").write_text(json.dumps({"seed":args.seed,"split_seed":split_seed,"rounds":args.rounds,"samples_per_side":args.samples_per_side,"evaluation":"offline privileged candidate records and original server-visible full-model updates","FedMIA_I":"local-model per-record cross entropy, leave-target-out peer Gaussian z across rounds","FedMIA_II":"cosine of negative sample gradient and client update at pre-round global model, leave-target-out peer Gaussian z across rounds","note":"Independent FedMIA-style implementation; not bitwise reproduction of original authors' PyTorch code. Candidate records are accessed offline for evaluation."},indent=2))
    print("Saved",out/"fedmia_summary.csv")

if __name__=="__main__":main()
