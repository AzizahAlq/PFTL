#!/usr/bin/env python3
"""Offline prediction-based membership inference (Plato-style).

Threat model: evaluator has privileged access to prediction vectors for candidate records.
These vectors are NOT available from the shared-layer aggregator alone.
Ground-truth membership is read only by this offline evaluator.
Train attack on eight clients; evaluate on one held-out client.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from PFTL.phase_three.Membership_Inference.FedAvg_FullModel_9Clients_COMPLETE.experiment_config import FL_CLIENTS,SEED
# Edit these values in Python. No shell parameters required.
RESULTS_ROOT=ROOT/"fedavg_base"/"results"
OUTPUT_DIR=ROOT/"server_mia_results"/f"seed_{SEED}"
USE_CATBOOST=False
TARGET_CLIENTS=tuple(FL_CLIENTS)
REQUIRE_ALL_NINE=True

def find_files():
    found={}
    for f in ROOT.rglob("*_mlleaks_predictions.npz"):
        if "server_mia_results" in f.parts:continue
        import re
        m=re.search(r"client(\d+)",str(f))
        if not m:continue
        cid=int(m.group(1))
        if cid not in FL_CLIENTS or f"seed_{SEED}" not in str(f):continue
        if cid in found:raise RuntimeError(f"Multiple prediction files for client{cid}: {found[cid]} and {f}")
        found[cid]=f
    return found

def load(path):
    with np.load(path,allow_pickle=False) as f:
        if not {"member_probs","nonmember_probs"}.issubset(f.files):
            raise ValueError(f"Missing prediction arrays: {path}")
        a=np.asarray(f["member_probs"],dtype=np.float64)
        b=np.asarray(f["nonmember_probs"],dtype=np.float64)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or len(a)==0 or len(b)==0:
        raise ValueError(f"Invalid shapes in {path}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError(f"Nonfinite predictions: {path}")
    # Plato mia.py sorts per-sample class posteriors before classification.
    X=np.sort(np.concatenate([a,b]),axis=1)
    y=np.concatenate([np.ones(len(a),dtype=int),np.zeros(len(b),dtype=int)])
    return X,y,len(a),len(b)

def metrics(y,score):
    pred=(score>=0.5).astype(int)
    fpr,tpr,_=roc_curve(y,score)
    def tpr_at(level):
        eligible=tpr[fpr<=level+1e-12]
        return float(eligible.max()) if len(eligible) else 0.
    return dict(roc_auc=float(roc_auc_score(y,score)),attack_accuracy=float(accuracy_score(y,pred)),
        precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),tpr_at_1pct_fpr=tpr_at(.01),
        tpr_at_5pct_fpr=tpr_at(.05),advantage=float(np.max(tpr-fpr)),
        confusion_matrix=str(confusion_matrix(y,pred,labels=[0,1]).tolist()))

def main():
    found=find_files()
    missing=sorted(set(TARGET_CLIENTS)-set(found))
    print("Found prediction exports:",{f"client{k}":str(v) for k,v in sorted(found.items())})
    if missing and REQUIRE_ALL_NINE:
        raise SystemExit(f"Missing clients {missing}. Finish FL/MIA prediction exports first. No results fabricated.")
    data={k:load(v) for k,v in sorted(found.items())}
    if len(data)<3:raise SystemExit("Need >=3 clients for held-out-client attack evaluation.")
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    rows=[]
    for target in TARGET_CLIENTS:
        if target not in data:continue
        source=[k for k in data if k!=target]
        Xtr=np.concatenate([data[k][0] for k in source])
        ytr=np.concatenate([data[k][1] for k in source])
        Xte,yte,nm,nn=data[target]
        if USE_CATBOOST:
            try:
                from catboost import CatBoostClassifier
            except ImportError as e:
                raise SystemExit("Install CatBoost in your venv: pip install catboost") from e
            clf=CatBoostClassifier(iterations=200,depth=2,learning_rate=.5,
                loss_function="Logloss",verbose=False,random_seed=SEED,
                thread_count=2)
        else:
            clf=HistGradientBoostingClassifier(max_iter=200,max_depth=2,learning_rate=.5,random_state=SEED)
        clf.fit(Xtr,ytr)
        score=clf.predict_proba(Xte)[:,1]
        row=dict(method="FedAvg",client=f"client{target}",seed=SEED,
            attack="plato_catboost_server_prediction_mia" if USE_CATBOOST else "server_histgb_prediction_mia",
            source_file=str(found[target]),n_members=nm,n_nonmembers=nn,
            attack_train_clients=";".join(f"client{k}" for k in source),
            **metrics(yte,score))
        rows.append(row)
        print(row["client"],"AUC",round(row["roc_auc"],4),"n",nm,nn)
    out=OUTPUT_DIR/"plato_server_mia_all_clients.csv"
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("Saved:",out)
    print("THREAT MODEL: privileged offline prediction-based MIA; NOT server-only or update-based MIA.")
    print("Membership labels are evaluator-only. Requires server access to prediction vectors.")
if __name__=="__main__":main()
