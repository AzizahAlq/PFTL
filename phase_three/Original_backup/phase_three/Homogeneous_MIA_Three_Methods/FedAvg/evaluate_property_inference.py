#!/usr/bin/env python3
"""Server-observed full-model update PIA: one independent feature vector per FedAvg run.
Training uses shadow records only; evaluation uses held-out records only.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
ROOT=Path(__file__).resolve().parent

def vector_for_run(run,client,first_rounds=5):
    observed=run/"server"/"observed_client_updates"
    feats=[]
    for r in range(first_rounds):
        file=observed/f"round_{r:03d}_{client}.npz"
        if not file.exists():
            raise FileNotFoundError(f"Missing {file}; training/capture may be incomplete")
        with np.load(file,allow_pickle=False) as z:
            tensors=[z[k].astype(np.float64).ravel() for k in sorted(
                (k for k in z.files if k.startswith("shared_tensor_")),
                key=lambda k:int(k.rsplit("_",1)[-1]))]
        # Compact update statistics: no high-dimensional raw tensor fitting on tiny runs.
        flat=np.concatenate(tensors)
        feats.extend([np.log1p(np.linalg.norm(flat)),
                      float(np.mean(flat)),float(np.std(flat)),
                      float(np.mean(np.abs(flat))),
                      float(np.max(np.abs(flat)))])
    return feats

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--target-client",default="client1")
 p.add_argument("--first-rounds",type=int,default=5)
 p.add_argument("--output",default="property_analysis")
 a=p.parse_args()
 if a.first_rounds<1:raise ValueError("--first-rounds must be positive")
 rows=[]; vectors=[]
 for group in ["shadow","heldout"]:
  for value in [0,1]:
   folder=ROOT/"fedavg_base"/"property_runs"/a.target_client/group/f"prevalence_{5 if value == 0 else 15:02d}pct"
   for run in sorted(folder.glob("seed_*")):
    if not (run/"PASS").exists():continue
    x=vector_for_run(run,a.target_client,a.first_rounds)
    rows.append(dict(group=group,property=value,seed=int(run.name[5:]),run=str(run)))
    vectors.append(x)
 if not rows:raise RuntimeError("No complete PASS runs found")
 df=pd.DataFrame(rows)
 X=np.asarray(vectors,dtype=np.float64); y=df.property.to_numpy()
 train=(df.group=="shadow").to_numpy(); test=(df.group=="heldout").to_numpy()
 if len(set(y[train]))<2 or len(set(y[test]))<2:
    raise ValueError("Need both property values in shadow and heldout groups")
 # Never split individual rounds as independent samples; each run is one observation.
 model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight="balanced"))
 model.fit(X[train],y[train])
 probs=model.predict_proba(X[test])[:,1]
 pred=(probs>=0.5).astype(int)
 result=dict(roc_auc=float(roc_auc_score(y[test],probs)),
             accuracy=float(accuracy_score(y[test],pred)),
             confusion_matrix=confusion_matrix(y[test],pred,labels=[0,1]).tolist(),
             n_shadow_runs=int(train.sum()),n_heldout_runs=int(test.sum()),
             target_client=a.target_client,first_rounds=a.first_rounds,
             property_0="5% target label",property_1="15% target label")
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
 df["attack_score"]=np.nan
 df.loc[test,"attack_score"]=probs
 df.to_csv(out/f"{a.target_client}_run_scores.csv",index=False)
 (out/f"{a.target_client}_summary.json").write_text(json.dumps(result,indent=2))
 print(json.dumps(result,indent=2))
if __name__=="__main__":main()
