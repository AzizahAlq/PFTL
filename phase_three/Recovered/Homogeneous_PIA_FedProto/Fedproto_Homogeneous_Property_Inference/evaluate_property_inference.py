#!/usr/bin/env python3
"""Server-side property inference from observed FedProto class prototypes.
One observation per complete FL run; shadow vs heldout record pools.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,accuracy_score,precision_recall_fscore_support,confusion_matrix
ROOT=Path(__file__).resolve().parent
def features(run,client,first_rounds):
 out=[]
 for r in range(1,first_rounds+1):
  f=run/'server'/'observed_client_prototypes'/f'round_{r:03d}_client{client}.npz'
  if not f.exists():raise FileNotFoundError(f)
  with np.load(f,allow_pickle=False) as z:
   for c in range(8):
    proto=z[f'proto_{c}'] if f'proto_{c}' in z else np.zeros(8)
    count=int(z[f'count_{c}']) if f'count_{c}' in z else 0
    # Counts are visible to the server in FedProto; include explicitly.
    out.extend([float(count),float(np.linalg.norm(proto)),float(np.mean(proto)),float(np.std(proto))])
 return out
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--target-client',type=int,default=1)
 p.add_argument('--first-rounds',type=int,default=5)
 a=p.parse_args()
 if a.first_rounds<1:p.error('first-rounds must be >= 1')
 rows=[];X=[]
 for group in ['shadow','heldout']:
  for value in [0,1]:
   base=ROOT/'property_runs'/f'client{a.target_client}'/group/f'prevalence_{5 if value==0 else 15:02d}pct'
   for run in sorted(base.glob('seed_*')):
    if not (run/'PASS').exists():continue
    X.append(features(run,a.target_client,a.first_rounds))
    rows.append(dict(group=group,property=value,seed=int(run.name.split('_')[-1]),path=str(run)))
 df=pd.DataFrame(rows)
 if df.empty:raise RuntimeError('No completed runs')
 train=(df.group=='shadow').to_numpy();test=(df.group=='heldout').to_numpy()
 if set(df.loc[train,'property'])!={0,1} or set(df.loc[test,'property'])!={0,1}:
  raise RuntimeError('Both properties needed in shadow and heldout groups')
 clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced'))
 X=np.asarray(X,dtype=np.float64)
 clf.fit(X[train],df.loc[train,'property'])
 prob=clf.predict_proba(X[test])[:,1]
 pred=(prob>=.5).astype(int)
 true=df.loc[test,'property'].to_numpy()
 pr,re,f1,_=precision_recall_fscore_support(true,pred,average='binary',zero_division=0)
 summary=dict(roc_auc=float(roc_auc_score(true,prob)),accuracy=float(accuracy_score(true,pred)),
  precision=float(pr),recall=float(re),f1=float(f1),confusion_matrix=confusion_matrix(true,pred,labels=[0,1]).tolist(),
  n_shadow=int(train.sum()),n_heldout=int(test.sum()),first_rounds=a.first_rounds,
  caveat='Class counts are explicitly shared by FedProto; 5% versus 15% may be trivially identifiable from counts.')
 output=ROOT/'property_analysis';output.mkdir(exist_ok=True)
 df.loc[test].assign(probability=prob,prediction=pred).to_csv(output/'heldout_predictions.csv',index=False)
 (output/'summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
