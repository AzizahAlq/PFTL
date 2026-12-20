"""Same linear probe/held-out rows for R2.15. No fitting on test embeddings."""
import argparse,json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,precision_recall_fscore_support,confusion_matrix,silhouette_score
from sklearn.model_selection import train_test_split
from fixed_protocol import OUTPUT,SPLITS,SPLIT_SEED
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=123);p.add_argument("--tag",default="matched30");a=p.parse_args()
base=OUTPUT/a.tag;meta=json.loads((SPLITS/"client3"/"metadata.json").read_text())
manifest=pd.read_csv(SPLITS/"client3"/"split_manifest.csv").set_index("original_csv_row_id")
with np.load(SPLITS/"client3"/"indices.npz") as z:ids={k:z[k].copy() for k in ("train","test")}
out=base/"Reviewer_R2_15"/f"seed_{a.seed}";out.mkdir(parents=True,exist_ok=False)
summary=[];per=[]
for method in ("Standalone","FedProto","PFTL"):
 d=base/method/f"seed_{a.seed}"/"client3"
 assert json.loads((d/"fixed_split_metadata.json").read_text())==meta, f"{method}: mismatched split"
 def read(split):
  if method=="Standalone":
   file=d/f"client3_standalone_{split}_probe_data_seed{a.seed}.csv";label="label_id";pred="predicted_label_id";prefix="shared_dim_"
  else:
   file=d/"reviewer15_probe_data"/f"{method.lower()}_client3_{split}_probe_data_seed{a.seed}.csv";label="y_true";pred="y_pred";prefix="embedding_"
  frame=pd.read_csv(file).set_index("sample_index")
  if frame.index.has_duplicates or set(frame.index)!=set(ids[split]):raise ValueError(f"{method}: {split} sample IDs differ")
  frame=frame.loc[ids[split]]
  y=frame[label].to_numpy(dtype=int)
  if not np.array_equal(y,manifest.loc[ids[split],"local_label_id"].to_numpy()):raise ValueError(f"{method}: labels differ")
  x=frame[[c for c in frame if c.startswith(prefix)]].to_numpy()
  if x.shape[1]!=8 or not np.isfinite(x).all():raise ValueError("Unexpected embeddings")
  return x,y,frame[pred].to_numpy(dtype=int)
 train,yt,_=read("train");test,y,full=read("test")
 model=make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=1000,random_state=a.seed))
 model.fit(train,yt);pred=model.predict(test);labels=np.arange(len(meta["class_names"]))
 pos=np.arange(len(y))
 if len(pos)>2000:pos,_=train_test_split(pos,train_size=2000,random_state=SPLIT_SEED,stratify=y)
 summary.append(dict(method=method,seed=a.seed,train_count=len(yt),test_count=len(y),full_model_macro_f1=f1_score(y,full,labels=labels,average="macro",zero_division=0),linear_probe_macro_f1=f1_score(y,pred,labels=labels,average="macro",zero_division=0),silhouette_8d=silhouette_score(test[pos],y[pos]),silhouette_n=len(pos)))
 for model_name,pp in (("full_model",full),("linear_probe",pred)):
  precision,recall,f1,support=precision_recall_fscore_support(y,pp,labels=labels,zero_division=0)
  per.extend(dict(method=method,class_name=meta["class_names"][i],model=model_name,precision=precision[i],recall=recall[i],f1=f1[i],support=support[i]) for i in labels)
  pd.DataFrame(confusion_matrix(y,pp,labels=labels),index=meta["class_names"],columns=meta["class_names"]).to_csv(out/f"{method}_{model_name}_confusion.csv")
pd.DataFrame(summary).to_csv(out/"matched_linear_probe.csv",index=False);pd.DataFrame(per).to_csv(out/"matched_classwise_metrics.csv",index=False);print(pd.DataFrame(summary).to_string(index=False))
