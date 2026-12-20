"""Immutable, dataset-bound protocol for Experiment 1 (all six implemented methods)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import sklearn

EXP = Path(__file__).resolve().parent
PROJECT = EXP.parents[1]
DATA = Path(os.environ.get("DATASET_DIR", PROJECT / "datasets/phase_two_datasets")).expanduser().resolve()
OUTPUT = Path(os.environ.get("RESULTS_ROOT", EXP / "results_fixed_split42")).expanduser().resolve()
SPLITS = Path(os.environ.get("SPLIT_DIR", EXP / "splits_fixed42")).expanduser().resolve()
SPLIT_SEED = 42
SEEDS = [32,123,12,999,308,5,77,45,101,190,17,42,88,202,314,512,777,888,2026,4096,64,256,321,456,567,678,789,1024,2048,3141]
FILES = ["D1_CIC-ToN-IoT_FedProto_mapped.csv","D2_CIC-IoT-2023_FedProto_mapped.csv","D3_UNSW-NB15_FedProto_mapped.csv","D4_CIC-IDS-2017_FedProto_mapped.csv","D5_CIC-BCCC-NRC-2024_FedProto_mapped.csv","D6_CIC-IoT-IDAD-2024_FedProto_mapped.csv"]
EXCLUDE = {"label","attack","attack_cat","binary_label","local_label","local_label_id","semantic_label","original_label","id","__original_row_id__","global_id","global_label_id","global_label","original_csv_row_id"}
MAPPING = EXP / "config/client_local_to_global_ids.json"
SERVER_MAPPING = EXP / "config/global_semantic_labels.json"
_cache = {}
def dataset_path(client):
    return DATA / FILES[int(str(client).replace("client",""))-1]
def default_output(method, client, seed, variant=None):
    return OUTPUT / method / f"seed_{seed}" / (client if not variant else f"{client}_{variant}")
def sha(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()
def features(df):
    # Same numeric columns and zero replacement across all baselines. Exclude every label/ID.
    cols = [c for c in df.columns if c.lower().strip() not in EXCLUDE and not c.lower().startswith("unnamed:")]
    x = df[cols].select_dtypes(include=[np.number]).copy().replace([np.inf,-np.inf],np.nan).fillna(0.0)
    if not len(x.columns): raise ValueError("No numeric features")
    if not np.isfinite(x.to_numpy(dtype=np.float32)).all(): raise ValueError("Non-finite float32 features")
    return x
def load_raw(client, path):
    path = Path(path).resolve()
    if path != dataset_path(client).resolve(): raise ValueError(f"Use the shared mapped dataset for {client}: {dataset_path(client)}")
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.astype(str).str.replace("\ufeff","",regex=False).str.strip()
    if df.columns.duplicated().any(): raise ValueError("Duplicate columns")
    if df[["local_label_id","semantic_label"]].isna().any().any(): raise ValueError(f"{client}: missing mapped labels; refusing silent filtering")
    v=pd.to_numeric(df.local_label_id,errors="raise").to_numpy()
    if not np.isfinite(v).all() or not (v == np.floor(v)).all(): raise ValueError("Non-integer label IDs")
    y=v.astype(np.int64)
    entries=json.loads(MAPPING.read_text())[client]["local_to_global"]
    classes=[entries[str(i)]["semantic_label"] for i in range(len(entries))]
    if sorted(np.unique(y).tolist())!=list(range(len(classes))): raise ValueError(f"{client}: local classes differ from mapping")
    if not np.array_equal(df.semantic_label.astype(str).str.strip().to_numpy(),np.asarray(classes)[y]): raise ValueError(f"{client}: semantic-label mapping mismatch")
    if "global_label_id" in df:
        g = pd.to_numeric(df.global_label_id, errors="raise").to_numpy()
        expected_global = np.asarray([entries[str(i)]["global_id"] for i in range(len(classes))])[y]
        if not np.array_equal(g, expected_global):
            raise ValueError(f"{client}: global-label IDs differ from the fixed semantic mapping")
    df["semantic_label"]=df.semantic_label.astype(str).str.strip()
    df["local_label_id"]=y
    return df,y,classes
def expected_indices(y):
    idx=np.arange(len(y))
    tv,te=train_test_split(idx,test_size=.15,random_state=SPLIT_SEED,stratify=y)
    tr,va=train_test_split(tv,test_size=.15/.85,random_state=SPLIT_SEED,stratify=y[tv])
    for arr in (tr,va,te):
        if set(y[arr])!=set(y): raise ValueError("Not every class is present in each partition")
    pos=np.arange(len(te))
    if len(pos)>5000:
        pos,_=train_test_split(pos,train_size=5000,random_state=SPLIT_SEED,stratify=y[te])
    return tr,va,te,np.sort(pos)
def prepare(client):
    path=dataset_path(client)
    df,y,classes=load_raw(client,path)
    tr,va,te,co=expected_indices(y)
    dst=SPLITS/client
    if dst.exists():
        verify(client,path,df,y,classes)
        print(f"{client}: verified existing split")
        return
    dst.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(dst/"indices.npz",train=tr,val=va,test=te,common=co)
    meta=dict(split_seed=SPLIT_SEED,dataset=path.name,dataset_sha256=sha(path),mapping_sha256=sha(MAPPING),indices_sha256=sha(dst/"indices.npz"),rows=len(y),feature_columns=list(features(df).columns),class_names=classes,train=len(tr),validation=len(va),test=len(te),representation=len(co),sklearn=sklearn.__version__)
    split=np.empty(len(y),dtype=object); split[tr]="train";split[va]="validation";split[te]="test"
    pd.DataFrame(dict(original_csv_row_id=np.arange(len(y)),split=split,local_label_id=y,semantic_label=df.semantic_label,common_5000=np.isin(np.arange(len(y)),te[co]))).to_csv(dst/"split_manifest.csv",index=False)
    (dst/"metadata.json").write_text(json.dumps(meta,indent=2))
    print(client, "rows=",len(y),"train/val/test=",len(tr),len(va),len(te),"features=",len(meta["feature_columns"]))
def verify(client,path,df,y,classes):
    dst=SPLITS/client
    meta=json.loads((dst/"metadata.json").read_text())
    if meta["split_seed"]!=SPLIT_SEED or meta["dataset_sha256"]!=sha(path) or meta["mapping_sha256"]!=sha(MAPPING) or meta["indices_sha256"]!=sha(dst/"indices.npz"): raise ValueError(f"{client}: split/dataset/mapping identity changed; use fresh split directory")
    if meta["class_names"]!=classes or meta["feature_columns"]!=list(features(df).columns) or meta["rows"]!=len(y): raise ValueError("Schema differs")
    with np.load(dst/"indices.npz") as values: tr,va,te,co=(values[k].copy() for k in ("train","val","test","common"))
    allrows=np.concatenate([tr,va,te])
    if not np.array_equal(np.sort(allrows),np.arange(len(y))) or not np.array_equal(np.unique(co),co) or np.any(co<0) or np.any(co>=len(te)): raise ValueError("Invalid partition or representation indices")
    if (len(tr),len(va),len(te),len(co))!=(meta["train"],meta["validation"],meta["test"],meta["representation"]): raise ValueError("Split size mismatch")
    return meta,(tr,va,te,co)
def read_frame(client,path,out_dir):
    df,y,classes=load_raw(client,path)
    meta,parts=verify(client,path,df,y,classes)
    _cache[client]=(y,classes,parts)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    (out/"fixed_split_metadata.json").write_text(json.dumps(meta,indent=2))
    return df
def encode(encoder,df,client):
    y,classes,_=_cache[client]
    if not np.array_equal(df.local_label_id.to_numpy(),y): raise ValueError("Rows changed before encoding")
    encoder.classes_=np.asarray(classes)
    return y.copy()
def partition(client,stage,*arrays,stratify):
    y,_,(tr,va,te,co)=_cache[client]
    tv=np.concatenate([tr,va])
    if stage=="test": a,b,labels=tv,te,y
    elif stage=="validation": a,b,labels=np.arange(len(tr)),np.arange(len(tr),len(tv)),y[tv]
    elif stage=="common":
        a,b,labels=co,np.setdiff1d(np.arange(len(te)),co),y[te]
    else: raise ValueError(stage)
    if not np.array_equal(np.asarray(stratify),labels): raise ValueError(f"{client}: {stage} label alignment changed")
    result=[]
    for x in arrays:
        x=np.asarray(x)
        if len(x)!=len(labels): raise ValueError("Partition array length mismatch")
        result.extend([x[a],x[b]])
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["prepare","verify"]);p.add_argument("--clients",nargs="+",type=int,default=list(range(1,7)));args=p.parse_args()
    for i in args.clients:
        client=f"client{i}"
        if args.command=="prepare": prepare(client)
        else:
            path=dataset_path(client);df,y,classes=load_raw(client,path);meta,_=verify(client,path,df,y,classes);print(client,meta["rows"],meta["train"],meta["validation"],meta["test"],meta["dataset_sha256"])
if __name__=="__main__":main()
