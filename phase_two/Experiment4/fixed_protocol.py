"""Experiment 4: fixed, auditable local three-class splits."""
import argparse, hashlib, json, os, pickle, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

EXP=Path(__file__).resolve().parent
DATA=Path(os.getenv("DATASET_DIR",str(EXP.parents[1]/"datasets/phase_two_datasets/DISJOINT_ATTACK-LABEL_dataset_1000"))).expanduser().resolve()
SPLITS=Path(os.getenv("SPLIT_DIR",str(EXP/"splits_revised1000_fixed42"))).resolve()
OUTPUT=Path(os.getenv("RESULTS_ROOT",str(EXP/"results_revised1000"))).resolve()
SEEDS=[32,123,12,999,308,5,77,45,101,190,17,42,88,202,314,512,777,888,2026,4096,64,256,321,456,567,678,789,1024,2048,3141]
CLIENTS=[f"client{i}" for i in range(1,6)]
ARCHITECTURES=["MLP","CNN","LSTM","Transformer","MLP"]
CLASSES=["BENIGN","DDoS","PortScan","Bot","FTP-Patator","SSH-Patator","DoS Hulk","DoS GoldenEye","DoS slowloris","DoS Slowhttptest","Web Attack - Brute Force"]
GLOBAL_IDS={c:[0,2*i+1,2*i+2] for i,c in enumerate(CLIENTS)}
LOCAL_LABELS={c:[CLASSES[i] for i in ids] for c,ids in GLOBAL_IDS.items()}
SPLIT_SEED=42
EXCLUDE={"label","_local_label","_global_label","local_label_id","global_label_id","global_class_id","local_class_id","source_row_id","semantic_label","original_label","binary_label","attack","class","target"}
def dataset_path(c):return DATA/f"client{int(c[6:]):02d}.csv"
def local_mapping(c):return dict(zip(LOCAL_LABELS[c],range(3)))
def global_mapping(c):return dict(zip(LOCAL_LABELS[c],GLOBAL_IDS[c]))
def read_raw(c):
    p=dataset_path(c)
    if not p.is_file():raise FileNotFoundError(f"{p}: set DATASET_DIR to the original CSV directory")
    d=pd.read_csv(p,encoding="utf-8-sig",low_memory=False)
    d.columns=d.columns.str.strip()
    if d.columns.duplicated().any():raise ValueError(f"{c}: duplicate column names")
    if len(d)!=3000:raise ValueError(f"{c}: {len(d)} rows, expected 3000; use full original CSV")
    if "source_row_id" not in d: raise ValueError(f"{c}: missing source_row_id; use revised dataset builder")
    source_ids=pd.to_numeric(d.source_row_id,errors="raise")
    if source_ids.isna().any() or not np.isfinite(source_ids).all() or (source_ids%1!=0).any() or source_ids.duplicated().any() or (source_ids<0).any(): raise ValueError(f"{c}: invalid or duplicate source row IDs")
    labels=[col for col in d if col.lower()=="label"]
    if len(labels)!=1:raise ValueError(f"{c}: expected one Label column")
    y=d[labels[0]].astype("string").str.strip().map(local_mapping(c))
    if y.isna().any() or y.value_counts().sort_index().tolist()!=[1000,1000,1000]:raise ValueError(f"{c}: expected 1000 rows of each of {LOCAL_LABELS[c]}")
    x=d[[col for col in d if col.lower() not in EXCLUDE]].apply(pd.to_numeric,errors="raise").replace([np.inf,-np.inf],np.nan)
    # The original disjoint dataset header has 78 traffic features.
    if x.shape[1]!=78:raise ValueError(f"{c}: expected 78 traffic features, found {x.shape[1]}")
    return p,x,y.to_numpy(dtype=np.int32)
def indices(y):
    tr,tmp=train_test_split(np.arange(len(y)),test_size=.30,random_state=42,stratify=y)
    va,te=train_test_split(tmp,test_size=.5,random_state=42,stratify=y[tmp])
    ix=(tr,va,te)
    assert all(np.bincount(y[i],minlength=3).tolist()==[n]*3 for i,n in zip(ix,(700,150,150)))
    assert len(np.unique(np.concatenate(ix)))==len(y)
    return ix
def metadata(c,p,x,y,ix):
    return dict(client=c,dataset=p.name,dataset_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),split_seed=42,local_classes=LOCAL_LABELS[c],global_ids=GLOBAL_IDS[c],features=x.columns.tolist(),rows=len(y),counts=dict(zip(("train","val","test"),map(len,ix))),split_sha256=hashlib.sha256(np.concatenate(ix).astype("<i8").tobytes()).hexdigest())
def manifest(y,ix):
    rows=np.concatenate(ix)
    return pd.DataFrame(dict(row_index=rows,split=np.repeat(["train","val","test"],list(map(len,ix))),local_id=y[rows]))
def verify(c,m,y,ix):
    dest=SPLITS/c
    if json.loads((dest/"metadata.json").read_text())!=m:raise ValueError(f"{c}: dataset/split changed; start new results and split directories")
    with np.load(dest/"indices.npz",allow_pickle=False) as z:
        for n,i in zip(("train","val","test"),ix):
            if not np.array_equal(z[n],i):raise ValueError(f"{c}: indices changed")
    if not pd.read_csv(dest/"row_manifest.csv").equals(manifest(y,ix).astype({"local_id":"int64"})):raise ValueError(f"{c}: row manifest changed")
def check_all(prepare=False,data_only=False):
    items=[];seen=set()
    for c in CLIENTS:
        p,x,y=read_raw(c)
        source_ids=set(pd.read_csv(p,usecols=["source_row_id"]).source_row_id.astype(int))
        if seen.intersection(source_ids): raise ValueError(f"{c}: source row overlap between clients")
        seen.update(source_ids)
        ix=indices(y);m=metadata(c,p,x,y,ix);items.append((c,m,y,ix))
    if len({tuple(m["features"]) for _,m,_,_ in items})!=1:raise ValueError("Client feature schema mismatch")
    for c,m,y,ix in items:
        dest=SPLITS/c
        if not data_only:
            if prepare and not dest.exists():
                dest.mkdir(parents=True)
                np.savez(dest/"indices.npz",train=ix[0],val=ix[1],test=ix[2])
                manifest(y,ix).to_csv(dest/"row_manifest.csv",index=False)
                (dest/"metadata.json").write_text(json.dumps(m,indent=2))
            verify(c,m,y,ix)
        print(c, LOCAL_LABELS[c],m["counts"],m["dataset_sha256"][:12],flush=True)
def load_data(c,out):
    p,x,y=read_raw(c);ix=indices(y);m=metadata(c,p,x,y,ix);verify(c,m,y,ix)
    a=x.to_numpy(dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        med=np.nanmedian(a[ix[0]],axis=0)
    med=np.where(np.isfinite(med),med,0)
    arrays=[np.where(np.isnan(a[i]),med,a[i]) for i in ix]
    scaler=StandardScaler().fit(arrays[0])
    arrays=[scaler.transform(v).astype(np.float32) for v in arrays]
    if not all(np.isfinite(v).all() for v in arrays):raise ValueError("Nonfinite scaled data")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"fixed_split_metadata.json").write_text(json.dumps(m,indent=2))
    with (out/"fixed_preprocessing.pkl").open("wb") as f:pickle.dump(dict(medians=med,scaler=scaler),f)
    (out/"label_mapping.json").write_text(json.dumps(dict(local_mapping=local_mapping(c),global_semantic_mapping=global_mapping(c)),indent=2))
    return (*arrays,*(y[i] for i in ix),scaler)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=["check-data","prepare","verify"]);a=p.parse_args()
    check_all(a.command=="prepare",a.command=="check-data")

def output_dir(method,client):
    return Path(os.environ.get("OUT_DIR",str(OUTPUT/"direct"/method/client))).resolve()
