"""Immutable, shared split protocol for the nine aligned-label clients with heterogeneous architectures."""
import argparse, hashlib, json, os, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

EXP = Path(__file__).resolve().parent
DATA = Path(os.getenv("DATASET_DIR", str(EXP.parents[1]/"datasets"/"phase_two_datasets"/"ton_iot_10_virtual_clients"))).expanduser().resolve()
SPLITS = Path(os.getenv("SPLIT_DIR", str(EXP/"splits_fixed42"))).resolve()
OUTPUT = Path(os.getenv("RESULTS_ROOT", str(EXP/"results"))).resolve()
SEEDS = [32,123,12,999,308,5,77,45,101,190,17,42,88,202,314,512,777,888,2026,4096,64,256,321,456,567,678,789,1024,2048,3141]
CLASSES = ['Benign','xss','password','injection','ransomware','scanning','backdoor','mitm','ddos','dos']
CLIENTS = [f"client{i}" for i in range(1,10)]
ARCHITECTURES = ["MLP","CNN","LSTM","Transformer","MLP","CNN","LSTM","Transformer","MLP"]
SPLIT_SEED=42
EXPECTED_ROWS=20000
EXCLUDE={"attack","source_row_id","label","binary_label","local_label_id","semantic_label","original_label"}
def dataset_path(client):
    if client not in CLIENTS: raise ValueError(client)
    return DATA/f"ton_iot_client{int(client[6:]):02d}.csv"
def output_dir(method, client):
    return Path(os.environ.get("OUT_DIR", str(OUTPUT/"direct"/method/f"seed_{os.getenv('SEED','123')}"/client))).resolve()
def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()
def read_raw(client):
    path=dataset_path(client)
    if not path.is_file(): raise FileNotFoundError(f"{path} (set DATASET_DIR to full original CSV directory)")
    d=pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    d.columns=d.columns.str.strip()
    if d.columns.duplicated().any(): raise ValueError(f"{path}: duplicate columns")
    if len(d)!=EXPECTED_ROWS: raise ValueError(f"{path}: {len(d)} rows; expected {EXPECTED_ROWS}. Use the full original CSV, not the truncated archive.")
    if "Attack" not in d or "source_row_id" not in d: raise ValueError(f"{path}: missing Attack/source_row_id")
    labels=d.Attack.astype("string").str.strip()
    if labels.isna().any() or set(labels)!=set(CLASSES): raise ValueError(f"{path}: missing/unknown labels: {set(labels)-set(CLASSES)}")
    ids=pd.to_numeric(d.source_row_id,errors="raise")
    if ids.isna().any() or not np.isfinite(ids).all() or (ids%1!=0).any() or ids.duplicated().any(): raise ValueError(f"{path}: invalid/duplicate source_row_id")
    feature_names=[c for c in d if c.lower() not in EXCLUDE]
    x=d[feature_names].apply(pd.to_numeric,errors="raise").replace([np.inf,-np.inf],np.nan).fillna(0)
    if x.shape[1]!=77: raise ValueError(f"{path}: expected 77 numeric features, got {x.shape[1]}")
    y=labels.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int32)
    return path,x, y, ids.to_numpy(dtype=np.int64)
def make_indices(y):
    tr,te=train_test_split(np.arange(len(y)),test_size=round(len(y)*0.15),random_state=SPLIT_SEED,stratify=y)
    tr,va=train_test_split(tr,test_size=round(len(y)*0.15),random_state=SPLIT_SEED,stratify=y[tr])
    for part in (tr,va,te):
        if len(np.unique(y[part])) != len(CLASSES): raise ValueError("Every split must contain all ten labels")
    return tr,va,te
def metadata(client,path,x,y,ids,indices):
    return dict(client=client,dataset=path.name,dataset_sha256=digest(path),split_seed=SPLIT_SEED,classes=CLASSES,features=x.columns.tolist(),rows=len(y),counts={n:len(i) for n,i in zip(("train","val","test"),indices)},split_sha256=hashlib.sha256(np.concatenate([ids[i] for i in indices]).astype("<i8").tobytes()).hexdigest())
def check_all(prepare=False):
    seen=set(); records=[]
    for c in CLIENTS:
        p,x,y,ids=read_raw(c); indices=make_indices(y)
        overlap=seen.intersection(ids)
        if overlap: raise ValueError(f"{c}: {len(overlap)} source_row_id values overlap another client")
        seen.update(ids)
        m=metadata(c,p,x,y,ids,indices); records.append((c,ids,indices,m))
    if len({tuple(m["features"]) for _,_,_,m in records})!=1: raise ValueError("Client schemas differ")
    for c,ids,indices,m in records:
        dest=SPLITS/c
        if prepare and not dest.exists():
            dest.mkdir(parents=True,exist_ok=False)
            np.savez(dest/"indices.npz",train=indices[0],val=indices[1],test=indices[2])
            pd.DataFrame({"source_row_id":np.concatenate([ids[i] for i in indices]),"split":np.repeat(["train","val","test"],[len(i) for i in indices])}).to_csv(dest/"row_manifest.csv",index=False)
            (dest/"metadata.json").write_text(json.dumps(m,indent=2))
        verify(c,m,indices,ids)
        print(c,m["counts"],m["dataset_sha256"][:12],flush=True)
def verify(c,m,indices,ids):
    dest=SPLITS/c
    if not (dest/"metadata.json").exists(): raise FileNotFoundError(f"Missing split manifest {dest}. Run python fixed_protocol.py prepare first.")
    if json.loads((dest/"metadata.json").read_text())!=m: raise ValueError(f"{c}: dataset/split changed; do not reuse old results")
    with np.load(dest/"indices.npz",allow_pickle=False) as z:
        for name,i in zip(("train","val","test"),indices):
            if not np.array_equal(z[name],i): raise ValueError(f"{c}: modified {name} indices")
    a=pd.read_csv(dest/"row_manifest.csv")
    if not np.array_equal(a.source_row_id,np.concatenate([ids[i] for i in indices])) or not np.array_equal(a.split,np.repeat(["train","val","test"],[len(i) for i in indices])): raise ValueError(f"{c}: modified manifest")
def load_data(client,out):
    path,x,y,ids=read_raw(client); ix=make_indices(y); m=metadata(client,path,x,y,ids,ix); verify(client,m,ix,ids)
    X=x.to_numpy(dtype=np.float64); scaler=StandardScaler()
    arrays=[scaler.fit_transform(X[ix[0]])]+[scaler.transform(X[i]) for i in ix[1:]]
    arrays=[(a if ARCHITECTURES[int(client[6:])-1]=="MLP" else a[...,None]).astype(np.float32) for a in arrays]
    if not all(np.isfinite(a).all() for a in arrays): raise ValueError("Nonfinite scaled features")
    ys=[y[i] for i in ix]; classes=np.arange(len(CLASSES))
    cw=dict(zip(map(int,classes),map(float,compute_class_weight(class_weight="balanced",classes=classes,y=ys[0]))))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"fixed_split_metadata.json").write_text(json.dumps(m,indent=2))
    with (out/"fixed_scaler.pkl").open("wb") as f: pickle.dump(scaler,f)
    return (*arrays,*ys,scaler,cw)
def load_client(obj,client,out):
    (obj.X_train,obj.X_val,obj.X_test,obj.y_train,obj.y_val,obj.y_test,obj.scaler,obj.class_weight)=load_data(client,out)
    obj.input_shape=obj.X_train.shape[1:]
    obj.num_classes=len(CLASSES)
    obj.class_names=list(CLASSES)
    obj.class_to_id={name:i for i,name in enumerate(CLASSES)}
    return obj
def check_data_only():
    seen=set(); errors=[]
    for c in CLIENTS:
        try:
            p,x,y,ids=read_raw(c)
            if seen.intersection(ids): raise ValueError("Cross-client source_row_id overlap")
            seen.update(ids); print(c,len(y),"rows; classes:",len(set(y)))
        except Exception as e: errors.append(str(e)); print("ERROR",c,e)
    if errors: raise SystemExit("Dataset check failed. Replace incomplete or incorrect originals before training.")
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("command",choices=["check-data","prepare","verify"]);cmd=a.parse_args().command
    if cmd=="check-data":check_data_only()
    else:check_all(cmd=="prepare")
