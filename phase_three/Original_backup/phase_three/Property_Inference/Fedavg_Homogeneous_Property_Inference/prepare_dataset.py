#!/usr/bin/env python3
"""Validate nine CIC-IDS-2017 client CSVs and aligned 8-class label mapping."""
import os,json
from pathlib import Path
import pandas as pd
DATA_DIR=Path(os.getenv("DATA_DIR","/Users/azizahalq/Desktop/PFTL/datasets/phase_three_datasets"))
CLASS_NAMES=["BENIGN","DoS Hulk","DDoS","PortScan","DoS GoldenEye","FTP-Patator","DoS slowloris","DoS Slowhttptest"]
LABEL_CANDIDATES=["Attack","attack","Label","label","Class","class"]
def path_for(i): return DATA_DIR/f"cic2017_client{i:02d}.csv"
def get_labels(df):
    col=next((c for c in LABEL_CANDIDATES if c in df.columns),None)
    if col is None: raise ValueError(f"No label column in {list(df.columns)}")
    values=df[col]
    if pd.api.types.is_numeric_dtype(values) or (values.astype(str).str.fullmatch(r"[0-7]").all()):
        labels=values.astype(int).map(dict(enumerate(CLASS_NAMES)))
    else:
        labels=values.astype(str).str.strip().str.replace(r"\\s+"," ",regex=True)
        labels=labels.replace({"Benign":"BENIGN","benign":"BENIGN","DoS Slowloris":"DoS slowloris"})
    if labels.isna().any() or not set(labels.unique()).issubset(CLASS_NAMES):
        raise ValueError(f"Unrecognized labels in {col}: {sorted(values.astype(str).unique())}")
    return col,labels
def main():
    schema=None;counts={}
    excluded={"source_row_id","binary_label","local_label_id","semantic_label","original_label"}
    for i in range(1,10):
        path=path_for(i)
        if not path.is_file():raise FileNotFoundError(path)
        df=pd.read_csv(path,low_memory=False)
        df.columns=df.columns.astype(str).str.replace("\\ufeff","",regex=False).str.strip()
        label_col,labels=get_labels(df)
        features=df.drop(columns=list((excluded|set(LABEL_CANDIDATES))&set(df.columns))).select_dtypes(include="number").columns.tolist()
        if schema is None:schema=features
        elif schema!=features:raise ValueError(f"Feature mismatch in {path}; expected {len(schema)}, got {len(features)}")
        counts[f"client{i}"]={"rows":len(df),"classes":labels.value_counts().to_dict(),"label_column":label_col}
        print(f"client{i}: {len(df)} rows, {len(features)} features, DDoS={int((labels=='DDoS').sum())}")
    manifest={"dataset_dir":str(DATA_DIR),"class_names":CLASS_NAMES,"feature_columns":schema,"clients":counts}
    out=Path(__file__).resolve().parent/"dataset_manifest.json"
    out.write_text(json.dumps(manifest,indent=2))
    print("Saved",out)
if __name__=="__main__":main()
