#!/usr/bin/env python3
"""Produce deterministic row-ID hashes for the common 70/15/15 split."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
CLASSES = ['BENIGN','DoS Hulk','DDoS','PortScan','DoS GoldenEye','FTP-Patator','DoS slowloris','DoS Slowhttptest']
EXCLUDE = {'Attack','source_row_id','Label','binary_label','local_label_id','semantic_label','original_label'}
def sha_ids(ids):
    return hashlib.sha256(np.sort(np.asarray(ids,dtype='<i8')).tobytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',required=True)
    p.add_argument('--split-seed',type=int,default=42)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    results={'split_seed':a.split_seed,'class_names':CLASSES,'clients':{}}
    for i in range(1,10):
        path=Path(a.data_dir)/f'cic2017_client{i:02d}.csv'
        df=pd.read_csv(path,low_memory=False)
        df.columns=df.columns.astype(str).str.replace('\\ufeff','',regex=False).str.strip()
        labels=(df['Attack'].astype(str).str.replace('\\ufeff','',regex=False)
                .str.replace('�','-',regex=False).str.replace(r'\\s+',' ',regex=True).str.strip())
        unexpected=sorted(set(labels)-set(CLASSES))
        if unexpected: raise ValueError(f'{path}: unknown classes {unexpected}')
        y=labels.map({v:k for k,v in enumerate(CLASSES)}).to_numpy(dtype=np.int32)
        features=df.drop(columns=[x for x in EXCLUDE if x in df.columns],errors='ignore').select_dtypes(include=[np.number])
        idx=np.arange(len(df),dtype=np.int64)
        tr,te=train_test_split(idx,test_size=.15,random_state=a.split_seed,stratify=y)
        tr,va=train_test_split(tr,test_size=.15/.85,random_state=a.split_seed,stratify=y[tr])
        results['clients'][f'client{i}']={'file':path.name,'raw_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'rows':len(df),'feature_columns':features.columns.tolist(),'train_sha256':sha_ids(tr),
            'val_sha256':sha_ids(va),'test_sha256':sha_ids(te),
            'n_train':len(tr),'n_val':len(va),'n_test':len(te)}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(results,indent=2))
    print('Saved:',out)
if __name__=='__main__': main()
