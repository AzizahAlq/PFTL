#!/usr/bin/env python3
"""Recover central per-client CSV files from already saved test predictions (no retraining).
Usage: python recover_standalone_seed_csv.py [--results-dir /path/to/results] [--dry-run]
"""
import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd
from standalone_seed_results import save_seed_results

parser=argparse.ArgumentParser()
parser.add_argument('--results-dir',type=Path,default=Path('/Users/azizahalq/Desktop/PFTL/phase_two/Experiment1/Standalone/results'))
parser.add_argument('--dry-run',action='store_true')
args=parser.parse_args()
found=0; recovered=0
for path in sorted(args.results_dir.rglob('predictions.csv')):
    found+=1
    pstr=str(path).lower()
    m=re.search(r'client[_-]?([1-6])',pstr)
    sm=re.search(r'seed[_-]?(\d+)',pstr)
    if not m or not sm:
        print(f'[SKIP] Cannot determine client/seed from path: {path}');continue
    cid=f'client{m.group(1)}'; seed=int(sm.group(1))
    try:
        df=pd.read_csv(path)
        true_col=next((x for x in ('true_class_id','true_label_id','y_true','true_label','true') if x in df),None)
        pred_col=next((x for x in ('pred_class_id','pred_label_id','y_pred','pred_label','pred') if x in df),None)
        if not true_col or not pred_col:raise ValueError(f'Cannot locate true/pred columns: {list(df.columns)}')
        y_true=df[true_col].to_numpy(); y_pred=df[pred_col].to_numpy()
        mapping_path=path.parent/'class_mapping.csv'
        if mapping_path.exists():
            mapping=pd.read_csv(mapping_path)
            idcol=next((x for x in ('class_id','label_id') if x in mapping),None)
            namecol=next((x for x in ('class_name','label_name') if x in mapping),None)
            if not idcol or not namecol:raise ValueError('class_mapping.csv missing ID/name columns')
            mapping=mapping.sort_values(idcol)
            names=mapping[namecol].astype(str).tolist()
        elif 'true_label_name' in df and 'pred_label_name' in df:
            labels=sorted(set(df[true_col]).union(set(df[pred_col])))
            lookup={}
            for a,b in zip(df[true_col],df['true_label_name']):lookup[int(a)]=str(b)
            for a,b in zip(df[pred_col],df['pred_label_name']):lookup[int(a)]=str(b)
            if labels!=list(range(max(labels)+1)):raise ValueError('Cannot reconstruct complete class mapping')
            names=[lookup[i] for i in labels]
        elif 'true_class_name' in df and 'pred_class_name' in df:
            lookup={}
            for a,b in zip(df[true_col],df['true_class_name']):lookup[int(a)]=str(b)
            for a,b in zip(df[pred_col],df['pred_class_name']):lookup[int(a)]=str(b)
            names=[lookup[i] for i in range(max(lookup)+1)]
        else:
            raise ValueError('Class mapping missing; cannot safely label every confusion-matrix class')
        print(f'[FOUND] {cid} seed={seed}: {len(df)} predictions, {len(names)} classes')
        if not args.dry_run:
            save_seed_results(cid,seed,y_true,y_pred,names)
        recovered+=1
    except Exception as exc:print(f'[ERROR] {path}: {exc}')
print(f'Found {found} prediction files; successfully processed {recovered}.')
