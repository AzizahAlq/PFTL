#!/usr/bin/env python3
"""Collect only completed seed/client final-test results; never synthesize missing rows."""
import argparse
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
FIELDS = {'acc':'Accuracy','prec_macro':'Precision_Macro','rec_macro':'Recall_Macro','f1_macro':'F1_Macro','prec_weighted':'Precision_Weighted','rec_weighted':'Recall_Weighted','f1_weighted':'F1_Weighted'}
SEEDS = [32,123,12,999,308,5,77,45,101,190,17,42,88,202,314,512,777,888,2026,4096,64,256,321,456,567,678,789,1024,2048,3141]

def collect(base=BASE):
    rows=[]
    for seed in SEEDS:
        seed_dir=base/'results_30seeds'/f'seed_{seed}'
        if not (seed_dir/'SUCCESS').exists():
            continue
        batch=[]
        for client in range(1,7):
            fp=seed_dir/'logs'/'fedclassavg_clf_only'/f'client{client}_metrics.csv'
            if not fp.exists(): break
            df=pd.read_csv(fp)
            df=df[(df['phase']=='final') & (pd.to_numeric(df['seed'],errors='coerce')==seed)]
            if len(df)!=1: break
            x=df.iloc[0]
            record={'Seed':seed,'Client':f'C{client}','Dataset':x['dataset'],'Method':'FedClassAvg'}
            record.update({v:float(x[k]) for k,v in FIELDS.items()})
            record.update({k:int(x[k]) for k in ('tn','fp','fn','tp')})
            batch.append(record)
        if len(batch)==6: rows.extend(batch)
        else: print(f'WARNING: seed {seed} marked SUCCESS but final results incomplete; excluded')
    cols=['Seed','Client','Dataset','Method',*FIELDS.values(),'tn','fp','fn','tp']
    out=base/'fedclassavg_all_30_seeds.csv'
    pd.DataFrame(rows,columns=cols).to_csv(out,index=False)
    print(f'Saved {out}: {len(rows)} rows, {len(rows)//6} complete seeds')

if __name__=='__main__': collect()
