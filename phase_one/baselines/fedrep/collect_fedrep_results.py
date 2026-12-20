#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
SEEDS=[32,123,12,999,308,5,77,45,101,190,17,42,88,202,314,512,777,888,2026,4096,64,256,321,456,567,678,789,1024,2048,3141]
METHOD='fedrep_repr_shared_head_private'
COLS='timestamp method dataset seed client round phase acc prec_macro rec_macro f1_macro prec_weighted rec_weighted f1_weighted prec0 rec0 f10 prec1 rec1 f11 tn fp fn tp'.split()
def collect(rounds=8):
    all_rows=[]; issues=[]; complete=[]
    for seed in SEEDS:
        rows=[]; valid=True
        for i in range(1,7):
            client=f'client{i}'
            path=ROOT/'results_30seeds'/f'seed_{seed}'/'logs'/METHOD/f'{client}_metrics.csv'
            try:
                if not path.exists(): raise ValueError('missing file')
                df=pd.read_csv(path)
                missing=set(COLS)-set(df.columns)
                if missing: raise ValueError(f'missing columns: {sorted(missing)}')
                subset=df[(df.phase.astype(str).str.strip()=='final') & (pd.to_numeric(df.seed,errors='coerce')==seed) & (pd.to_numeric(df['round'],errors='coerce')==rounds) & (df.client==client) & (df.method==METHOD)]
                if len(subset)!=1: raise ValueError(f'expected one final row at round {rounds}, found {len(subset)}')
                rows.append(subset[COLS])
            except Exception as exc:
                valid=False; issues.append(dict(seed=seed,client=client,issue=str(exc),path=str(path)))
        if valid:
            complete.append(seed); all_rows.extend(rows)
    result=pd.concat(all_rows,ignore_index=True) if all_rows else pd.DataFrame(columns=COLS)
    if len(result):
        result['_client']=result.client.str.extract(r'(\d+)').astype(int)
        result=result.sort_values(['seed','_client']).drop(columns='_client')[COLS]
    result.to_csv(ROOT/'fedrep_all_30_seeds.csv',index=False)
    pd.DataFrame(issues,columns=['seed','client','issue','path']).to_csv(ROOT/'fedrep_collection_issues.csv',index=False)
    print(f'FedRep: {len(result)} rows, {len(complete)} complete seeds; {len(issues)} issues')
    return complete
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--rounds',type=int,default=8);args=parser.parse_args();collect(args.rounds)
