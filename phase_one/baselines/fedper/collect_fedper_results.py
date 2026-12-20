#!/usr/bin/env python3
"""Collect complete six-client final test results, matching FedAvg's 24 columns."""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEEDS = [32,123,12,999,308,5,77,45,101,190,17,42,88,202,314,512,777,888,2026,4096,64,256,321,456,567,678,789,1024,2048,3141]
METHOD = 'fedper_share_all_except_clf'
COLUMNS = ['timestamp','method','dataset','seed','client','round','phase','acc','prec_macro','rec_macro','f1_macro','prec_weighted','rec_weighted','f1_weighted','prec0','rec0','f10','prec1','rec1','f11','tn','fp','fn','tp']

def collect(results_dir, output, rounds=8):
    rows, issues, complete = [], [], []
    for seed in SEEDS:
        seed_rows = []
        for idx in range(1,7):
            client = f'client{idx}'
            path = Path(results_dir)/f'seed_{seed}'/'logs'/METHOD/f'{client}_metrics.csv'
            try:
                if not path.exists():
                    raise FileNotFoundError('Missing metrics file')
                df = pd.read_csv(path)
                missing = set(COLUMNS) - set(df.columns)
                if missing:
                    raise ValueError(f'Missing columns: {sorted(missing)}')
                df['seed'] = pd.to_numeric(df['seed'], errors='coerce')
                df['round'] = pd.to_numeric(df['round'], errors='coerce')
                final = df[(df['phase'].astype(str).str.strip() == 'final') & (df['seed'] == seed) & (df['client'] == client) & (df['method'] == METHOD) & (df['round'] == rounds)]
                if len(final) != 1:
                    raise ValueError(f'Expected 1 final row at round {rounds}; found {len(final)}')
                seed_rows.append(final[COLUMNS].iloc[0].to_dict())
            except Exception as exc:
                issues.append(dict(seed=seed,client=client,issue=str(exc),path=str(path)))
        if len(seed_rows) == 6:
            rows.extend(seed_rows)
            complete.append(seed)
    result = pd.DataFrame(rows, columns=COLUMNS)
    result.to_csv(output,index=False)
    pd.DataFrame(issues,columns=['seed','client','issue','path']).to_csv(ROOT/'fedper_collection_issues.csv',index=False)
    print(f'Saved {output}: {len(result)} rows, {len(complete)} complete seeds (expected 180 rows)')
    return len(complete)

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--results-dir',default=str(ROOT/'results_30seeds'));p.add_argument('--rounds',type=int,default=8)
    args=p.parse_args();collect(args.results_dir, ROOT/'fedper_all_30_seeds.csv', args.rounds)
