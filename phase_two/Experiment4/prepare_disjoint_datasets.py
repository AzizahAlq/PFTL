#!/usr/bin/env python3
"""Rebuild the revised Experiment 4: 1,000 distinct rows per local class."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
import fixed_protocol as fp

SAMPLE_SEED=42
N=1000

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--output-dir',type=Path,required=True)
    args=a.parse_args(); src=args.source.expanduser().resolve(); dst=args.output_dir.expanduser().resolve()
    if dst.exists(): raise FileExistsError(f'Use a new output directory: {dst}')
    raw=pd.read_csv(src,low_memory=False);raw.columns=raw.columns.str.strip()
    if len(raw)!=200000 or 'Label' not in raw or raw.columns.duplicated().any(): raise ValueError('Expected the recovered 200,000-row CIC-IDS-2017 raw CSV')
    features=[c for c in raw if c!='Label']
    if len(features)!=78 or any(not pd.api.types.is_numeric_dtype(raw[c]) for c in features): raise ValueError('Expected 78 numeric source features')
    if raw.Label.isna().any(): raise ValueError('Missing source labels')
    if raw.duplicated(subset=features).any(): raise ValueError('Duplicate feature rows in source; review before constructing a new experiment')
    labels=raw.Label.astype(str).str.strip(); counts=labels.value_counts().to_dict()
    rng=np.random.default_rng(SAMPLE_SEED)
    benign=np.flatnonzero(labels.to_numpy()=='BENIGN')
    if len(benign)<len(fp.CLIENTS)*N: raise ValueError('Insufficient unique BENIGN rows')
    benign=rng.choice(benign,size=len(fp.CLIENTS)*N,replace=False)
    records=[];mapping=[];assignment=[];manifest=[];all_ids=[]; clients=[]
    for i,c in enumerate(fp.CLIENTS):
        cid=f'client{i+1:02d}'; classes=fp.LOCAL_LABELS[c]; gids=fp.GLOBAL_IDS[c]; arch=fp.ARCHITECTURES[i]
        selected=[benign[i*N:(i+1)*N]]
        for label in classes[1:]:
            pool=np.flatnonzero(labels.to_numpy()==label)
            if len(pool)<N: raise ValueError(f'{label}: only {len(pool)} available')
            selected.append(rng.choice(pool,size=N,replace=False))
        ids=rng.permutation(np.concatenate(selected));all_ids.extend(ids.tolist())
        d=raw.iloc[ids].copy().reset_index(drop=True);d['source_row_id']=ids;d['Label']=d['Label'].astype(str).str.strip()
        assert len(d)==3*N and d.Label.value_counts().to_dict()=={v:N for v in classes}
        clients.append((cid,d));records.append(dict(client=cid,architecture=arch,benign_label=classes[0],attack_1=classes[1],attack_2=classes[2],benign_samples=N,attack_1_samples=N,attack_2_samples=N,total_samples=3*N,csv_path=cid+'.csv'))
        for lid,(label,gid) in enumerate(zip(classes,gids)):
            row=dict(client=cid,architecture=arch,label=label,global_class_id=gid,label_type='shared_benign' if lid==0 else 'client_unique_attack');assignment.append(row);mapping.append(dict(client=cid,architecture=arch,local_class_id=lid,global_class_id=gid,label=label,label_type=row['label_type']))
        manifest.extend(dict(client=cid,source_row_id=int(row),label=label) for row,label in zip(ids,d.Label))
    assert len(set(all_ids))==len(all_ids)==15000
    dst.mkdir(parents=True,exist_ok=False)
    for cid,d in clients:
        p=dst/(cid+'.csv');d.to_csv(p,index=False);print(cid,len(d),d.Label.value_counts().to_dict(),flush=True)
    pd.DataFrame(records).to_csv(dst/'client_manifest.csv',index=False)
    pd.DataFrame(assignment).to_csv(dst/'client_label_assignment.csv',index=False)
    pd.DataFrame(mapping).to_csv(dst/'client_local_global_label_map.csv',index=False)
    pd.DataFrame({'global_class_id':range(len(fp.CLASSES)),'label':fp.CLASSES}).to_csv(dst/'global_label_map.csv',index=False)
    pd.DataFrame(manifest).to_csv(dst/'source_row_manifest.csv',index=False)
    meta=dict(source=src.name,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),source_rows=len(raw),sampling_seed=SAMPLE_SEED,split_seed=fp.SPLIT_SEED,samples_per_class=N,total=15000,unique_source_rows=len(set(all_ids)),source_label_counts={k:int(v) for k,v in counts.items()},sampling='without replacement; globally distinct BENIGN selections; row IDs are zero-based in the original CSV')
    meta['client_sha256']={cid:hashlib.sha256((dst/(cid+'.csv')).read_bytes()).hexdigest() for cid,_ in clients}
    (dst/'construction_audit.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f'Created {dst}; all 15,000 selected source rows are distinct.')

if __name__=='__main__': main()
