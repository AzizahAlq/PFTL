#!/usr/bin/env python3
"""Map recovered raw CSVs into the existing Experiment 1 61-class protocol.

Do not overwrite any source, existing mapped file or fixed split. All records must
have a recognized source label; no dropping, sampling, or fabricated records.
"""
import argparse
import json
import os
from pathlib import Path
import pandas as pd
import numpy as np
import fixed_protocol as fp

RAW = [
    ('D1_CIC-ToN-IoT_new.csv', 'Attack'),
    ('D2_cic_iot_2023_200k_keep_selected_new.csv', 'Label'),
    ('D3_UNSW_NB15_ALL_MERGED_final.csv', 'attack_cat'),
    ('D4_Merged_ALL_CIC_IDS_2017_TOTAL_200K.csv', 'Label'),
    ('D5_CIC-BCCC-NRC_2024_Balanced_Final.csv', 'Label'),
    ('D6_CIC_IOT_IDAD_2024_Balanced_Final.csv', 'Label'),
]
ALIASES = fp.EXP / 'config/source_label_aliases.json'


def normalize(value, client):
    text = str(value).strip().lower().replace('_', ' ').replace('-', ' ')
    if client not in ('client1', 'client3'):
        text = text.replace('/', ' ')
    return ' '.join(text.split())


def map_one(i, raw_dir, out_dir):
    client = f'client{i}'
    name, label = RAW[i-1]
    src, dst = raw_dir / name, out_dir / fp.FILES[i-1]
    audit = out_dir / f'{client}_mapping_audit.json'
    if not src.is_file():
        raise FileNotFoundError(f'{client}: missing full raw CSV {src}')
    if src.resolve() == dst.resolve() or dst.exists() or audit.exists():
        raise FileExistsError(f'{client}: refusing to overwrite {dst} or {audit}; use a fresh output directory')
    with src.open('rb') as f:
        if src.stat().st_size == 0:
            raise ValueError(f'{client}: empty source')
        f.seek(-1, os.SEEK_END)
        if f.read(1) not in (b'\n', b'\r'):
            raise ValueError(f'{client}: source has no terminal newline; verify it is complete before mapping')
    if src.stat().st_size in (262144, 786432):
        raise ValueError(f'{client}: source matches a known truncated byte length')
    df = pd.read_csv(src, low_memory=False)
    df.columns = df.columns.astype(str).str.replace('\ufeff', '', regex=False).str.strip()
    if df.columns.duplicated().any():
        raise ValueError(f'{client}: duplicate columns')
    if label not in df:
        raise ValueError(f'{client}: expected original label column {label}; found {df.columns.tolist()}')
    if label == 'Label' and 'Attack Name' in df and not df['Attack Name'].equals(df[label]):
        raise ValueError(f'{client}: ambiguous source label columns Label and Attack Name')
    if df[label].isna().any() or df[label].astype(str).str.strip().eq('').any():
        raise ValueError(f'{client}: missing original labels; no rows silently removed')
    mapping = json.loads(fp.MAPPING.read_text())[client]['local_to_global']
    global_map = json.loads(fp.SERVER_MAPPING.read_text())['global_id_to_semantic']
    aliases = json.loads(ALIASES.read_text())[client]
    # Normalize both the approved aliases and input values consistently.
    normalized_aliases = {}
    for k, v in aliases.items():
        key = normalize(k, client)
        if key in normalized_aliases and normalized_aliases[key] != v:
            raise ValueError(f'{client}: conflicting alias {k}')
        normalized_aliases[key] = v
    classes = {v['semantic_label']: int(k) for k,v in mapping.items()}
    globals_ = {v['semantic_label']: int(v['global_id']) for v in mapping.values()}
    if any(global_map[str(g)] != name for name,g in globals_.items()):
        raise ValueError(f'{client}: global map mismatch')
    semantic = df[label].map(lambda x: normalize(x, client)).map(normalized_aliases)
    if semantic.isna().any():
        raise ValueError(f'{client}: unmapped original labels: {df.loc[semantic.isna(),label].value_counts().to_dict()}')
    observed = set(semantic)
    if observed != set(classes):
        raise ValueError(f'{client}: missing={sorted(set(classes)-observed)}, unexpected={sorted(observed-set(classes))}')
    for c in ('original_label','semantic_label','local_label_id','global_label_id'):
        if c in df:
            raise ValueError(f'{client}: input already includes mapped column {c}; use original CSV')
    df['original_label'] = df[label].astype(str)
    df['semantic_label'] = semantic
    df['local_label_id'] = semantic.map(classes).astype(np.int32)
    df['global_label_id'] = semantic.map(globals_).astype(np.int32)
    first = ['original_label','semantic_label','local_label_id','global_label_id']
    df = df[first + [c for c in df if c not in first]]
    # Fail before writing if the fixed stratified split cannot represent all classes.
    tr, va, te, co = fp.expected_indices(df.local_label_id.to_numpy())
    feature_columns = list(fp.features(df).columns)
    out_dir.mkdir(parents=True, exist_ok=True)
    temp = dst.with_suffix('.csv.tmp')
    if temp.exists(): raise FileExistsError(temp)
    df.to_csv(temp, index=False)
    # Re-read labels to confirm the complete serialized dataset; reject partial writes.
    check = pd.read_csv(temp, usecols=first, low_memory=False)
    if len(check) != len(df) or not np.array_equal(check.local_label_id.to_numpy(), df.local_label_id.to_numpy()) or not np.array_equal(check.global_label_id.to_numpy(), df.global_label_id.to_numpy()) or not np.array_equal(check.semantic_label.to_numpy(), df.semantic_label.to_numpy()):
        raise ValueError(f'{client}: serialized labels differ')
    meta = dict(client=client, source=name, source_sha256=fp.sha(src), source_bytes=src.stat().st_size,
                mapped_file=dst.name, mapped_sha256=fp.sha(temp), mapped_bytes=temp.stat().st_size,
                source_label_column=label, rows=len(df), removed_rows=0, local_classes=len(classes),
                global_semantic_classes=len(global_map), feature_columns=feature_columns,
                counts_by_semantic_label={str(k):int(v) for k,v in semantic.value_counts().items()},
                fixed_split_seed=fp.SPLIT_SEED, train=len(tr),validation=len(va),test=len(te),common=len(co),
                mapping_sha256=fp.sha(fp.MAPPING),global_mapping_sha256=fp.sha(fp.SERVER_MAPPING),
                aliases_sha256=fp.sha(ALIASES))
    temp.rename(dst)
    audit.write_text(json.dumps(meta,indent=2)+'\n')
    print(f'{client}: {len(df):,} rows; {len(classes)} classes; {len(feature_columns)} numeric features; train/val/test={len(tr):,}/{len(va):,}/{len(te):,}; removed=0',flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--clients',type=int,nargs='+',choices=range(1,7),default=list(range(1,7)))
    a=p.parse_args()
    raw_dir=a.raw_dir.expanduser().resolve();out_dir=a.output_dir.expanduser().resolve()
    if raw_dir == out_dir: p.error('Separate raw and mapped directories are required')
    for i in sorted(set(a.clients)):
        map_one(i,raw_dir,out_dir)
    print(f'Mapped data and audits: {out_dir}',flush=True)

if __name__=='__main__': main()
