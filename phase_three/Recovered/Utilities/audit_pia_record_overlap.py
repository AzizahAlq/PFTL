#!/usr/bin/env python3
"""Audit saved PIA training-index manifests without modifying experiment outputs."""
import argparse, json, re
from pathlib import Path
from collections import defaultdict

METHODS = ('FedAvg', 'FedProto', 'PFTL')

def get_group(path, doc):
    v = doc.get('run_group')
    if v in ('shadow', 'heldout'): return v
    matches = [x for x in path.parts if x in ('shadow', 'heldout')]
    return matches[-1] if matches else None

def get_prop(path, doc):
    v = doc.get('property_value')
    if v in (0, 1, '0', '1'): return int(v)
    matches = [x for x in path.parts if x in ('property_05', 'property_15')]
    return {'property_05':0,'property_15':1}.get(matches[-1]) if matches else None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_PIA_Three_Methods'))
    ap.add_argument('--client',default='client1')
    ap.add_argument('--out',type=Path,default=None)
    args=ap.parse_args()
    report=[]
    manifest_sets={}
    errors=[]
    for method in METHODS:
        base=args.root/method
        if not base.is_dir():
            print(f'[{method}] directory not found: {base}'); errors.append(f'{method}: directory missing');continue
        paths=sorted(base.rglob(f'privacy_partition_{args.client}.json'))
        print(f'[{method}] found {len(paths)} manifests')
        for path in paths:
            try:
                d=json.loads(path.read_text())
                group=get_group(path,d); prop=get_prop(path,d)
                if group is None or prop is None: raise ValueError('missing group or property label')
                ids=d['selected_training_indices']
                ids=[int(x) for x in ids]
                if len(ids)!=len(set(ids)): errors.append(f'duplicate indices within run: {path}')
                if len(ids)!=int(d.get('n_samples',len(ids))):errors.append(f'n_samples mismatch: {path}')
                if len(ids)!=2000:errors.append(f'unexpected record count {len(ids)}: {path}')
                counts=d.get('class_counts',{})
                fraction=d.get('injection_fraction',d.get('DDoS_fraction'))
                if fraction is not None and abs(float(fraction)-(0.05 if prop==0 else 0.15))>1e-8:
                    errors.append(f'wrong property fraction: {path}')
                seed=d.get('seed')
                key=(method,group,prop,str(seed))
                if key in manifest_sets:errors.append(f'duplicate run key: {key}')
                manifest_sets[key]=set(ids)
                report.append(dict(method=method,group=group,property=prop,seed=seed,path=str(path),n=len(ids),class_counts=counts))
            except Exception as e:
                errors.append(f'{path}: {e}')
    print('\n=== WITHIN-METHOD SHADOW VS HELDOUT ===')
    for method in METHODS:
        shadow=set().union(*(s for (m,g,p,seed),s in manifest_sets.items() if m==method and g=='shadow'))
        heldout=set().union(*(s for (m,g,p,seed),s in manifest_sets.items() if m==method and g=='heldout'))
        overlap=shadow & heldout
        print(f'{method:8s} shadow_unique={len(shadow):6d} heldout_unique={len(heldout):6d} overlap={len(overlap):6d}')
        if overlap:errors.append(f'{method}: {len(overlap)} overlapping shadow/heldout training indices')
        if not shadow or not heldout:errors.append(f'{method}: missing shadow or heldout manifests')
    print('\n=== WITHIN-GROUP PROPERTY-CONDITION OVERLAP (EXPECTED/POSSIBLE) ===')
    for method in METHODS:
        for group in ('shadow','heldout'):
            a=set().union(*(s for (m,g,p,seed),s in manifest_sets.items() if m==method and g==group and p==0))
            b=set().union(*(s for (m,g,p,seed),s in manifest_sets.items() if m==method and g==group and p==1))
            print(f'{method:8s} {group:7s} overlap={len(a&b):6d} (does not violate shadow/heldout separation)')
    print('\n=== CROSS-METHOD INDEX COMPARISON ===')
    for group in ('shadow','heldout'):
        for a,b in [('FedAvg','FedProto'),('FedAvg','PFTL'),('FedProto','PFTL')]:
            x=set().union(*(s for (m,g,p,seed),s in manifest_sets.items() if m==a and g==group))
            y=set().union(*(s for (m,g,p,seed),s in manifest_sets.items() if m==b and g==group))
            print(f'{group:7s} {a:8s} vs {b:8s}: index_intersection={len(x&y)}; meaningful ONLY if original training row order is identical')
    print('\n=== AUDIT STATUS ===')
    print(f'Manifests parsed: {len(report)}')
    for e in errors[:40]:print('WARNING:',e)
    if len(errors)>40:print(f'... {len(errors)-40} more warnings')
    if not errors:
        print('PASS: No overlap detected between shadow and heldout selected training indices within each method.')
        print('LIMITATION: This does not prove underlying source-record disjointness unless all manifests index the same original training partition; duplicate source rows can also remain.')
    else:
        print('INCOMPLETE/FAIL: Investigate warnings before claiming record-disjoint partitions.')
    out=args.out or args.root/'pia_record_overlap_audit.json'
    out.write_text(json.dumps({'root':str(args.root),'client':args.client,'manifests':report,'warnings':errors},indent=2)+'\n')
    print('Saved audit:',out)

if __name__=='__main__':main()
