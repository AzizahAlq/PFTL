#!/usr/bin/env python3
"""Strict check: 9 clients x 5 attacks, with status and actual JSON/CSV files."""
import argparse, csv, json, math, sys
from pathlib import Path

ATTACKS = {"A0_loss_final_model", "A1_shared_grad_align", "A1_shared_loss_delta", "A1full_grad_align", "A1full_loss_delta"}
AUC_KEYS = ("roc_auc", "auc", "roc_auc_score", "ROC_AUC", "ROC-AUC")

def check(run):
    errors=[]; rows=[]
    for i in range(1,10):
        cid=f"client{i}"; d=run/cid
        paths={
            "training": d/f"{cid}_pftl_final_metrics.csv",
            "status": d/f"{cid}_mia_status.json",
            "json": d/f"{cid}_mia.json",
            "csv": d/f"{cid}_mia_metrics.csv",
        }
        for kind,p in paths.items():
            if not p.is_file() or p.stat().st_size==0: errors.append(f"{cid}: missing/empty {kind}: {p}")
        if not all(p.is_file() and p.stat().st_size for p in paths.values()): continue
        try:
            status=json.loads(paths['status'].read_text())
            if status.get('status')!='completed': errors.append(f"{cid}: status={status.get('status')} error={status.get('error')}")
            data=json.loads(paths['json'].read_text())
            if not data: errors.append(f"{cid}: empty MIA JSON")
            if data.get('status') != 'completed':
                errors.append(f"{cid}: MIA JSON status={data.get('status')}")
            if set(data.get('attacks', {})) != ATTACKS:
                errors.append(f"{cid}: JSON attack names do not match expected five")
            with paths['csv'].open(newline='') as f: records=list(csv.DictReader(f))
            seen={}
            for r in records:
                attack=r.get('attack')
                if attack not in ATTACKS: continue
                values=[]
                for k in AUC_KEYS:
                    if r.get(k) not in (None, ''):
                        try: values.append(float(r[k]))
                        except ValueError: pass
                if not any(math.isfinite(x) and 0<=x<=1 for x in values):
                    errors.append(f"{cid}: {attack} has no valid AUC")
                    continue
                seen[attack]=seen.get(attack,0)+1
                rows.append({'seed':run.name.replace('seed_',''),'client_id':cid,**r})
            missing=ATTACKS-set(seen)
            dup=[a for a,n in seen.items() if n!=1]
            if missing or dup: errors.append(f"{cid}: missing={sorted(missing)}, duplicate={dup}")
            print(f"{cid}: {len(seen)}/5 valid attacks, status={status.get('status')}")
        except Exception as exc:
            errors.append(f"{cid}: invalid output: {exc}")
    if errors:
        print('\nVERIFICATION FAILED:', file=sys.stderr)
        for e in errors: print(' - '+e, file=sys.stderr)
        return 1
    print(f"VERIFIED: {len(rows)}/45 MIA results, all 9 clients completed")
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path)
    sys.exit(check(p.parse_args().run))
