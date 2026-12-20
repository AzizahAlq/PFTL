#!/usr/bin/env python3
"""Read-only AlignFed results collector. Run from AlignFed directory."""
import csv,json,sys
from pathlib import Path
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
RESULTS=ROOT/'results'; OUT=ROOT/'analysis_standardized';OUT.mkdir(exist_ok=True)
SEEDS=[32,123,12,999,308,5,77,45,101,190,17,42,88,202,314,512,777,888,2026,4096,64,256,321,456,567,678,789,1024,2048,3141]
DIRS=['client1','client2','client3','client4_cic_ids_2017','client5_cic_bccc_nrc_2024','client6_cic_iot_idad_2024']
rows=[]; status=[]; perclass=[]; rounds=[]
for seed in SEEDS:
 for idx,dirname in enumerate(DIRS,1):
  d=RESULTS/f'seed_{seed}'/dirname
  p=d/'final_metrics.json'; state='MISSING'; reason=''; data={}
  if p.exists():
   try:
    data=json.loads(p.read_text()); required=['accuracy','macro_f1','weighted_f1','macro_precision','macro_recall']
    missing=[k for k in required if k not in data]
    if missing: state='INVALID';reason='missing: '+','.join(missing)
    elif str(data.get('seed'))!=str(seed) or data.get('client')!=f'client{idx}': state='INVALID';reason='seed/client mismatch'
    else: state='PRESENT'
   except Exception as e: state='INVALID';reason=str(e)
  status.append(dict(method='AlignFed',seed=seed,client=f'client{idx}',status=state,reason=reason))
  if state!='PRESENT':continue
  rows.append(dict(method='AlignFed',seed=seed,client=f'client{idx}',**data))
  for filename, dest in [('final_per_class_metrics.csv',perclass),('round_metrics.csv',rounds)]:
   fp=d/filename
   if fp.exists():
    with fp.open(newline='') as f:
     for item in csv.DictReader(f):dest.append(dict(method='AlignFed',seed=seed,client=f'client{idx}',**item))
def write(name,data):
 if not data:return
 fields=list(dict.fromkeys(k for row in data for k in row))
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data)
write('alignfed_final_metrics.csv',rows)
write('alignfed_run_status.csv',status)
write('alignfed_classwise_metrics.csv',perclass)
write('alignfed_round_metrics.csv',rounds)
print(f'Valid client-seed results: {len(rows)}/180')
print(f'Complete seeds: {sum(all(x["status"]=="PRESENT" for x in status[i:i+6]) for i in range(0,len(status),6))}/30')
print('Saved to:',OUT)
