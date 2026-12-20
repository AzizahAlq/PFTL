#!/usr/bin/env python3.10
"""Run all six binary Standalone clients for 30 seeds; monitor process-tree RSS.
Writes one row per client/seed to standalone_all_30_seeds.csv.
"""
import os,sys,csv,json,time,subprocess,shutil
from pathlib import Path
import psutil
BASE=Path(__file__).resolve().parent
RESULTS=Path(os.environ.get('RESULTS_DIR',str(BASE/'results')))
RESULTS.mkdir(parents=True,exist_ok=True)
CSV=RESULTS/'standalone_all_30_seeds.csv'
SEEDS=[int(x) for x in os.environ.get('SEEDS','32 123 12 999 308 5 77 45 101 190 17 42 88 202 314 512 2468 8088 2026 4096 64 1357 321 456 567 678 9099 1024 2048 3141').replace(',',' ').split()]
CLIENTS=[int(x) for x in os.environ.get('CLIENTS','1 2 3 4 5 6').split()]
COLUMNS=['method','client','dataset','seed','status','test_accuracy','test_macro_precision','test_macro_recall','test_macro_f1','test_weighted_precision','test_weighted_recall','test_weighted_f1','training_time_sec','train_samples','val_samples','test_samples','model_parameters','memory_average_mb','memory_peak_mb','memory_samples','wall_time_sec','log_file','error']
def rss(pid):
 try:
  root=psutil.Process(pid); procs=[root]+root.children(recursive=True)
  return sum(p.memory_info().rss for p in procs if p.is_running())/1048576
 except (psutil.NoSuchProcess,psutil.AccessDenied,psutil.ZombieProcess):return 0

def load_rows():
 if not CSV.exists(): return {}
 with CSV.open(newline='') as f:
  return {(r['client'],int(r['seed'])):r for r in csv.DictReader(f) if r.get('client') and r.get('seed')}

def save_rows(rows):
 tmp=CSV.with_suffix('.csv.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=COLUMNS,extrasaction='ignore');w.writeheader()
  for key in sorted(rows):w.writerow(rows[key])
 tmp.replace(CSV)

def preflight():
 missing=[]
 for client in CLIENTS:
  script=BASE/f'client{client}_Standalone.py'
  if not script.is_file():missing.append(str(script));continue
  # Read the configured path without importing TensorFlow or executing the client.
  import ast
  tree=ast.parse(script.read_text())
  defaults=[node.value.value for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DATA_PATH' for t in node.targets) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str)]
  if not defaults:missing.append(f'{script}: no default DATA_PATH');continue
  dataset=Path(os.environ.get(f'CSV_PATH_CLIENT{client}',defaults[0]))
  if not dataset.is_file():missing.append(str(dataset))
 if missing:raise SystemExit('Missing required files; no runs started:\n'+'\n'.join(missing))

def main():
 preflight()
 rows=load_rows()
 done={k for k,v in rows.items() if v.get("status")=="completed"}
 for client in CLIENTS:
  for seed in SEEDS:
   key=(f'client{client}',seed)
   if key in done:print('SKIP',key,flush=True);continue
   d=RESULTS/f'client{client}'/f'seed_{seed}';d.mkdir(parents=True,exist_ok=True)
   log=d/'run.log'; env=os.environ.copy();env['SEED']=str(seed);env['PYTHONUNBUFFERED']='1'
   t=time.monotonic();vals=[]
   with log.open('w') as f:
    p=subprocess.Popen([sys.executable,str(BASE/f'client{client}_Standalone.py')],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=BASE)
    while p.poll() is None:
     v=rss(p.pid)
     if v:vals.append(v)
     time.sleep(0.25)
    ret=p.wait()
   lines=log.read_text(errors='replace').splitlines()
   marker=[line.split('FINAL_RESULT_JSON=',1)[1] for line in lines if line.startswith('FINAL_RESULT_JSON=')]
   row=json.loads(marker[-1]) if marker else dict(method='Standalone',client=f'client{client}',seed=seed)
   row.update(status='completed' if ret==0 and marker else 'failed',
              memory_average_mb=round(sum(vals)/len(vals),3) if vals and ret==0 and marker else '',
              memory_peak_mb=round(max(vals),3) if vals and ret==0 and marker else '',memory_samples=len(vals) if ret==0 and marker else 0,
              wall_time_sec=round(time.monotonic()-t,3),log_file=str(log),
              error='' if ret==0 and marker else ('exit='+str(ret)+'; '+ '\n'.join(lines[-5:]))[:500])
   rows[key]=row
   save_rows(rows)
   print(row['client'],seed,row['status'],'peak_MB=',row['memory_peak_mb'],'macro_F1=',row.get('test_macro_f1',''),flush=True)
 print('Saved:',CSV)
if __name__=='__main__':main()
