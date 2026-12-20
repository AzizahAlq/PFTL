import argparse, os, sys, subprocess, re, csv, json
from pathlib import Path
from scipy.stats import t
import statistics as st
from run_all_pftl_30_seeds import seed_results
BASE=Path(__file__).resolve().parent
DEFAULT=dict(PRIVATE_DIM='4',SHARED_DIM='4',GAMMA_GLOBAL='0.3',POOLING='gap',ADAPTER_DEPTH='1',SHARED_DEPTH='1')
GRID={'shared_dimension':('SHARED_DIM',[4,8,16,32]),'private_dimension':('PRIVATE_DIM',[4,8,16,32]),'adapter_depth':('ADAPTER_DEPTH',[1,2]),'pooling':('POOLING',['gap','flatten']),'shared_layer_depth':('SHARED_DEPTH',[1,2]),'gamma':('GAMMA_GLOBAL',[0,0.1,0.3,0.5,0.7,0.9,1])}
SEEDS=[64,256,321,456,567,678,789,1024,2048,3141]
p=argparse.ArgumentParser(); p.add_argument('--experiment',choices=['all','reference',*GRID],default='all'); p.add_argument('--seeds',nargs='+',type=int,default=SEEDS); p.add_argument('--data-dir',type=Path,default=Path('/Users/azizahalq/Desktop/sensitivity/datasets/phase_one_datasets')); p.add_argument('--summary-only',action='store_true'); a=p.parse_args()
assert len(set(a.seeds))==len(a.seeds)
env=os.environ.copy(); env.update(TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1')
if not a.summary_only:
 for i in range(1,7):
  source=(BASE/f'client{i}_PFTL.py').read_text(); name=re.search(r'CSV_PATH_CLIENT\d+", "[^\"]+/([^/\"]+)"',source)[1]; path=Path(env.get(f'CSV_PATH_CLIENT{i}',str(a.data_dir/name))).expanduser().resolve()
  if not path.is_file(): sys.exit(f'Missing client{i} dataset: {path}. Set CSV_PATH_CLIENT{i} to the correct file if renamed.')
  env[f'CSV_PATH_CLIENT{i}']=str(path)
  print(f'client{i}: {path}',flush=True)
configs={'reference':DEFAULT.copy()}; mapping=[]
for exp,(key,values) in GRID.items():
 if a.experiment not in ('all',exp): continue
 for value in values:
  cfg=dict(DEFAULT,**{key:str(value)}); same=float(value)==float(DEFAULT[key]) if key=='GAMMA_GLOBAL' else str(value)==DEFAULT[key]; name='reference' if same else f'{exp}_{value}'; configs[name]=DEFAULT.copy() if same else cfg; mapping.append((exp,str(value),name))
if a.experiment=='reference': mapping=[('reference','default','reference')]
root=BASE/'results'; root.mkdir(exist_ok=True)
for name,cfg in configs.items():
 out=root/name; out.mkdir(exist_ok=True); meta=out/'config.json'; expected=dict(cfg,split_seed=42,rounds=8)
 if meta.exists() and json.loads(meta.read_text())!=expected: sys.exit(f'Configuration mismatch: {out}')
 meta.write_text(json.dumps(expected,indent=2))
 if not a.summary_only:
  subprocess.run([sys.executable,str(BASE/'run_all_pftl_30_seeds.py'),'--results-dir',str(out),'--seeds',*map(str,a.seeds),'--fail-fast'],env=dict(env,**cfg),check=True)
rows=[]
for exp,value,name in mapping:
 for seed in a.seeds:
  records=seed_results(root/name,seed)
  if records:
   for r in records:
    param=root/name/f'seed_{seed}'/r['client']/'model_parameters.txt'; rows.append(dict(experiment=exp,value=value,configuration=name,**r,parameters=int(param.read_text()) if param.exists() else ''))
def write(path,records):
 if records:
  with path.open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
 else: path.write_text('')
summary=[]
for exp,value,name in mapping:
 for client in [f'client{i}' for i in range(1,7)]:
  rr=[r for r in rows if (r['experiment'],r['value'],r['client'])==(exp,value,client)]
  for metric in ['accuracy','f1_macro','precision_macro','recall_macro','bytes_sent','bytes_recv','train_time_sec','parameters']:
   v=[float(r[metric]) for r in rr if r[metric]!='']; n=len(v); mean=st.mean(v) if n else ''; sd=st.stdev(v) if n>1 else ''; half=t.ppf(.975,n-1)*sd/n**.5 if n>1 else None
   summary.append(dict(experiment=exp,value=value,client=client,metric=metric,n=n,mean=mean,sd=sd,ci_low=mean-half if half is not None else '',ci_high=mean+half if half is not None else ''))
write(root/f'{a.experiment}_all_results.csv',rows); write(root/f'{a.experiment}_summary.csv',summary)
print('Results:',root)
