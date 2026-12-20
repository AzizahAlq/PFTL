import argparse, csv, json, os, subprocess, sys, statistics
from pathlib import Path
from scipy.stats import t
BASE=Path(__file__).resolve().parent
SEEDS=[64,256,321,456,567,678,789,1024,2048,3141]
FILES=['client1_CIC-IoT-2022.csv','client2_CIC_BCCC_NRC.csv','client3_cic_iot_2023.csv','client4_Balanced_TON_IOT.csv','client5_nusw_nb15.csv','client6_cic_ids_2017.csv']
p=argparse.ArgumentParser(); p.add_argument('--experiment',choices=['adapter_depth','pooling','shared_layer_depth','shared_dimension','reference'],default='adapter_depth'); p.add_argument('--seeds',nargs='+',type=int,default=SEEDS); p.add_argument('--data-dir',type=Path,default=BASE.parent/'datasets/phase_one_datasets'); a=p.parse_args()
if len(set(a.seeds))!=len(a.seeds): p.error('Duplicate seeds')
configs = {
    'shared_dimension': [
        ('reference', 1, 'gap'),
        ('shared_dimension_8', 1, 'gap'),
        ('shared_dimension_16', 1, 'gap'),
        ('shared_dimension_32', 1, 'gap')
    ],
    'reference': [('reference', 1, 'gap')],
    'adapter_depth': [
        ('reference', 1, 'gap'),
        ('adapter_depth_2', 2, 'gap')
    ],
    'pooling': [
        ('reference', 1, 'gap'),
        ('pooling_flatten', 1, 'flatten')
    ],
    'shared_layer_depth': [
        ('reference', 1, 'gap'),
        ('shared_depth_2', 1, 'gap')
    ]
}

for name, depth, pooling in configs[a.experiment]:
 out=BASE/'results'/name; out.mkdir(parents=True,exist_ok=True)
 for seed in a.seeds:
  for i,file in enumerate(FILES,1):
   data=(a.data_dir/file).resolve(); assert data.is_file(),data
   folder=out/f'seed_{seed}'/f'client{i}'; folder.mkdir(parents=True,exist_ok=True)
   if (folder/'final.json').exists(): continue
   env=dict(os.environ,SEED=str(seed),SPLIT_SEED='42',PYTHONHASHSEED=str(seed),PRIVATE_DIM='4',SHARED_DIM=(
    name.rsplit('_', 1)[-1]
    if name.startswith('shared_dimension_')
    else '4'
),ADAPTER_DEPTH=str(depth),SHARED_DEPTH=('2' if name == 'shared_depth_2' else '1'),POOLING=pooling,GAMMA_GLOBAL='0.3',STANDALONE_RESULTS_DIR=str(out),CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1'); env[f'CSV_PATH_CLIENT{i}']=str(data)
   print(name,seed,i,flush=True)
   with (folder/'run.log').open('w') as log: subprocess.run([sys.executable,str(BASE/f'client{i}_standalone.py')],env=env,cwd=BASE,stdout=log,stderr=subprocess.STDOUT,check=True)
 rows=[json.loads(f.read_text()) for f in sorted(out.glob('seed_*/client*/final.json'))]
 with (out/'all_clients_final_test.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 summary=[]
 for i in range(1,7):
  rr=[r for r in rows if r['client']==f'client{i}']
  for metric in ['accuracy','f1_macro','precision_macro','recall_macro','train_time_sec','parameters','bytes_sent','bytes_recv']:
   v=[r[metric] for r in rr]; n=len(v); mean=statistics.mean(v); sd=statistics.stdev(v) if n>1 else None; h=t.ppf(.975,n-1)*sd/n**.5 if n>1 else None
   summary.append(dict(client=f'client{i}',metric=metric,n=n,mean=mean,sd=sd,ci_low=mean-h if h is not None else None,ci_high=mean+h if h is not None else None))
 with (out/'summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
 print('Results:',out)
