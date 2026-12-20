#!/usr/bin/env python3
"""Launch one isolated 9-client Experiment 5 run. No automatic batch launch."""
import argparse, os, sys, subprocess, time, json, signal
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
CODE=ROOT/'code'
SCRIPTS=['pftl_client1_MLP.py','pftl_client2_CNN.py','pftl_client3_LSTM.py','pftl_client4_Transformer.py','pftl_client5_MLP.py','pftl_client6_CNN.py','pftl_client7_LSTM.py','pftl_client8_Transformer.py','pftl_client9_MLP.py']
p=argparse.ArgumentParser()
p.add_argument('--method',choices=['mean','median','trimmed_mean'],default='mean')
p.add_argument('--gate',choices=['on','off'],default='on')
p.add_argument('--malicious',type=int,choices=range(4),default=0)
p.add_argument('--seed',type=int,default=123)
p.add_argument('--rounds',type=int,default=50)
p.add_argument('--trim-count',type=int,default=1)
p.add_argument('--data-root',default='/nfs/aalqahtani/PFTL/datasets/phase_two_datasets')
p.add_argument('--output-root',default=str(ROOT))
p.add_argument('--dataset-subdir',default='ton_iot_10_virtual_clients')
p.add_argument('--port',type=int,default=50059)
p.add_argument('--startup-seconds',type=int,default=4)
a=p.parse_args()
files=[Path(a.data_root)/a.dataset_subdir/f'ton_iot_client{i:02d}.csv' for i in range(1,10)]
missing=[str(f) for f in files if not f.is_file()]
if missing:
 sys.exit('Dataset paths not found; check --dataset-subdir and filenames:\n'+'\n'.join(missing))
condition='clean' if a.malicious==0 else f'attack_{a.malicious}of9'
run=Path(a.output_root)/'results'/a.method/condition/f'gate_{a.gate}'/f'seed_{a.seed}'
if run.exists() and any(run.iterdir()):
 sys.exit(f'Run directory already exists (refusing overwrite): {run}')
# Reject occupied ports before creating a result directory.
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as check:
 check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
 try:
  check.bind(('0.0.0.0', a.port))
 except OSError as exc:
  sys.exit(f'Port {a.port} unavailable: {exc}. Do not launch overlapping experiments.')
run.mkdir(parents=True)
(run/'config.json').write_text(json.dumps(vars(a),indent=2))
base=os.environ.copy();base.update({'SEED':str(a.seed),'NUM_ROUNDS':str(a.rounds),'EXP5_ROOT':str(Path(a.output_root)),'DATA_ROOT':str(Path(a.data_root)),'SERVER_ADDRESS':f'localhost:{a.port}','ATTACK_CONDITION':condition,'ATTACK_FRACTION':str(a.malicious/9),'MALICIOUS_CLIENTS':','.join(f'client{i}' for i in range(1,a.malicious+1)),'GATE_ENABLED':'1' if a.gate=='on' else '0','LABEL_FLIP_RATE':'1.0','MIN_CLIENTS_TO_AGG':'9'})
processes=[];handles=[]
try:
 env=base.copy();env.update({'SERVER_ADDRESS':f'0.0.0.0:{a.port}','OUT_DIR':str(run/'server'),'AGG_METHOD':a.method,'TRIM_COUNT':str(a.trim_count)})
 h=(run/'server.log').open('w');handles.append(h)
 processes.append(subprocess.Popen([sys.executable,str(CODE/'PTFL_Aggregator.py')],cwd=CODE,env=env,stdout=h,stderr=subprocess.STDOUT,start_new_session=True))
 time.sleep(a.startup_seconds)
 if processes[0].poll() is not None:raise RuntimeError('Aggregator exited; see server.log')
 for i,script in enumerate(SCRIPTS,1):
  env=base.copy();env.update({'CLIENT_ID':f'client{i}','CSV_PATH':str(files[i-1]),'IS_MALICIOUS':'1' if i<=a.malicious else '0','LABEL_FLIP_RATE':'1.0' if i<=a.malicious else '0.0','OUT_DIR':str(run/f'client{i}')})
  h=(run/f'client{i}.log').open('w');handles.append(h)
  processes.append(subprocess.Popen([sys.executable,str(CODE/script)],cwd=CODE,env=env,stdout=h,stderr=subprocess.STDOUT,start_new_session=True))
 statuses=[proc.wait() for proc in processes[1:]]
 (run/'exit_codes.json').write_text(json.dumps(statuses))
 print('Run:',run,'Client exit codes:',statuses)
 if any(statuses):sys.exit(1)
 required = [run/f'client{i}'/f'client{i}_pftl_final_metrics.csv' for i in range(1,10)]
 required += [run/f'client{i}'/f'client{i}_final_fpr.csv' for i in range(1,10)]
 missing_outputs = [str(f) for f in required if not f.is_file()]
 if missing_outputs:
  raise RuntimeError('Missing required result files: '+', '.join(missing_outputs))
 (run/'PASS').write_text('Verified nine client exits and required metrics/FPR files\n')
finally:
 for proc in processes:
  if proc.poll() is None:
   try: os.killpg(proc.pid, signal.SIGTERM)
   except ProcessLookupError: pass
 for proc in processes:
  try:proc.wait(timeout=10)
  except subprocess.TimeoutExpired:
   try: os.killpg(proc.pid, signal.SIGKILL)
   except ProcessLookupError: pass
   proc.wait()
 for h in handles:h.close()
