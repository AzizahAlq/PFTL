#!/usr/bin/env python3
"""Launch matched seeds for all five clients. Completed runs are immutable."""
import argparse,json,os,signal,socket,subprocess,sys,time
from pathlib import Path
import pandas as pd
import numpy as np
import fixed_protocol as fp
METHODS={"Standalone":("Standalone_exp4","Standalone"),"FedProto":("Fedproto_exp4","fedproto"),"PFTL":("PFTL_exp4","PFTL"),"FedGH":("FedGH_exp4",""),"AlignFed":("AlignFed_exp4","")}
AGG={"FedProto":"fedproto_Aggregator.py","PFTL":"PTFL_Aggregator.py","FedGH":"FedGH_Aggregator.py","AlignFed":"AlignFed_Aggregator.py"}
def stop(p):
    if p.poll() is None:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()
def metrics_file(method,run,c):
    seed=int(run.name.removeprefix("seed_"))
    return run/c/f"seed_{seed}"/"final_metrics.csv"
def validate(method,run,seed,rounds):
    result=[]
    if method in AGG:
        name,col=("server_agg_log.csv","server_round_after_agg") if method!="FedProto" else ("aggregation_log.csv","server_round_after_aggregation")
        agg=pd.read_csv(run/"server"/name)
        if agg[col].tolist()!=list(range(1,rounds+1)) or not (agg["num_clients_used"]==5).all():
            raise ValueError("Server did not complete every round with all five participants")
    if method in AGG:
        prefix="client_" if method=="FedProto" else "server_"
        uploads=pd.read_csv(run/"server"/(prefix+"update_log.csv"))
        downloads=pd.read_csv(run/"server"/(prefix+"pull_log.csv"))
        if "accepted" in uploads:uploads=uploads.loc[uploads["accepted"]==1]
        round_col="client_round" if "client_round" in uploads else ("request_round" if "request_round" in uploads else "round")
    for c in fp.CLIENTS:
        f=metrics_file(method,run,c); df=pd.read_csv(f)
        if len(df)!=1 or int(df.iloc[0]["seed"])!=seed:raise ValueError(f"{f}: expected one result for seed {seed}")
        row=df.iloc[0]
        for k in ("rounds","epochs","num_epochs","num_rounds","communication_rounds"):
            if k in row and not (k=="communication_rounds" and method=="Standalone") and int(row[k])!=rounds:raise ValueError(f"{f}: {k} mismatch")
        if "method" in row and row.method!=method:raise ValueError(f"{f}: method mismatch")
        for k,n in (("samples_train",2100),("samples_val",450),("samples_test",450),("input_features",78),("num_classes",3)):
            if k not in row or int(row[k])!=n:raise ValueError(f"{f}: invalid {k}")
        if "client_id" in row and row.client_id!=c:raise ValueError(f"{f}: client mismatch")
        vals={}
        for k in ("accuracy","macro_precision","macro_recall","macro_f1","weighted_precision","weighted_recall","weighted_f1"):
            v=float(row["test_"+k] if "test_"+k in row else row[k])
            if not np.isfinite(v) or not 0<=v<=1:raise ValueError(f"{f}: invalid {k}")
            vals[k]=v
        actual=json.loads((run/c/f"seed_{seed}"/"fixed_split_metadata.json").read_text())
        expected=json.loads((fp.SPLITS/c/"metadata.json").read_text())
        if actual!=expected:raise ValueError(f"{c}: split audit mismatch")
        comm={"unique_upload_payload_bytes":0,"unique_download_payload_bytes":0,"observed_download_payload_bytes":0}
        if method in AGG:
            up=uploads[uploads.client_id==c].drop_duplicates(round_col)
            expected_downloads=set(range(rounds)) if method=="FedProto" else set(range(0 if method=="AlignFed" else 1,rounds+1))
            dn=downloads[(downloads.client_id==c)&(downloads.server_round.isin(expected_downloads))]
            if set(up[round_col])!=set(range(rounds)) or set(dn.server_round)!=expected_downloads:raise ValueError(f"{c}: missing accepted upload rounds")
            comm=dict(unique_upload_payload_bytes=int(up.bytes_received.sum()),unique_download_payload_bytes=int(dn.drop_duplicates("server_round").bytes_sent.sum()),observed_download_payload_bytes=int(downloads.loc[downloads.client_id==c,"bytes_sent"].sum()))
        result.append(dict(method=method,seed=seed,client_id=c,architecture=fp.ARCHITECTURES[int(c[6:])-1],rounds=rounds,split_seed=42,**vals,**comm))
    return result
def run_one(method,seed,rounds,tag,timeout,resume):
    run=fp.OUTPUT/tag/method/f"seed_{seed}";status=run/"batch_status.json"
    if run.exists():
        if resume and status.exists():
            prior=json.loads(status.read_text())
            if prior.get("status")=="completed" and prior.get("rounds")==rounds:
                validate(method,run,seed,rounds);print("Skipping verified complete:",run,flush=True);return
        raise FileExistsError(f"{run} already exists (partial or incompatible). Use a new --tag; do not overwrite.")
    run.mkdir(parents=True,exist_ok=False)
    state=dict(method=method,seed=seed,rounds=rounds,clients=fp.CLIENTS)
    def save(state_name,**extra):status.write_text(json.dumps(dict(state,status=state_name,**extra),indent=2))
    save("running"); procs=[]; handles=[]; start=time.monotonic(); deadline=start+timeout
    base=fp.EXP/METHODS[method][0]; env=os.environ.copy()
    for k in ("CSV_PATH","CLIENT_ID","OUT_DIR","SERVER_OUT_DIR","SERVER_ADDRESS","MIN_CLIENTS_TO_AGG","LABEL_COL","SEED_INDEX","PFTL_PROTO_MODULE","FEDPROTO_RESULTS_DIR","FEDPROTO_SERVER_RESULTS_DIR","EPS","LR","ALIGN_LR","ALIGN_LAMBDA_START","ALIGN_LAMBDA_END","ALIGN_TAU","ALIGN_MOMENTUM","HEADER_EPOCHS","HEADER_LR","TARGET_A","TARGET_OPT_STEPS"):env.pop(k,None)
    env.update(EXP4_OUTPUT_ROOT=str(fp.OUTPUT),SEED=str(seed),STANDALONE_SEED=str(seed),PYTHONHASHSEED=str(seed),PYTHONUNBUFFERED="1",TF_FORCE_GPU_ALLOW_GROWTH="true",TF_DETERMINISTIC_OPS="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",TF_NUM_INTRAOP_THREADS="1",TF_NUM_INTEROP_THREADS="1",DATASET_DIR=str(fp.DATA),SPLIT_DIR=str(fp.SPLITS),NUM_ROUNDS=str(rounds),EPOCHS=str(rounds),SPLIT_SEED="42",MIN_CLIENTS_TO_AGG="5",EPOCHS_PER_ROUND="1",LOCAL_EPOCHS="1",BATCH_SIZE="128")
    def launch(name,script,args=(),extra=None):
        dest=run/name;dest.mkdir(exist_ok=False);f=(dest/"run.log").open("w");handles.append(f)
        e=dict(env,OUT_DIR=str(dest),**(extra or {}))
        p=subprocess.Popen([sys.executable,"-u",str(Path(script) if Path(script).is_absolute() else base/script),*args],cwd=base,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        procs.append(p);return p
    try:
        server=None
        if method in AGG:
            import grpc
            with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
            env["SERVER_ADDRESS"]=f"127.0.0.1:{port}"
            env["PORT"]=str(port)
            server=launch("server",AGG[method],extra={"CUDA_VISIBLE_DEVICES":""})
            with grpc.insecure_channel(env["SERVER_ADDRESS"]) as channel:
                future=grpc.channel_ready_future(channel)
                ready=False
                while time.monotonic()<min(deadline,start+90):
                    if server.poll() is not None:raise RuntimeError(f"Server failed; inspect {run}/server/run.log")
                    try:future.result(timeout=1);ready=True;break
                    except grpc.FutureTimeoutError:pass
                if not ready:raise TimeoutError("gRPC server not ready")
        active=[]
        for i,c in enumerate(fp.CLIENTS,1):
            if method in ("FedGH","AlignFed"):
                p=launch(c,str(fp.EXP/"baseline_client.py"),(method,c))
            else:
                p=launch(c,f"client{i}_{METHODS[method][1]}_{fp.ARCHITECTURES[i-1]}.py")
            active.append((c,p))
            if method=="Standalone":
                if p.wait(timeout=max(1,deadline-time.monotonic())):raise RuntimeError(f"{c} exited {p.returncode}; inspect {run}/{c}/run.log")
        while any(p.poll() is None for c,p in active):
            if server is not None and server.poll() is not None:raise RuntimeError("Server exited before clients completed")
            for c,p in active:
                if p.poll() not in (None,0):raise RuntimeError(f"{c} exited {p.returncode}; inspect {run}/{c}/run.log")
            if time.monotonic()>deadline:raise TimeoutError("Seed timeout")
            time.sleep(1)
        for c,p in active:
            if p.returncode:raise RuntimeError(f"{c} exited {p.returncode}")
        rows=validate(method,run,seed,rounds)
        pd.DataFrame(rows).to_csv(run/"all_client_final_metrics.csv",index=False)
        save("completed",elapsed_seconds=time.monotonic()-start)
        print("Completed",method,seed,"mean Macro-F1",np.mean([r["macro_f1"] for r in rows]),flush=True)
    except BaseException as exc:
        save("failed",error=str(exc));raise
    finally:
        for p in reversed(procs):stop(p)
        for f in handles:f.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("method",choices=list(METHODS)+["all"]);p.add_argument("--seed",type=int,nargs="+");p.add_argument("--rounds",type=int,default=50);p.add_argument("--tag",default="matched30");p.add_argument("--timeout",type=int,default=43200);p.add_argument("--resume",action="store_true");p.add_argument("--execute",action="store_true");a=p.parse_args()
    if a.tag in ("",".","..") or Path(a.tag).name!=a.tag:p.error("invalid tag")
    if a.rounds<1 or a.timeout<1 or (a.rounds!=50 and a.tag=="matched30"):p.error("Use a separate tag for non-50-round smoke runs")
    seeds=a.seed or fp.SEEDS
    if len(set(seeds))!=len(seeds) or not set(seeds)<=set(fp.SEEDS):p.error("Choose unique seeds from the fixed 30-seed list")
    methods=list(METHODS) if a.method=="all" else [a.method]
    print("Methods:",methods,"Seeds:",seeds,"Rounds:",a.rounds,"Data:",fp.DATA,"Results:",fp.OUTPUT/a.tag,flush=True)
    if not a.execute:print("Dry run. Add --execute to train.");return
    fp.check_all(prepare=True)
    for m in methods:
        if m in AGG:subprocess.run([sys.executable,"-c","import myproto_pb2, myproto_pb2_grpc"],cwd=fp.EXP/METHODS[m][0],check=True)
    # Check TF GPU visibility before spending rental time.
    if os.getenv("ALLOW_CPU_SMOKE") == "1" and a.rounds == 1:
        print("Local one-round smoke test enabled", flush=True)
    elif os.getenv("PFTL_ALLOW_CPU") == "1":
        print("CPU execution enabled (PFTL_ALLOW_CPU=1); results may differ slightly from GPU runs", flush=True)
    else:
        subprocess.run([sys.executable,"-c","import tensorflow as tf; assert tf.config.list_physical_devices('GPU'), 'No TensorFlow GPU visible'; print('TensorFlow GPU OK')"],check=True)
    for seed in seeds:
        for method in methods:run_one(method,seed,a.rounds,a.tag,a.timeout,a.resume)
if __name__=="__main__":
    def interrupted(sig,frame):raise KeyboardInterrupt(f"Signal {sig}")
    signal.signal(signal.SIGTERM,interrupted)
    main()
