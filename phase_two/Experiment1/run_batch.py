#!/usr/bin/env python3
"""Run one fresh federation (six concurrent clients), or six local Standalone jobs."""
import argparse, json, os, signal, socket, subprocess, sys, time
from pathlib import Path
from fixed_protocol import EXP, OUTPUT, DATA, SPLITS, SEEDS, MAPPING, SERVER_MAPPING, dataset_path, load_raw, verify
METHODS={
 "Standalone":["client1_StandaloneCNN_CIC-ToN-IoT-V2.py","client2_standalone_CIC_IOT2023.py","Client3_Standalone_CNN_UNSW-NB15_UMAP_tSNE.py","client4_Standalone_CNN_CICIDS2017.py","client5_Standalone_CIC-BCCC-NRC_2024.py","client6_Standalone_CNN_CIC_IOT_IDAD_2024.py"],
 "PFTL":["client1_TON_IoT_PFTL_V2_representation.py","client2_CIC_IOT2023_PFTL.py","client3_CNN_UNSWNB15_V2_representation.py","client4_CNN_CICIDS2017_PFTL.py","client5_CNN_bccc_nrc_2024_PFTL.py","client6_CNN_CIC_IOT_IDAD_2024_PFTL.py"],
 "Static_PFTL":["client1_CNN_CIC-ToN-IoT_PFTL.py","client2_CIC_IOT2023_PFTL.py","client3_CNN_UNSWNB15.py","client4_CNN_CICIDS2017_PFTL.py","client5_CNN_bccc_nrc_2024_PFTL.py","client6_CNN_CIC_IOT_IDAD_2024_PFTL.py"],
 "FedProto":["fedproto_client1_v2_representation.py","fedproto_client2.py","fedproto_client3_v2_representation.py","fedproto_client4.py","fedproto_client5.py","fedproto_client6.py"]}
METHODS.update({"FedGH":[f"client{i}.py" for i in range(1,7)],
                "AlignFed":[f"client{i}.py" for i in range(1,7)]})
METHOD_DIRS={m:EXP/m for m in METHODS}
METHOD_DIRS.update(FedGH=EXP/"FedGH_Exp1/FedGH",AlignFed=EXP/"AlignFed_Exp1/AlignFed")
AGG={"PFTL":"PFTL_Aggregator.py","Static_PFTL":"PFTL_Aggregator.py","FedProto":"fedproto_Aggregator.py","AlignFed":"AlignFed_Aggregator.py"}
def stop_process(p):
    if p.poll() is None:
        try: os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError: pass
        try: p.wait(timeout=25)
        except subprocess.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()
def new_port():
    with socket.socket() as s:s.bind(("127.0.0.1",0));return s.getsockname()[1]
def wait_ready(server,port,deadline):
    import grpc
    channel=grpc.insecure_channel(f"127.0.0.1:{port}")
    try:
        future=grpc.channel_ready_future(channel)
        while time.monotonic()<min(deadline, time_started+90):
            if server.poll() is not None:raise RuntimeError("Server exited before ready")
            try:future.result(timeout=1);return
            except grpc.FutureTimeoutError:pass
        raise TimeoutError("Server not ready")
    finally:channel.close()
def validate_metrics(method,run,i,seed,rounds=20):
    import pandas as pd, numpy as np
    p=run/f"client{i}"
    if method=="Standalone": f=run/"metrics"/f"client{i}"/"final_test.csv"
    elif method=="FedProto":f=p/f"client{i}_final_metrics.csv"
    else:f=p/"final_metrics.csv"
    if method=="AlignFed":
        d=json.loads((p/"final_metrics.json").read_text())
        if d.get("client")!=f"client{i}" or int(d["seed"])!=seed or int(d["rounds"])!=rounds:
            raise ValueError("AlignFed result identity mismatch")
        if not f.exists():pd.DataFrame([dict(d,client_id=f"client{i}",method=method)]).to_csv(f,index=False)
    df=pd.read_csv(f);row=df[df.seed.astype(int)==seed] if "seed" in df else df
    if len(row)!=1:raise ValueError(f"Expected exactly one final result for seed {seed}: {f}")
    cols=[c for c in row.columns if c.lower() in ("macro_f1","test_macro_f1","test_macro_f1_score")]
    if not cols or not np.isfinite(float(row.iloc[0][cols[0]])):raise ValueError(f"No finite Macro-F1: {f}")
    if "rounds" in row and int(row.iloc[0]["rounds"])!=rounds:raise ValueError("Round count mismatch")
    audit=p/"fixed_split_metadata.json"
    if not audit.exists():raise ValueError(f"Missing split audit for client{i}")
    actual=json.loads(audit.read_text());expected=json.loads((SPLITS/f"client{i}"/"metadata.json").read_text())
    if actual!=expected:raise ValueError(f"Split audit changed for client{i}")
    return float(row.iloc[0][cols[0]])
def run_one(method,seed,clients,timeout,tag,resume,rounds=20):
    global time_started
    run=OUTPUT/tag/method/f"seed_{seed}"
    status=run/"batch_status.json"
    if run.exists():
        if resume and status.exists() and json.loads(status.read_text()).get("status")=="completed" and json.loads(status.read_text()).get("clients")==clients and json.loads(status.read_text()).get("rounds",20)==rounds:
            if method=="FedGH" and not (run/"COMPLETE").exists():raise ValueError("Missing FedGH completion marker")
            if method=="AlignFed" and not (run/"SERVER_COMPLETE").exists():raise ValueError("Missing AlignFed completion marker")
            for i in clients: validate_metrics(method,run,i,seed,rounds)
            print("Skipping completed",run);return
        raise FileExistsError(f"{run} already exists; choose a fresh --tag. Never overwrite partial results.")
    run.mkdir(parents=True,exist_ok=False)
    time_started=time.monotonic();deadline=time_started+timeout
    procs=[];server=None;files=[]
    env=os.environ.copy();env.update(SEED=str(seed),PYTHONHASHSEED=str(seed),PYTHONUNBUFFERED="1",MPLBACKEND="Agg",TF_FORCE_GPU_ALLOW_GROWTH="true",DATASET_DIR=str(DATA),SPLIT_DIR=str(SPLITS),RESULTS_ROOT=str(OUTPUT),STANDALONE_SEEDS_DIR=str(run/"metrics"),ALLOW_OVERWRITE="0",NUM_ROUNDS=str(rounds),TF_NUM_INTRAOP_THREADS=env.get("TF_NUM_INTRAOP_THREADS","2"),TF_NUM_INTEROP_THREADS=env.get("TF_NUM_INTEROP_THREADS","1"),OMP_NUM_THREADS=env.get("OMP_NUM_THREADS","2"))
    for key in ("CSV_PATH","CLIENT_SERVER_ADDRESS","GLOBAL_MAPPING_PATH","OUT_DIR","SERVER_OUT_DIR","PFTL_ROOT","FEDPROTO_BASE_DIR","STANDALONE_BASE_DIR","CLIENT_ID","EXPECTED_CLIENTS","MIN_CLIENTS_TO_AGG","LABEL_COL"):env.pop(key,None)
    def launch(name,script,extra,argv=(),create=True):
        dest=run/name;dest.mkdir(exist_ok=False) if create else None
        f=(dest/"run.log").open("w");files.append(f)
        e=env.copy();e.update(extra);e["OUT_DIR"]=str(dest)
        process=subprocess.Popen([sys.executable,"-u",str(METHOD_DIRS[method]/script),*argv],cwd=METHOD_DIRS[method],env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        procs.append(process);return process
    try:
        status.write_text(json.dumps(dict(method=method,seed=seed,clients=clients,rounds=rounds,status="running"),indent=2))
        if method=="FedGH":
            proc=launch("launcher","server.py",{},["--dataset-dir",str(DATA),"--mapping",str(MAPPING),"--output-dir",str(run.parent),"--seed",str(seed),"--rounds",str(rounds)])
            rc=proc.wait(timeout=max(1,deadline-time.monotonic()))
            if rc or not (run/"COMPLETE").exists():raise RuntimeError(f"FedGH failed: exit={rc}")
            results={f"client{i}":validate_metrics(method,run,i,seed,rounds) for i in clients}
            status.write_text(json.dumps(dict(method=method,seed=seed,clients=clients,rounds=rounds,status="completed",macro_f1=results,elapsed_seconds=time.monotonic()-time_started),indent=2))
            print("Completed",method,seed,results,flush=True)
            return
        if method in AGG:
            port=new_port();address=f"127.0.0.1:{port}";env["SERVER_ADDRESS"]=address
            map_path=SERVER_MAPPING if method=="FedProto" else MAPPING
            if method=="AlignFed":
                server=launch("server",AGG[method],{"CUDA_VISIBLE_DEVICES":""},
                              ["--seed",str(seed),"--rounds",str(rounds),"--host","127.0.0.1","--port",str(port),"--output-dir",str(run.parent),"--shutdown-grace-seconds","600"])
            else:
                server=launch("server",AGG[method],dict(SERVER_OUT_DIR=str(run/"server"),GLOBAL_MAPPING_PATH=str(map_path)))
            wait_ready(server,port,deadline)
        active=[]
        for i in clients:
            extra_args=[]
            if method=="AlignFed":
                extra_args=["--seed",str(seed),"--rounds",str(rounds),"--server",address,
                            "--dataset-dir",str(DATA),"--mapping",str(MAPPING),"--output-dir",str(run.parent)]
            p=launch(f"client{i}",METHODS[method][i-1],{},extra_args)
            active.append((i,p))
            if method=="Standalone":
                rc=p.wait(timeout=max(1,deadline-time.monotonic()))
                if rc:raise RuntimeError(f"Client {i} exit {rc}")
        while any(p.poll() is None for i,p in active):
            if server is not None and server.poll() is not None:raise RuntimeError("Aggregator exited during federation")
            for i,p in active:
                if p.poll() not in (None,0):raise RuntimeError(f"Client {i} exit {p.returncode}")
            if time.monotonic()>deadline:raise TimeoutError("Seed timed out")
            time.sleep(1)
        for i,p in active:
            if p.returncode:raise RuntimeError(f"Client {i} exit {p.returncode}")
        if method=="AlignFed":
            # Signal after ALL clients finish so the server writes final status and weights.
            stop_process(server)
            if not (run/"SERVER_COMPLETE").exists():raise RuntimeError("AlignFed server completion marker missing")
        results={f"client{i}":validate_metrics(method,run,i,seed,rounds) for i in clients}
        status.write_text(json.dumps(dict(method=method,seed=seed,clients=clients,rounds=rounds,status="completed",macro_f1=results,elapsed_seconds=time.monotonic()-time_started),indent=2))
        print("Completed",method,seed,results,flush=True)
    except BaseException as e:
        status.write_text(json.dumps(dict(method=method,seed=seed,clients=clients,rounds=rounds,status="failed",error=str(e)),indent=2));raise
    finally:
        for p in reversed(procs):stop_process(p)
        for f in files:f.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("method",choices=list(METHODS)+["all"]);group=p.add_mutually_exclusive_group();group.add_argument("--seed",nargs="+",type=int);group.add_argument("--seed-index",type=int,choices=range(30));p.add_argument("--clients",nargs="+",type=int,choices=range(1,7),default=list(range(1,7)));p.add_argument("--tag",default="matched30");p.add_argument("--timeout",type=int,default=21600);p.add_argument("--resume",action="store_true");p.add_argument("--execute",action="store_true");p.add_argument("--rounds",type=int,default=20,help="1-round smoke tests supported for FedGH/AlignFed; default 20");a=p.parse_args()
    if not a.tag or Path(a.tag).name!=a.tag or a.tag in (".",".."):p.error("tag must be one directory name")
    seeds=[SEEDS[a.seed_index]] if a.seed_index is not None else (a.seed or SEEDS)
    if len(set(seeds))!=len(seeds) or not set(seeds)<=set(SEEDS):p.error("Select unique seeds from the 30-seed list")
    methods=list(METHODS) if a.method=="all" else [a.method]
    if a.rounds<1:p.error("Rounds must be positive")
    if a.rounds!=20 and a.tag=="matched30":p.error("Use a separate --tag for smoke tests")
    clients=sorted(set(a.clients))
    if any(m!="Standalone" for m in methods) and clients!=list(range(1,7)):p.error("Federated runs require all six clients")
    for m in methods:
        for i in clients:
            if not (METHOD_DIRS[m]/METHODS[m][i-1]).is_file():raise FileNotFoundError(METHODS[m][i-1])
    print("Methods:",methods,"Seeds:",seeds,"Clients:",clients,"Dataset:",DATA,"Split directory:",SPLITS,"Results:",OUTPUT/a.tag,"Rounds:",a.rounds)
    if not a.execute:print("Dry run only. Add --execute.");return
    for i in clients:
        c=f"client{i}";path=dataset_path(c);df,y,classes=load_raw(c,path);verify(c,path,df,y,classes)
    # Catch incompatible generated protobuf files before invoking an expensive run.
    for m in methods:
        if m in AGG:subprocess.run([sys.executable,"-c","import myproto_pb2, myproto_pb2_grpc"],cwd=METHOD_DIRS[m],check=True)
    for seed in seeds:
        for m in methods:run_one(m,seed,clients,a.timeout,a.tag,a.resume,a.rounds)
if __name__=="__main__":
    def interrupted(sig,frame):raise KeyboardInterrupt(f"Signal {sig}")
    signal.signal(signal.SIGTERM,interrupted)
    main()
