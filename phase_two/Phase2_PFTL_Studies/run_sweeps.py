#!/usr/bin/env python3
"""Run one PFTL federation per setting/seed; never overwrite partial results."""
import argparse,json,os,signal,socket,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import fixed_protocol as fp
from study_config import REGISTRY,SUITES,select_validation

SEEDS=fp.SEEDS[:10]
CLIENTS=[f"client{i}" for i in range(1,7)]
SCRIPTS=[
 "client1_TON_IoT_PFTL_V2_representation.py",
 "client2_CIC_IOT2023_PFTL.py",
 "client3_CNN_UNSWNB15_V2_representation.py",
 "client4_CNN_CICIDS2017_PFTL.py",
 "client5_CNN_bccc_nrc_2024_PFTL.py",
 "client6_CNN_CIC_IOT_IDAD_2024_PFTL.py"]
ROOT=fp.EXP/"PFTL"
METRICS=("accuracy","macro_precision","macro_recall","macro_f1","weighted_precision","weighted_recall","weighted_f1")
def check_tag(tag):
    if not tag or Path(tag).name!=tag or tag in (".","..") or "\\" in tag:raise ValueError("Tag must be a single directory name")
def audit_config(path,c,seed,rounds,cfg):
    actual=json.loads((path/"study_actual.json").read_text())
    if actual!=dict(config=cfg,client=c,seed=seed,rounds=rounds):raise ValueError(f"{c}: parameter audit mismatch")
def validate_run(run,name,seed,rounds):
    cfg=REGISTRY[name]
    s=run/"server";audit_config(s,"server",seed,rounds,cfg)
    agg=pd.read_csv(s/"server_agg_log.csv")
    if agg.server_round_after_agg.tolist()!=list(range(1,rounds+1)) or not (agg.num_clients_used==6).all():raise ValueError("Incomplete six-client server barriers")
    up=pd.read_csv(s/"server_update_log.csv")
    accepted=up[(up.accepted==1)&(up.reason=="accepted")]
    pulls=pd.read_csv(s/"server_pull_log.csv")
    records=[];trajectory=[]
    for c in CLIENTS:
        dest=run/c
        audit_config(dest,c,seed,rounds,cfg)
        expected=json.loads((fp.SPLITS/c/"metadata.json").read_text())
        if json.loads((dest/"fixed_split_metadata.json").read_text())!=expected:raise ValueError(f"{c}: dataset/split identity mismatch")
        # Exact validation subset, with original CSV row IDs.
        parts=np.load(fp.SPLITS/c/"indices.npz",allow_pickle=False)
        val_ids=parts["val"].copy();parts.close()
        manifest=pd.read_csv(fp.SPLITS/c/"split_manifest.csv").set_index("original_csv_row_id")
        val_labels=manifest.loc[val_ids,"local_label_id"].to_numpy()
        positions=select_validation(val_labels,cfg["validation_fraction"])
        selected=pd.read_csv(dest/"validation_used.csv")
        if not np.array_equal(selected.original_csv_row_id,val_ids[positions]) or not np.array_equal(selected.local_label_id,val_labels[positions]):raise ValueError(f"{c}: validation subset differs")
        fin=pd.read_csv(dest/"final_metrics.csv")
        if len(fin)!=1:raise ValueError(f"{c}: expected one final row")
        row=fin.iloc[0]
        if row.client_id!=c or int(row.seed)!=seed or int(row.rounds)!=rounds or int(row.test_samples)!=expected["test"]:raise ValueError(f"{c}: final result identity mismatch")
        vals={k:float(row[k]) for k in METRICS}
        if not all(np.isfinite(v) and 0<=v<=1 for v in vals.values()):raise ValueError(f"{c}: invalid metrics")
        g=pd.read_csv(dest/"gate_decisions.csv")
        if g["round"].tolist()!=list(range(1,rounds+1)) or not (g.seed==seed).all():raise ValueError(f"{c}: missing gate rounds")
        if not np.allclose(g.epsilon,cfg["epsilon"]) or not np.isfinite(g[["local_macro_f1","mixed_macro_f1","gamma_global","gamma_local"]].to_numpy()).all():raise ValueError(f"{c}: invalid gate data")
        if not np.allclose(g.gamma_local+g.gamma_global,1):raise ValueError(f"{c}: gamma weights do not sum to 1")
        gamma=cfg["gamma_initial"]
        for j,gr in enumerate(g.itertuples(index=False)):
            # Round 1 bootstrap has no candidate, so the first actual mix uses the
            # exact requested boundary initialization. Original Exp1 uses raw delta.
            decision=0 if j==0 else int((not cfg["gate"]) or gr.mixed_macro_f1>=gr.local_macro_f1+cfg["epsilon"]-1e-12)
            # Near floating-point gate ties, use actual log decision if close to threshold.
            tie=j>0 and cfg["gate"] and abs((gr.mixed_macro_f1-gr.local_macro_f1)-cfg["epsilon"])<1e-12
            if not tie and int(gr.accepted)!=decision:raise ValueError(f"{c}: inconsistent gate decision, round {j+1}")
            if j>0 and cfg["adaptive"]:gamma=float(np.clip(gamma+cfg["eta"]*np.tanh((gr.mixed_macro_f1-gr.local_macro_f1)/cfg["tau"]),.1,.9))
            if not np.isclose(gr.gamma_global,gamma,atol=1e-7,rtol=0):raise ValueError(f"{c}: gamma update mismatch, round {j+1}")
            trajectory.append(dict(setting=name,seed=seed,client_id=c,**cfg,round=j+1,local_macro_f1=gr.local_macro_f1,mixed_macro_f1=gr.mixed_macro_f1,delta_macro_f1=gr.delta_macro_f1,accepted=int(gr.accepted),sent_type=gr.sent_type,gamma_global=float(gr.gamma_global),gamma_local=float(gr.gamma_local)))
        u=accepted[accepted.client_id==c];d=pulls[pulls.client_id==c]
        if len(u)!=rounds or set(u.client_round)!=set(range(rounds)) or not (u.num_samples==expected["train"]).all():raise ValueError(f"{c}: accepted upload count or training sample count mismatch")
        useful=d[d.server_round.between(1,rounds)]
        if set(useful.server_round)!=set(range(1,rounds+1)):raise ValueError(f"{c}: missing aggregated downloads")
        chosen=int(g.accepted.sum())
        eligible=max(0,rounds-1)
        records.append(dict(setting=name,seed=seed,client_id=c,rounds=rounds,split_seed=42,**cfg,**vals,
          train_samples=int(expected["train"]),validation_pool_samples=int(len(val_ids)),validation_used_samples=len(selected),test_samples=int(expected["test"]),
          accepted_rounds=chosen,eligible_candidate_rounds=eligible,acceptance_pct_all_rounds=100*chosen/rounds,
          acceptance_pct_eligible=100*chosen/eligible if eligible else None,
          final_gamma_global=float(g.gamma_global.iloc[-1]),final_gamma_local=float(g.gamma_local.iloc[-1]),
          negative_candidate_rounds=int((g.iloc[1:].mixed_macro_f1<g.iloc[1:].local_macro_f1).sum()),
          upload_payload_bytes=int(u.bytes_received.sum()),unique_download_payload_bytes=int(useful.drop_duplicates("server_round").bytes_sent.sum()),
          observed_download_payload_bytes=int(d.bytes_sent.sum())))
    return records,trajectory
def stop(p):
    if p.poll() is not None:return
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        p.wait()
def run_one(name,seed,rounds,tag,timeout,resume):
    cfg=REGISTRY[name];run=fp.OUTPUT/tag/name/f"seed_{seed}";status=run/"batch_status.json"
    if run.exists():
        if resume and status.exists():
            previous=json.loads(status.read_text())
            if previous.get("status")=="completed" and previous.get("rounds")==rounds and previous.get("config")==cfg:
                validate_run(run,name,seed,rounds);print("Skipping verified",run,flush=True);return
        raise FileExistsError(f"{run} exists (partial or incompatible). Preserve it and use a fresh tag.")
    run.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();deadline=started+timeout;processes=[];handles=[]
    def save(state,**extra):
        status.write_text(json.dumps(dict(status=state,setting=name,seed=seed,rounds=rounds,config=cfg,**extra),indent=2))
    save("running")
    env=os.environ.copy()
    for k in ("CSV_PATH","CLIENT_ID","SERVER_ADDRESS","OUT_DIR","SERVER_OUT_DIR","ALLOW_OVERWRITE","PFTL_ROOT","EXPECTED_CLIENTS","MIN_CLIENTS_TO_AGG","PFTL_STUDY_EXPORT_FIGURES"):
        env.pop(k,None)
    env.update(PFTL_STUDY_CONFIG=json.dumps(cfg),SEED=str(seed),NUM_ROUNDS=str(rounds),
       DATASET_DIR=str(fp.DATA),SPLIT_DIR=str(fp.SPLITS),RESULTS_ROOT=str(fp.OUTPUT),PYTHONHASHSEED=str(seed),
       PYTHONUNBUFFERED="1",TF_FORCE_GPU_ALLOW_GROWTH="true",TF_DETERMINISTIC_OPS="1",MPLBACKEND="Agg",
       TF_NUM_INTRAOP_THREADS="1",TF_NUM_INTEROP_THREADS="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    def launch(c,script,extra):
        dest=run/c;dest.mkdir()
        f=(dest/"run.log").open("w");handles.append(f)
        proc=subprocess.Popen([sys.executable,"-u",str(ROOT/script)],cwd=ROOT,env=dict(env,OUT_DIR=str(dest),**extra),
          stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(proc);return proc
    try:
        import grpc
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        address=f"127.0.0.1:{port}";env["SERVER_ADDRESS"]=address
        server=launch("server","PFTL_Aggregator.py",{"SERVER_OUT_DIR":str(run/"server"),"CUDA_VISIBLE_DEVICES":""})
        with grpc.insecure_channel(address) as channel:
            future=grpc.channel_ready_future(channel)
            while True:
                if server.poll() is not None:raise RuntimeError("Server exited during startup")
                if time.monotonic()>min(deadline,started+90):raise TimeoutError("Server startup timeout")
                try:future.result(timeout=1);break
                except grpc.FutureTimeoutError:pass
        active=[(c,launch(c,script,{})) for c,script in zip(CLIENTS,SCRIPTS)]
        while any(p.poll() is None for c,p in active):
            if server.poll() is not None:raise RuntimeError("Server exited before all clients completed")
            for c,p in active:
                if p.poll() not in (None,0):raise RuntimeError(f"{c}: exit {p.returncode}; inspect {run/c/'run.log'}")
            if time.monotonic()>deadline:raise TimeoutError("Federation timeout")
            time.sleep(1)
        for c,p in active:
            if p.returncode:raise RuntimeError(f"{c}: exit {p.returncode}")
        rows,curves=validate_run(run,name,seed,rounds)
        pd.DataFrame(rows).to_csv(run/"all_client_final_metrics.csv",index=False)
        pd.DataFrame(curves).to_csv(run/"all_gamma_gate_trajectories.csv",index=False)
        save("completed",elapsed_seconds=time.monotonic()-started)
        print("Completed",name,seed,"mean Macro-F1",np.mean([r["macro_f1"] for r in rows]),flush=True)
    except BaseException as e:
        save("failed",error=str(e));raise
    finally:
        for p in reversed(processes):stop(p)
        for f in handles:f.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=list(SUITES)+list(REGISTRY),help="Suite or an individual setting")
    p.add_argument("--seed",nargs="+",type=int);p.add_argument("--rounds",type=int,default=20);p.add_argument("--tag",default="matched10");p.add_argument("--timeout",type=int,default=21600)
    p.add_argument("--execute",action="store_true");p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    check_tag(a.tag)
    seeds=a.seed or SEEDS
    if len(set(seeds))!=len(seeds) or not set(seeds)<=set(SEEDS):p.error("Use unique seeds from the fixed 10-seed list")
    if a.rounds<1 or a.timeout<1 or (a.rounds!=20 and a.tag=="matched10"):p.error("Use a separate tag for non-20-round pilots")
    names=SUITES.get(a.study,[a.study])
    print("Settings:",names,"\nSeeds:",seeds,"\nRounds:",a.rounds,"\nFederations:",len(names)*len(seeds),"\nClient results:",6*len(names)*len(seeds),"\nDataset:",fp.DATA,"\nSplits:",fp.SPLITS,"\nResults:",fp.OUTPUT/a.tag,flush=True)
    if not a.execute:print("Dry run only. Add --execute.");return
    for c in CLIENTS:
        fp.prepare(c)
    subprocess.run([sys.executable,"-c","import myproto_pb2, myproto_pb2_grpc"],cwd=ROOT,check=True)
    if os.getenv("ALLOW_CPU_FULL") == "1" or (os.getenv("ALLOW_CPU_SMOKE") == "1" and a.rounds <= 2):
        print("Local CPU execution enabled", flush=True)
    else:
        subprocess.run([sys.executable,"-c","import tensorflow as tf; assert tf.config.list_physical_devices('GPU'), 'No TensorFlow GPU visible'; print('TensorFlow GPU OK')"],check=True)
    for seed in seeds:
        for name in names:run_one(name,seed,a.rounds,a.tag,a.timeout,a.resume)
if __name__=="__main__":
    def interrupted(sig,frame):raise KeyboardInterrupt(f"Signal {sig}")
    signal.signal(signal.SIGTERM,interrupted)
    main()
