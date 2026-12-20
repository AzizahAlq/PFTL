"""Consolidate verified completed study runs; missing seeds never become zeros."""
import argparse,json
import pandas as pd
import fixed_protocol as fp
from study_config import REGISTRY,SUITES
from run_sweeps import SEEDS,validate_run,check_tag
p=argparse.ArgumentParser();p.add_argument("--tag",default="matched10");p.add_argument("--study",choices=list(SUITES)+list(REGISTRY),default="paper");a=p.parse_args()
check_tag(a.tag)
root=fp.OUTPUT/a.tag;names=SUITES.get(a.study,[a.study])
rows=[];curves=[];coverage=[]
for name in names:
    for seed in SEEDS:
        run=root/name/f"seed_{seed}";status=run/"batch_status.json";state="missing";detail=""
        if status.exists():
            try:
                s=json.loads(status.read_text());state=s["status"]
                if state=="completed":
                    if int(s["rounds"])!=20:raise ValueError("Pilot results excluded from 20-round summary")
                    r,t=validate_run(run,name,seed,20);rows.extend(r);curves.extend(t)
            except Exception as e:state="invalid";detail=str(e)
        coverage.append(dict(setting=name,seed=seed,status=state,detail=detail))
root.mkdir(parents=True,exist_ok=True)
prefix=root/f"{a.study}_"
pd.DataFrame(coverage).to_csv(str(prefix)+"seed_coverage.csv",index=False)
if not rows:raise SystemExit("No validated 20-round results. Coverage CSV saved.")
df=pd.DataFrame(rows);df.to_csv(str(prefix)+"all_client_final_metrics.csv",index=False)
pd.DataFrame(curves).to_csv(str(prefix)+"gamma_gate_trajectories.csv",index=False)
cols=["accuracy","macro_f1","macro_precision","macro_recall","final_gamma_global","acceptance_pct_all_rounds","acceptance_pct_eligible","upload_payload_bytes","unique_download_payload_bytes"]
summary=df.groupby(["setting","client_id"])[cols].agg(["mean","std","count"])
summary.columns=["_".join(c) for c in summary.columns];summary.reset_index().to_csv(str(prefix)+"client_summary.csv",index=False)
# Pooled diagnostic summaries use one six-client average per seed, not pooled client-seed pseudo-replicates.
seedmeans=df.groupby(["setting","seed"])[cols].mean().reset_index()
seedmeans.to_csv(str(prefix)+"per_seed_client_means.csv",index=False)
overall=seedmeans.groupby("setting")[cols].agg(["mean","std","count"])
overall.columns=["_".join(c) for c in overall.columns];overall.reset_index().to_csv(str(prefix)+"overall_seed_summary.csv",index=False)
base=df[df.setting=="default"][["seed","client_id","macro_f1"]].rename(columns={"macro_f1":"default_macro_f1"})
paired=df[df.setting!="default"].merge(base,on=["seed","client_id"],validate="many_to_one")
if len(paired):
    paired["delta_macro_f1"]=paired.macro_f1-paired.default_macro_f1
    paired[["setting","seed","client_id","macro_f1","default_macro_f1","delta_macro_f1"]].to_csv(str(prefix)+"paired_macro_f1_differences.csv",index=False)
    paired.groupby(["setting","client_id"]).delta_macro_f1.agg(["count","mean","std"]).reset_index().to_csv(str(prefix)+"paired_macro_f1_summary.csv",index=False)
print(df.groupby("setting").seed.nunique().to_string())
print("Saved",root)
