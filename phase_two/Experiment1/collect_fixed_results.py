import argparse,json
import pandas as pd
from fixed_protocol import SEEDS,OUTPUT
from run_batch import METHODS
p=argparse.ArgumentParser();p.add_argument("--tag",default="matched30");a=p.parse_args()
root=OUTPUT/a.tag;rows=[];missing=[]
for method in METHODS:
    for seed in SEEDS:
        run=root/method/f"seed_{seed}"
        status=run/"batch_status.json"
        if not status.exists() or json.loads(status.read_text()).get("status")!="completed":
            missing.append(dict(method=method,seed=seed,reason="missing_or_incomplete"));continue
        d=json.loads(status.read_text())
        if d.get("rounds",20)!=20:
            missing.append(dict(method=method,seed=seed,reason="not_20_rounds"));continue
        for i in range(1,7):
            if i not in d["clients"]:missing.append(dict(method=method,seed=seed,reason=f"client{i}_missing"));continue
            if method=="Standalone":f=run/"metrics"/f"client{i}"/"final_test.csv"
            elif method=="FedProto":f=run/f"client{i}"/f"client{i}_final_metrics.csv"
            else:f=run/f"client{i}"/"final_metrics.csv"
            df=pd.read_csv(f)
            df=df[df.seed.astype(int)==seed]
            if len(df)!=1:raise ValueError(str(f))
            row=df.iloc[0].to_dict();row.update(method=method,client_id=f"client{i}",seed=seed);rows.append(row)
root.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_csv(root/"all_final_metrics.csv",index=False)
pd.DataFrame(missing,columns=["method","seed","reason"]).to_csv(root/"missing_runs.csv",index=False)
print("Completed client results =",len(rows),"of",len(METHODS)*len(SEEDS)*6,"; missing/incomplete records =",len(missing))
