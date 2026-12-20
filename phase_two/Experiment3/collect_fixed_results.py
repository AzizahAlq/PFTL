import argparse,json
import pandas as pd
import fixed_protocol as fp
from run_batch import METHODS,validate
p=argparse.ArgumentParser();p.add_argument("--tag",default="matched30");a=p.parse_args()
if a.tag in ("",".","..") or "/" in a.tag or "\\" in a.tag:p.error("invalid tag")
root=fp.OUTPUT/a.tag
rows=[]; coverage=[]
for method in METHODS:
    for seed in fp.SEEDS:
        run=root/method/f"seed_{seed}";status=run/"batch_status.json";reason="missing"
        if status.exists():
            try:
                s=json.loads(status.read_text())
                reason=s["status"]
                if reason=="completed":
                    rows.extend(validate(method,run,seed,int(s["rounds"])))
            except Exception as e:reason=f"invalid: {e}"
        coverage.append(dict(method=method,seed=seed,status=reason))
root.mkdir(parents=True,exist_ok=True)
pd.DataFrame(coverage).to_csv(root/"seed_coverage.csv",index=False)
if not rows:raise SystemExit("No validated complete results")
df=pd.DataFrame(rows);df.to_csv(root/"all_final_metrics.csv",index=False)
print(df.groupby(["method","rounds"]).seed.nunique())
print("Saved",root/"all_final_metrics.csv")
