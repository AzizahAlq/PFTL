"""Frozen study configuration definitions. A setting is shared by every client."""
import json,os
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT=dict(gamma_initial=.5,epsilon=.001,eta=.05,tau=.05,adaptive=True,gate=True,shared_dim=8,validation_fraction=1.0)
def settings(**kwargs):
    result=dict(DEFAULT,**kwargs)
    validate(result)
    return result
def validate(c):
    if set(c)!=set(DEFAULT):raise ValueError("Unknown/missing parameters")
    if not all(np.isfinite(c[k]) for k in ("gamma_initial","epsilon","eta","tau","validation_fraction")):raise ValueError("Nonfinite control parameter")
    if not 0<=c["gamma_initial"]<=1 or c["epsilon"]<0 or c["eta"]<0 or c["tau"]<=0:raise ValueError("Invalid gamma, margin or update parameters")
    if not isinstance(c["adaptive"],bool) or not isinstance(c["gate"],bool):raise ValueError("adaptive/gate must be booleans")
    if c["shared_dim"] not in (4,8,16,32) or not 0<c["validation_fraction"]<=1:raise ValueError("Invalid shared dimension or validation fraction")
    return c
REGISTRY={
    "default":settings(),
    "gamma_init_0":settings(gamma_initial=0.0),
    "gamma_init_1":settings(gamma_initial=1.0),
    "epsilon_0":settings(epsilon=0.0),
    "epsilon_003":settings(epsilon=.003),
    "epsilon_010":settings(epsilon=.01),
    "eta05_tau01":settings(tau=.01),
    "eta05_tau02":settings(tau=.02),
    "eta01_tau02":settings(eta=.01,tau=.02),
    "eta02_tau02":settings(eta=.02,tau=.02),
    "static_gate":settings(adaptive=False),
    "adaptive_no_gate":settings(gate=False),
    "static_no_gate":settings(adaptive=False,gate=False),
    "fixed_local_no_gate":settings(adaptive=False,gate=False,gamma_initial=0.0),
    "fixed_global_no_gate":settings(adaptive=False,gate=False,gamma_initial=1.0),
    "shared_dim_4":settings(shared_dim=4),
    "shared_dim_16":settings(shared_dim=16),
    "shared_dim_32":settings(shared_dim=32),
    "validation_one_third":settings(validation_fraction=1/3),
    "validation_two_thirds":settings(validation_fraction=2/3),
}
SUITES={
    "gamma-init":["default","gamma_init_0","gamma_init_1"],
    "epsilon":["default","epsilon_0","epsilon_003","epsilon_010"],
    "eta-tau":["default","eta05_tau01","eta05_tau02","eta01_tau02","eta02_tau02"],
    "components":["default","static_gate","adaptive_no_gate","static_no_gate","fixed_local_no_gate","fixed_global_no_gate"],
    "shared-dim":["default","shared_dim_4","shared_dim_16","shared_dim_32"],
    "validation-size":["default","validation_one_third","validation_two_thirds"],
}
def unique(names):return list(dict.fromkeys(names))
SUITES["hyperparameters"]=unique(SUITES["epsilon"]+SUITES["eta-tau"])
SUITES["ablation"]=unique(SUITES["gamma-init"]+SUITES["components"])
SUITES["paper"]=unique(SUITES["gamma-init"]+SUITES["hyperparameters"])
SUITES["all"]=list(REGISTRY)
def read_env():
    return validate(json.loads(os.environ.get("PFTL_STUDY_CONFIG",json.dumps(DEFAULT))))
def write_actual(out,config,client,seed,rounds):
    p=Path(out);p.mkdir(parents=True,exist_ok=True)
    (p/"study_actual.json").write_text(json.dumps(dict(config=config,client=client,seed=seed,rounds=rounds),indent=2))
def select_validation(y,frac):
    """Nested deterministic, per-class subsets of the frozen validation pool.
    Never drop the last example of a class. No rows enter training or test."""
    labels=np.asarray(y)
    if frac==1:return np.arange(len(labels))
    rng=np.random.default_rng(42)
    chosen=[]
    for c in np.unique(labels):
        ix=rng.permutation(np.flatnonzero(labels==c))
        n=max(1,int(np.ceil(frac*len(ix))))
        chosen.extend(ix[:n].tolist())
    return np.asarray(sorted(chosen),dtype=np.int64)
def apply_validation_subset(obj,original_rows,frac,out):
    original_rows=np.asarray(original_rows)
    if len(original_rows)!=len(obj.y_val):raise ValueError("Validation row IDs out of alignment")
    selected=select_validation(obj.y_val,frac)
    pd.DataFrame(dict(original_csv_row_id=original_rows[selected],local_label_id=np.asarray(obj.y_val)[selected])).to_csv(Path(out)/"validation_used.csv",index=False)
    obj.X_val=obj.X_val[selected]
    obj.y_val=obj.y_val[selected]
