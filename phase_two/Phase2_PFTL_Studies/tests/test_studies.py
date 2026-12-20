"""Synthetic-only validation (no TensorFlow or gRPC)."""
import ast,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import fixed_protocol as fp
import study_config as sc
from run_sweeps import CLIENTS,SEEDS,ROOT,SCRIPTS,METRICS,validate_run

assert SEEDS==[32,123,12,999,308,5,77,45,101,190]
assert len(sc.SUITES["paper"])==10 and len(sc.REGISTRY)==20
for script in SCRIPTS:
    src=(ROOT/script).read_text();ast.parse(src)
    assert 'if ADAPT_GAMMA and local_iter > 0:' in src
    assert 'not _STUDY["gate"]' in src
    assert 'SHARED_DIM = _STUDY["shared_dim"]' in src
    assert '_study.write_actual' in src

with tempfile.TemporaryDirectory() as t:
    base=Path(t);fp.DATA=base/"data";fp.DATA.mkdir();fp.SPLITS=base/"splits"
    mapping=json.loads(fp.MAPPING.read_text())
    cache={}
    for c in CLIENTS:
        entries=mapping[c]["local_to_global"]
        y=np.repeat(np.arange(len(entries)),50)
        data=pd.DataFrame(dict(signal=np.arange(len(y),dtype=float),local_label_id=y,semantic_label=[entries[str(k)]["semantic_label"] for k in y],global_label_id=y))
        data.to_csv(fp.dataset_path(c),index=False)
        fp.prepare(c);fp.prepare(c)
        df,yy,classes=fp.load_raw(c,fp.dataset_path(c))
        m,(tr,va,te,co)=fp.verify(c,fp.dataset_path(c),df,yy,classes)
        assert list(fp.features(df))==["signal"]
        small=sc.select_validation(yy[va],1/3);large=sc.select_validation(yy[va],2/3)
        assert set(small)<=set(large)<=set(range(len(va)))
        assert set(yy[va][small])==set(yy)
        assert not set(va[small])&set(tr) and not set(va[small])&set(te)
        cache[c]=(m,va,yy)
    # Synthetic finalized logs. They are intentionally not measured results.
    for name in ["gamma_init_0","gamma_init_1","static_gate","adaptive_no_gate","fixed_global_no_gate","validation_one_third","shared_dim_32"]:
        cfg=sc.REGISTRY[name];seed=123;rounds=3;run=base/name/f"seed_{seed}";srv=run/"server"
        sc.write_actual(srv,cfg,"server",seed,rounds)
        pd.DataFrame(dict(server_round_after_agg=np.arange(1,rounds+1),num_clients_used=6)).to_csv(srv/"server_agg_log.csv",index=False)
        uploads=[];downloads=[]
        for c in CLIENTS:
            m,va,y=cache[c];dest=run/c
            sc.write_actual(dest,cfg,c,seed,rounds)
            (dest/"fixed_split_metadata.json").write_text(json.dumps(m))
            obj=SimpleNamespace(y_val=y[va].copy(),X_val=np.arange(len(va))[:,None])
            sc.apply_validation_subset(obj,va,cfg["validation_fraction"],dest)
            pd.DataFrame([dict(client_id=c,seed=seed,rounds=rounds,test_samples=m["test"],**dict.fromkeys(METRICS,.5))]).to_csv(dest/"final_metrics.csv",index=False)
            gamma=cfg["gamma_initial"];g=[]
            for i,(l,mix) in enumerate(((.5,.5),(.5,.6),(.5,.4))):
                decision=0 if i==0 else int(not cfg["gate"] or mix>=l+cfg["epsilon"])
                if i>0 and cfg["adaptive"]:gamma=float(np.clip(gamma+cfg["eta"]*np.tanh((mix-l)/cfg["tau"]),.1,.9))
                g.append(dict(seed=seed,round=i+1,local_macro_f1=l,mixed_macro_f1=mix,delta_macro_f1=mix-l,epsilon=cfg["epsilon"],accepted=decision,sent_type="local_initial" if not i else ("mixed" if decision else "local"),gamma_local=1-gamma,gamma_global=gamma))
                uploads.append(dict(client_id=c,client_round=i,num_samples=m["train"],bytes_received=999,accepted=1,reason="accepted"))
                downloads.append(dict(client_id=c,server_round=i+1,bytes_sent=999))
            pd.DataFrame(g).to_csv(dest/"gate_decisions.csv",index=False)
        pd.DataFrame(uploads).to_csv(srv/"server_update_log.csv",index=False)
        pd.DataFrame(downloads).to_csv(srv/"server_pull_log.csv",index=False)
        rows,trajectory=validate_run(run,name,seed,rounds)
        assert len(rows)==6 and len(trajectory)==18
        # Reject altered config logs, not silently pool.
        p=run/"client1"/"study_actual.json";a=json.loads(p.read_text());a["config"]["epsilon"]=999;p.write_text(json.dumps(a))
        try:validate_run(run,name,seed,rounds)
        except ValueError:pass
        else:raise AssertionError("Config tampering accepted")
print("PASS: 6-client fixed split, nested validation, registry, gamma/gate and aggregation audits; synthetic logs only.")
