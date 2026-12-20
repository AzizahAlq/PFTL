"""Run with python tests/test_fixed_protocol.py; uses synthetic data only."""
from pathlib import Path
import sys,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import fixed_protocol as fp
with tempfile.TemporaryDirectory() as d:
    base=Path(d);fp.DATA=base/"data";fp.DATA.mkdir();fp.SPLITS=base/"splits"
    for c in fp.CLIENTS:
        r=np.random.default_rng(42)
        x=pd.DataFrame(r.normal(size=(3000,78)),columns=[f"f{i}" for i in range(78)])
        x["source_row_id"]=np.arange(3000)+(int(c[6:])-1)*3000
        x["Label"]=np.repeat(fp.LOCAL_LABELS[c],1000);x.iloc[0,0]=np.nan
        x.to_csv(fp.dataset_path(c),index=False)
    fp.check_all(prepare=True);fp.check_all()
    for c in fp.CLIENTS:
        x,v,t,y,vy,ty,_=fp.load_data(c,base/c)
        assert (x.shape,v.shape,t.shape)==((2100,78),(450,78),(450,78))
        assert all(np.isfinite(a).all() for a in (x,v,t))
        assert np.bincount(y).tolist()==[700]*3
        assert np.bincount(vy).tolist()==np.bincount(ty).tolist()==[150]*3
    p=fp.dataset_path("client1")
    df=pd.read_csv(p);df.iloc[:-1].to_csv(p,index=False)
    try:fp.check_all()
    except ValueError:pass
    else:raise AssertionError("Incomplete dataset accepted")
print("PASS: synthetic split/metadata/preprocessing and incomplete-file rejection")
