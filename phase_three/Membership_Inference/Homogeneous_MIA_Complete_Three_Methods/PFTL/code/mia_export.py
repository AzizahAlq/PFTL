"""Prediction exporter; no external common.py dependency."""
from pathlib import Path
import numpy as np

def export(model,member_x,member_y,nonmember_x,nonmember_y,path,seed,client,method):
    from scipy.special import softmax
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def probs(x):
        logits=np.asarray(model.predict(x,batch_size=512,verbose=0),dtype=np.float64)
        if logits.ndim!=2:raise ValueError("Expected N x classes logits")
        return softmax(logits,axis=1)
    ym=np.asarray(member_y,dtype=np.int64).reshape(-1)
    yn=np.asarray(nonmember_y,dtype=np.int64).reshape(-1)
    if len(ym)!=len(member_x) or len(yn)!=len(nonmember_x):raise ValueError("Label length mismatch")
    pm=probs(member_x);pn=probs(nonmember_x)
    if not np.isfinite(pm).all() or not np.isfinite(pn).all():raise ValueError("Nonfinite predictions")
    np.savez_compressed(path,member_probs=pm,member_labels=ym,
        nonmember_probs=pn,nonmember_labels=yn)
    print(f"MIA exported {method} {client} seed={seed}: {len(ym)} members, {len(yn)} nonmembers",flush=True)
