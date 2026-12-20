"""Quick checks using each client's actual training labels, without editing CSVs."""
import numpy as np
from PFTL.phase_three.Property_Inference.Experiment5B_FPTL_Property_Inference.backup_path_fix_20261121_164545.code.privacy_property import apply_privacy_property

def check():
    # Mimics the observed per-client training class counts, including rare classes.
    counts = [5967, 5780, 923, 757, 335, 100, 76, 36, 14, 12]
    # Normalize synthetic fixture to 14000 records; counts need not sum to 14000.
    y = np.concatenate([np.full(n, i, dtype=np.int32) for i,n in enumerate(counts)])
    X = np.arange(len(y), dtype=np.int64)[:,None]
    pools = {}
    for group in ('shadow', 'heldout'):
        for prop in (0,1):
            a,b = apply_privacy_property(X,y,client_id='client1',seed=123,
                                         run_group=group,property_value=prop)
            assert len(a)==2000 and len(np.unique(b))==10
            assert np.sum(b==3)==(100 if prop==0 else 300)
            pools[(group,prop)] = set(a[:,0].tolist())
    for p in (0,1):
        for q in (0,1):
            assert pools[('shadow',p)].isdisjoint(pools[('heldout',q)])
    print('PASS: exact prevalence, 10 classes, no shadow/heldout record overlap')

if __name__=='__main__': check()
