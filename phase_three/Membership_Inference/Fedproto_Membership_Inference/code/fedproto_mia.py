import json, os
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

def balanced_samples(y_train, y_test, n, seed):
    rng=np.random.default_rng(seed)
    classes=np.intersect1d(np.unique(y_train),np.unique(y_test))
    caps={int(c):min(int((y_train==c).sum()),int((y_test==c).sum())) for c in classes}
    total=sum(caps.values()); target=min(n,total)
    if target==0: raise ValueError("No common train/test labels")
    counts={c:int(target*v/total) for c,v in caps.items()}
    remaining=target-sum(counts.values())
    for c in sorted(caps,key=lambda x: caps[x]-counts[x],reverse=True):
        add=min(remaining,caps[c]-counts[c]);counts[c]+=add;remaining-=add
    a=[];b=[]
    for c,k in counts.items():
        if k:
            a.extend(rng.choice(np.flatnonzero(y_train==c),k,replace=False))
            b.extend(rng.choice(np.flatnonzero(y_test==c),k,replace=False))
    return np.asarray(a,dtype=int),np.asarray(b,dtype=int)

def evaluate(mem,non,seed):
    from sklearn.metrics import roc_auc_score,roc_curve
    labels=np.r_[np.ones(len(mem)),np.zeros(len(non))]
    scores=np.nan_to_num(np.r_[mem,non],nan=0,posinf=1e6,neginf=-1e6)
    fpr,tpr,_=roc_curve(labels,scores)
    rng=np.random.default_rng(seed); boot=[]
    for _ in range(200):
        a=rng.choice(len(mem),len(mem),replace=True)
        b=rng.choice(len(non),len(non),replace=True)+len(mem)
        boot.append(roc_auc_score(labels[np.r_[a,b]],scores[np.r_[a,b]]))
    return dict(auc=float(roc_auc_score(labels,scores)),auc_ci_lo=float(np.percentile(boot,2.5)),auc_ci_hi=float(np.percentile(boot,97.5)),tpr_at_1pct_fpr=float(max(tpr[fpr<=.01],default=0)),tpr_at_0_1pct_fpr=float(max(tpr[fpr<=.001],default=0)),advantage=float(max(tpr-fpr)),n_members=len(mem),n_nonmembers=len(non))

def run_fedproto_mia(client,output_dir,seed):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    n=int(os.environ.get('MIA_N_PER_SIDE','2000'))
    m,z=balanced_samples(client.y_train,client.y_test,n,seed)
    _,pm,em=client.predict(client.X_train[m]);_,pn,en=client.predict(client.X_test[z])
    eps=1e-12
    loss_m=-np.log(np.clip(pm[np.arange(len(m)),client.y_train[m]],eps,1))
    loss_n=-np.log(np.clip(pn[np.arange(len(z)),client.y_test[z]],eps,1))
    attacks={'A0_blackbox_loss':evaluate(-loss_m,-loss_n,seed)}
    # Local embeddings are private: this is a privileged, client-side diagnostic,
    # NOT a server-only attack on exchanged prototypes.
    for source,protos in [('local',client.compute_local_prototypes()),('global',client.global_prototypes)]:
        def score(emb,labels):
            vals=[]
            for e,y in zip(emb,labels):
                global_id=client.local_to_global[int(y)]
                p=protos.get(global_id)
                if p is None: vals.append(np.nan);continue
                if isinstance(p,dict): p=p.get('prototype')
                p=np.asarray(p,dtype=float).reshape(-1)
                vals.append(-float(np.linalg.norm(e-p)) if len(e)==len(p) else np.nan)
            return np.asarray(vals)
        sm=score(em,client.y_train[m]);sn=score(en,client.y_test[z]);validm=np.isfinite(sm);validn=np.isfinite(sn)
        if validm.sum()>0 and validn.sum()>0:
            attacks['A1_'+source+'_prototype_distance_privileged']=evaluate(sm[validm],sn[validn],seed)
    result={'seed':seed,'client':os.environ.get('CLIENT_ID'),'method':'FedProto','membership_definition':'train vs disjoint test','sampling':'class matched without replacement','attacks':attacks,'warning':'Prototype-distance requires private client embeddings; not server-only white-box access.'}
    (out/(os.environ.get('CLIENT_ID','client')+'_mia.json')).write_text(json.dumps(result,indent=2))
    import csv
    with (out/(os.environ.get('CLIENT_ID','client')+'_mia_metrics.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['seed','client','attack']+list(next(iter(attacks.values())).keys()));w.writeheader()
        for attack,metrics in attacks.items():w.writerow(dict(seed=seed,client=os.environ.get('CLIENT_ID'),attack=attack,**metrics))
