
import os, csv, json, hashlib, random, argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

CLASSES=['BENIGN','DoS Hulk','DDoS','PortScan','DoS GoldenEye','FTP-Patator','DoS slowloris','DoS Slowhttptest']
SEEDS=[64,256,321,456,567,678,789,1024,2048,3141]
DATA_DIR=Path(os.environ.get('DATA_DIR','/Users/azizahalq/Desktop/PFTL/datasets/phase_three_datasets'))
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)

def load_client(client, split_seed, malicious, flip_seed):
    path=DATA_DIR/f'cic2017_client{client:02d}.csv'
    if not path.is_file(): raise FileNotFoundError(path)
    df=pd.read_csv(path,low_memory=False)
    df.columns=df.columns.astype(str).str.replace('\ufeff','',regex=False).str.strip()
    labels=(df['Attack'].astype(str).str.replace('\ufeff','',regex=False)
        .str.replace('�','-',regex=False).str.replace(r'\s+',' ',regex=True).str.strip())
    unknown=sorted(set(labels.unique())-set(CLASSES))
    if unknown: raise ValueError(f'{path}: unknown labels {unknown}')
    y=labels.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int32)
    excluded={'Attack','source_row_id','Label','binary_label','local_label_id','semantic_label','original_label'}
    xdf=df.drop(columns=list(excluded.intersection(df.columns))).select_dtypes(include=[np.number])
    x=xdf.replace([np.inf,-np.inf],np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    ids=np.arange(len(y))
    tr,te=train_test_split(ids,test_size=.15,random_state=split_seed,stratify=y)
    tr,va=train_test_split(tr,test_size=.15/.85,random_state=split_seed,stratify=y[tr])
    # Audit exact original record identities independently of feature preprocessing.
    hashes={k:hashlib.sha256(np.sort(v).astype('<i8').tobytes()).hexdigest()
            for k,v in [('train',tr),('val',va),('test',te)]}
    raw_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    scaler=StandardScaler().fit(x[tr])
    Xtr=scaler.transform(x[tr]).astype(np.float32)[...,None]
    Xva=scaler.transform(x[va]).astype(np.float32)[...,None]
    Xte=scaler.transform(x[te]).astype(np.float32)[...,None]
    yt=y[tr].copy()
    if malicious:
        # 100% cyclic label flipping; clean validation and test labels.
        yt=(yt+1)%len(CLASSES)
    audit=dict(client=f'client{client}',dataset=str(path),dataset_sha256=raw_hash,
               split_seed=split_seed,training_seed=flip_seed,malicious=int(malicious),
               n_train=len(tr),n_val=len(va),n_test=len(te),
               feature_names=list(xdf.columns),class_names=CLASSES,
               train_ids_sha256=hashes['train'],val_ids_sha256=hashes['val'],
               test_ids_sha256=hashes['test'],flipped_samples=len(yt) if malicious else 0)
    return (Xtr,yt,Xva,y[va],Xte,y[te],audit)

def cnn(n_features,n_classes,method):
    import tensorflow as tf
    L=tf.keras.layers
    inp=L.Input(shape=(n_features,1))
    x=L.Conv1D(32,3,activation='relu',name='private_conv1')(inp)
    x=L.BatchNormalization(name='private_bn1')(x)
    x=L.MaxPooling1D(2)(x)
    x=L.Dropout(.25)(x)
    x=L.Conv1D(64,3,activation='relu',name='private_conv2')(x)
    x=L.BatchNormalization(name='private_bn2')(x)
    x=L.GlobalAveragePooling1D()(x)
    x=L.Dense(8,activation='relu',name='private_adapter')(x)
    if method=='pftl':
        x=L.Dense(8,activation='relu',name='shared_dense')(x)
    elif method=='fedproto':
        x=L.Dense(8,activation='relu',name='representation')(x)
    out=L.Dense(n_classes,name='y_out')(x)
    model=tf.keras.Model(inp,out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3,clipnorm=1.0),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])
    return model

def aggregate_arrays(updates,weights,rule,trim=0.2):
    if not updates: raise ValueError('No updates')
    if rule=='mean':
        return [np.average(np.stack([u[j] for u in updates]),axis=0,weights=weights)
                for j in range(len(updates[0]))]
    if rule=='median':
        return [np.median(np.stack([u[j] for u in updates]),axis=0)
                for j in range(len(updates[0]))]
    if rule=='trimmed_mean':
        n=len(updates); k=int(np.floor(n*trim))
        if 2*k>=n: raise ValueError('Trim too large')
        return [np.mean(np.sort(np.stack([u[j] for u in updates]),axis=0)[k:n-k],axis=0)
                for j in range(len(updates[0]))]
    raise ValueError(rule)

def eval_model(model,X,y):
    pred=np.argmax(model.predict(X,batch_size=1024,verbose=0),axis=1)
    p,r,f,_=precision_recall_fscore_support(y,pred,average='macro',zero_division=0)
    cm=confusion_matrix(y,pred,labels=np.arange(len(CLASSES)))
    fpr=(cm[0].sum()-cm[0,0])/cm[0].sum() if cm[0].sum() else float('nan')
    return dict(accuracy=float(accuracy_score(y,pred)),macro_precision=float(p),
                macro_recall=float(r),macro_f1=float(f),fpr_benign_as_attack=float(fpr)),cm

def run(args,method):
    import tensorflow as tf
    seed_everything(args.seed)
    run_dir=Path(args.output)/args.aggregator/f'attack_{args.malicious}of9'/f'seed_{args.seed}'
    run_dir.mkdir(parents=True,exist_ok=True)
    if (run_dir/'COMPLETE').exists() and not args.force:
        print('SKIP',run_dir,flush=True); return
    datasets=[];models=[];audits=[]
    for i in range(1,10):
        data=load_client(i,args.split_seed,i<=args.malicious,args.seed)
        datasets.append(data); audits.append(data[-1])
        model=cnn(data[0].shape[1],len(CLASSES),method)
        models.append(model)
    (run_dir/'split_audit.json').write_text(json.dumps(audits,indent=2))
    # All methods start from independently seeded client models; architecture is homogeneous.
    global_weights=None
    global_proto={}
    round_rows=[]
    start=time.time()
    for rnd in range(1,args.rounds+1):
        updates=[]; counts=[]; proto_updates=[]
        for i,(model,data) in enumerate(zip(models,datasets)):
            X,y,Xv,yv,_,_,_=data
            model.fit(X,y,batch_size=args.batch_size,epochs=1,verbose=0,
                      validation_data=(Xv,yv))
            counts.append(len(y))
            if method=='fedavg': updates.append(model.get_weights())
            elif method=='pftl': updates.append(model.get_layer('shared_dense').get_weights())
            else:
                repr_model=tf.keras.Model(model.input,model.get_layer('representation').output)
                emb=repr_model.predict(X,batch_size=1024,verbose=0)
                proto_updates.append({int(c):(emb[y==c].mean(axis=0),int((y==c).sum()))
                                      for c in np.unique(y)})
        if method in ('fedavg','pftl'):
            global_weights=aggregate_arrays(updates,counts,args.aggregator,args.trim_fraction)
            for model,data in zip(models,datasets):
                if method=='fedavg':
                    model.set_weights(global_weights)
                else:
                    local=model.get_layer('shared_dense').get_weights()
                    X,y,Xv,yv,_,_,_=data
                    if args.gate:
                        before=eval_model(model,Xv,yv)[0]['macro_f1']
                        model.get_layer('shared_dense').set_weights(global_weights)
                        after=eval_model(model,Xv,yv)[0]['macro_f1']
                        if after+args.gate_epsilon<before:
                            model.get_layer('shared_dense').set_weights(local)
                    else:
                        model.get_layer('shared_dense').set_weights(global_weights)
        else:
            # Class-prototype aggregation. No model-weight averaging.
            global_proto={}
            for c in range(len(CLASSES)):
                available=[(p[c][0],p[c][1]) for p in proto_updates if c in p]
                if not available: continue
                vecs=[v for v,n in available]; nums=[n for v,n in available]
                global_proto[c]=aggregate_arrays([[v] for v in vecs],nums,
                                                 args.aggregator,args.trim_fraction)[0]
            # Prototype regularization in next round via a representation-head auxiliary step.
            # This preserves private CNN parameters and exchanges class prototypes only.
            for model,data in zip(models,datasets):
                X,y,_,_,_,_,_=data
                valid=np.isin(y,list(global_proto))
                if not np.any(valid): continue
                subset=np.flatnonzero(valid)
                rng=np.random.default_rng(args.seed*1000+rnd)
                if len(subset)>args.proto_batch: subset=rng.choice(subset,args.proto_batch,replace=False)
                target=np.stack([global_proto[int(c)] for c in y[subset]]).astype(np.float32)
                rep=tf.keras.Model(model.input,model.get_layer('representation').output)
                with tf.GradientTape() as tape:
                    out=rep(X[subset],training=True)
                    loss=args.proto_lambda*tf.reduce_mean(tf.square(out-target))
                grads=tape.gradient(loss,rep.trainable_variables)
                model.optimizer.apply_gradients([(g,v) for g,v in zip(grads,rep.trainable_variables) if g is not None])
        round_rows.append(dict(round=rnd,method=method,aggregator=args.aggregator,
                               malicious=args.malicious,seed=args.seed,elapsed_sec=time.time()-start))
        print(f'{method} {args.aggregator} attack={args.malicious} seed={args.seed} round={rnd}/{args.rounds}',flush=True)
    results=[]
    for i,(model,data) in enumerate(zip(models,datasets),start=1):
        metrics,cm=eval_model(model,data[4],data[5])
        results.append(dict(method=method,aggregator=args.aggregator,gate_on=int(args.gate) if method=='pftl' else 0,
                            malicious_count=args.malicious,is_malicious=int(i<=args.malicious),
                            client=f'client{i}',seed=args.seed,split_seed=args.split_seed,
                            rounds=args.rounds,**metrics))
        pd.DataFrame(cm).to_csv(run_dir/f'client{i}_confusion_matrix.csv',index=False)
    pd.DataFrame(results).to_csv(run_dir/'client_final_metrics.csv',index=False)
    pd.DataFrame(round_rows).to_csv(run_dir/'round_log.csv',index=False)
    if len(results) != 9 or len(round_rows) != args.rounds:
        raise RuntimeError('Incomplete client results or rounds')
    (run_dir/'FAILED').unlink(missing_ok=True)
    (run_dir/'COMPLETE').write_text('validated: nine client final metrics and all rounds\\n')

def main(method):
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=64)
    p.add_argument('--split-seed',type=int,default=42)
    p.add_argument('--malicious',type=int,choices=range(4),default=0)
    p.add_argument('--aggregator',choices=['mean','median','trimmed_mean'],default='mean')
    p.add_argument('--rounds',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--trim-fraction',type=float,default=.2)
    p.add_argument('--gate-epsilon',type=float,default=.001)
    p.add_argument('--gate',action='store_true',default=(method=='pftl'))
    p.add_argument('--proto-lambda',type=float,default=.01)
    p.add_argument('--proto-batch',type=int,default=512)
    p.add_argument('--output',default='results')
    p.add_argument('--force',action='store_true')
    args=p.parse_args()
    if method=='pftl' and not args.gate: raise ValueError('PFTL Gate ON required')
    run(args,method)
