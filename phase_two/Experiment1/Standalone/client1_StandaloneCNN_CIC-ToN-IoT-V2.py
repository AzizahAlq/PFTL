#!/usr/bin/env python3.10

from pathlib import Path as _FixedPath
import sys as _fixed_sys
import os as _fixed_os
_fixed_os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
_fixed_sys.path.insert(0, str(_FixedPath(__file__).resolve().parents[1]))
import fixed_protocol as _fixed
SPLIT_SEED = _fixed.SPLIT_SEED
from standalone_seed_results import save_seed_results
"""Standalone Client 1 matched to mapped PFTL Client 1, with representation analysis."""
import os, csv, json, random, hashlib, time, pickle
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
SEED=int(os.environ.get("SEED", "123"))
os.environ['PYTHONHASHSEED']=str(SEED)
os.environ['TF_DETERMINISTIC_OPS']='1'
os.environ['TF_CUDNN_DETERMINISTIC']='1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
random.seed(SEED)
import numpy as np
np.random.seed(SEED)
import pandas as pd
import tensorflow as tf
tf.keras.utils.set_random_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
                             confusion_matrix, silhouette_score)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from tensorflow.keras import layers, models, optimizers
try:
    import umap.umap_ as umap
except ImportError:
    umap=None
CLIENT_ID='client1'
BASE_DIR=_FixedPath(__file__).resolve().parent
DATASET_DIR=str(_fixed.DATA)
CSV_PATH=_fixed.dataset_path("client1")
OUT_DIR=_FixedPath(os.environ.get("OUT_DIR", str(_fixed.default_output("Standalone", "client1", SEED, None))))
OUT_DIR.mkdir(parents=True,exist_ok=True)
REP_DIR=OUT_DIR/'representation_v2'; REP_DIR.mkdir(exist_ok=True)
EPOCHS=int(os.environ.get("NUM_ROUNDS", "20")); BATCH_SIZE=1024; LR=1e-3; PRIVATE_DIM=16; SHARED_DIM=8
TEST_SIZE=.15; VAL_SIZE_FROM_TRAIN=.15/(1-.15); VIS_MAX_SAMPLES=5000

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def build_cnn(input_shape,num_classes):
    inp=layers.Input(shape=input_shape)
    x=layers.Conv1D(64,3,padding='valid',activation='relu')(inp)
    x=layers.BatchNormalization()(x); x=layers.MaxPooling1D(2)(x); x=layers.Dropout(.25)(x)
    x=layers.Conv1D(128,3,padding='valid',activation='relu')(x)
    x=layers.BatchNormalization()(x); x=layers.MaxPooling1D(2)(x); x=layers.Dropout(.25)(x)
    x=layers.Conv1D(128,3,padding='valid',activation='relu')(x)
    x=layers.BatchNormalization()(x); x=layers.GlobalAveragePooling1D()(x)
    x=layers.Dense(PRIVATE_DIM,activation='relu',name='private_dense')(x)
    x=layers.Dense(SHARED_DIM,activation='relu',name='shared_dense')(x)
    if num_classes==2:
        out=layers.Dense(1,activation='sigmoid',name='y_out')(x)
        loss='binary_crossentropy'; metric=tf.keras.metrics.BinaryAccuracy(name='accuracy')
    else:
        out=layers.Dense(num_classes,activation='softmax',name='y_out')(x)
        loss='sparse_categorical_crossentropy'; metric=tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')
    model=models.Model(inp,out,name='Standalone_Client1_CNN')
    model.compile(optimizer=optimizers.Adam(learning_rate=LR,clipnorm=1.0),loss=loss,metrics=[metric])
    return model

def save_projection(name, coords, labels, row_ids, names):
    pd.DataFrame({f'{name.lower()}_1':coords[:,0],f'{name.lower()}_2':coords[:,1],
                  'original_csv_row_id':row_ids,'label_id':labels,
                  'label_name':[names[i] for i in labels]}).to_csv(REP_DIR/f'{name.lower()}_coordinates.csv',index=False)
    plt.figure(figsize=(9,7))
    for i in np.unique(labels):
        mask=labels==i
        plt.scatter(coords[mask,0],coords[mask,1],s=9,alpha=.65,label=str(names[i]))
    plt.title(f'Standalone Client 1 — {name} (seed {SEED})')
    plt.legend(loc='best',fontsize=7); plt.tight_layout()
    plt.savefig(REP_DIR/f'{name.lower()}_plot.png',dpi=220); plt.close()

def main():
    if not CSV_PATH.is_file(): raise FileNotFoundError(f'Mapped dataset not found: {CSV_PATH}')
    df=_fixed.read_frame("client1", CSV_PATH, OUT_DIR)
    df.columns=df.columns.astype(str).str.replace('\ufeff','',regex=False).str.strip()
    required={'local_label_id','semantic_label'}
    if not required.issubset(df.columns): raise ValueError(f'Missing columns: {required-set(df.columns)}')
    df['__original_row_id__']=np.arange(len(df),dtype=np.int64)
    df=df.dropna(subset=['local_label_id','semantic_label']).copy()
    original_row_ids=df['__original_row_id__'].to_numpy(dtype=np.int64)
    y=pd.to_numeric(df['local_label_id'],errors='raise').astype(np.int32).to_numpy()
    semantic_values=df['semantic_label'].astype(str).str.strip().to_numpy()
    unique_ids=np.unique(y)
    num_classes=len(unique_ids)
    if not np.array_equal(unique_ids,np.arange(num_classes)):
        raise ValueError('Mapped local_label_id must be contiguous from 0 to num_classes-1')
    local_to_semantic={}
    for class_id in range(num_classes):
        names=np.unique(semantic_values[y==class_id])
        if len(names)!=1 or not str(names[0]).strip():
            raise ValueError(f'Inconsistent semantic_label values for local_label_id={class_id}: {names}')
        local_to_semantic[class_id]=str(names[0])
    class_names=np.asarray([local_to_semantic[i] for i in range(num_classes)])
    excluded={'__original_row_id__','local_label_id','semantic_label','original_label','Label','Attack','binary_label'}
    X_df=_fixed.features(df)
    X_df=X_df.replace([np.inf,-np.inf],np.nan).fillna(0.0)
    X=X_df.to_numpy(dtype=np.float32)
    indices=np.arange(len(y),dtype=np.int64)
    train_idx,test_idx=_fixed.partition("client1", "test", indices, stratify=y)
    train_idx,val_idx=_fixed.partition("client1", "validation", train_idx, stratify=y[train_idx])
    test_positions=np.arange(len(test_idx),dtype=np.int64)
    if len(test_positions)>VIS_MAX_SAMPLES:
        common_positions,_=_fixed.partition("client1", "common", test_positions, stratify=y[test_idx])
    else: common_positions=test_positions
    common_positions=np.asarray(common_positions,dtype=np.int64)
    common_original_rows=original_row_ids[test_idx[common_positions]]
    split_names=np.empty(len(y),dtype=object)
    split_names[train_idx]='train'; split_names[val_idx]='validation'; split_names[test_idx]='test'
    common_mask=np.zeros(len(y),dtype=bool); common_mask[test_idx[common_positions]]=True
    pd.DataFrame({'original_csv_row_id':original_row_ids,'semantic_label':semantic_values,
                  'local_label_id':y,'split':split_names,'common_5000':common_mask}).to_csv(OUT_DIR/f'{CLIENT_ID}_shared_split_manifest_seed{SEED}.csv',index=False)
    pd.DataFrame({'test_sample_index':common_positions,'original_csv_row_id':common_original_rows,
                  'label_id':y[test_idx[common_positions]]}).to_csv(OUT_DIR/f'{CLIENT_ID}_common_test_5000_ids_seed{SEED}.csv',index=False)
    metadata={'split_version':'stratified_70_15_15_fixed42','seed':SEED,'source_csv':str(CSV_PATH),
              'source_csv_sha256':sha256_file(CSV_PATH),'label_mapping_source':'mapped CSV local_label_id and semantic_label',
              'rows_after_label_filter':len(y),'train_count':len(train_idx),'val_count':len(val_idx),
              'test_count':len(test_idx),'common_test_count':len(common_positions),
              'common_original_row_ids_sha256':hashlib.sha256(common_original_rows.tobytes()).hexdigest(),
              'feature_columns':X_df.columns.tolist()}
    with open(OUT_DIR/f'{CLIENT_ID}_shared_split_metadata_seed{SEED}.json','w') as f: json.dump(metadata,f,indent=2)
    X_train,X_val,X_test=X[train_idx],X[val_idx],X[test_idx]
    y_train,y_val,y_test=y[train_idx],y[val_idx],y[test_idx]
    scaler=StandardScaler(); X_train=scaler.fit_transform(X_train)[...,None].astype(np.float32)
    X_val=scaler.transform(X_val)[...,None].astype(np.float32)
    X_test=scaler.transform(X_test)[...,None].astype(np.float32)
    with open(OUT_DIR/'scaler.pkl','wb') as f: pickle.dump(scaler,f)
    classes_idx=np.unique(y_train)
    cw=compute_class_weight(class_weight='balanced',classes=classes_idx,y=y_train)
    class_weight={int(i):float(w) for i,w in zip(classes_idx,cw)}
    model=build_cnn((X_train.shape[1],1),num_classes); model.summary()
    print('Train/validation/test:',len(y_train),len(y_val),len(y_test))
    history_rows=[]; t0=time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        h=model.fit(X_train,y_train,validation_data=(X_val,y_val),epochs=1,
                    batch_size=BATCH_SIZE,class_weight=class_weight,verbose=1)
        pred=np.argmax(model.predict(X_val,batch_size=1024,verbose=0),axis=1) if num_classes>2 else (model.predict(X_val,batch_size=1024,verbose=0).reshape(-1)>=.5).astype(int)
        mf1=precision_recall_fscore_support(y_val,pred,average='macro',zero_division=0)[2]
        history_rows.append({'epoch':epoch,'train_loss':h.history['loss'][0],
                             'val_loss':h.history['val_loss'][0],'val_macro_f1':mf1})
        pd.DataFrame(history_rows).to_csv(OUT_DIR/'standalone_metrics_log.csv',index=False)
    probs=model.predict(X_test,batch_size=1024,verbose=0)
    y_pred=np.argmax(probs,axis=1) if num_classes>2 else (probs.reshape(-1)>=.5).astype(int)
    acc=accuracy_score(y_test,y_pred)
    mp,mr,mf1,_=precision_recall_fscore_support(y_test,y_pred,average='macro',zero_division=0)
    wp,wr,wf1,_=precision_recall_fscore_support(y_test,y_pred,average='weighted',zero_division=0)
    pd.DataFrame([{'method':'Standalone','client_id':CLIENT_ID,'seed':SEED,'epochs':EPOCHS,
                   'accuracy':acc,'macro_precision':mp,'macro_recall':mr,'macro_f1':mf1,
                   'weighted_precision':wp,'weighted_recall':wr,'weighted_f1':wf1,
                   'test_samples':len(y_test),'total_train_time_sec':time.perf_counter()-t0}]).to_csv(OUT_DIR/'final_metrics.csv',index=False)
    save_seed_results('client1', SEED, y_test, y_pred, class_names)
    print('Accuracy:',acc,'Macro-F1:',mf1,'Weighted-F1:',wf1)
    print(classification_report(y_test,y_pred,labels=np.arange(num_classes),target_names=class_names,zero_division=0))
    cm=confusion_matrix(y_test,y_pred,labels=np.arange(num_classes))
    pd.DataFrame(cm,index=class_names,columns=class_names).to_csv(OUT_DIR/'confusion_matrix.csv')
    pd.DataFrame({'seed':SEED,'client_id':CLIENT_ID,'test_row':np.arange(len(y_test)),
                  'original_csv_row_id':original_row_ids[test_idx],
                  'true_class_id':y_test,'pred_class_id':y_pred}).to_csv(OUT_DIR/'predictions.csv',index=False)
    pd.DataFrame({'class_id':np.arange(num_classes),'class_name':class_names}).to_csv(OUT_DIR/'class_mapping.csv',index=False)
    model.save(OUT_DIR/'final_standalone_model.keras')
    embedding_model=models.Model(model.input,model.get_layer('shared_dense').output)
    embeddings=embedding_model.predict(X_test[common_positions],batch_size=1024,verbose=0)
    labels=y_test[common_positions]
    emb_df=pd.DataFrame(embeddings,columns=[f'shared_dim_{i+1}' for i in range(SHARED_DIM)])
    emb_df.insert(0,'original_csv_row_id',common_original_rows)
    emb_df['label_id']=labels; emb_df['label_name']=class_names[labels]
    emb_df['pred_class_id']=y_pred[common_positions]
    emb_df.to_csv(REP_DIR/f'test_embeddings_seed{SEED}.csv',index=False)
    np.savez_compressed(REP_DIR/'test_embeddings.npz',embeddings=embeddings,labels=labels,original_csv_row_ids=common_original_rows)
    summary={'seed':SEED,'n_embeddings':len(embeddings),'shared_dim':SHARED_DIM}
    if len(np.unique(labels))>1:
        sil_n=min(2000,len(labels))
        sil_pos=np.arange(len(labels))
        if len(labels)>sil_n:
            sil_pos,_=train_test_split(sil_pos,train_size=sil_n,random_state=SEED,stratify=labels)
        summary['silhouette_8d_euclidean']=float(silhouette_score(embeddings[sil_pos],labels[sil_pos]))
    train_probe_n=min(30000,len(y_train))
    train_probe_pos=np.arange(len(y_train))
    if len(train_probe_pos)>train_probe_n:
        train_probe_pos,_=train_test_split(train_probe_pos,train_size=train_probe_n,random_state=SEED,stratify=y_train)
    train_embeddings=embedding_model.predict(X_train[train_probe_pos],batch_size=1024,verbose=0)
    probe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED))
    probe.fit(train_embeddings,y_train[train_probe_pos]); probe_pred=probe.predict(embeddings)
    summary['linear_probe_macro_f1']=float(precision_recall_fscore_support(labels,probe_pred,average='macro',zero_division=0)[2])
    pd.DataFrame([summary]).to_csv(REP_DIR/'representation_summary.csv',index=False)
    pd.DataFrame({'class_id':np.arange(num_classes),'class_name':class_names,
                  'probe_f1':precision_recall_fscore_support(labels,probe_pred,labels=np.arange(num_classes),average=None,zero_division=0)[2],
                  'model_f1':precision_recall_fscore_support(labels,y_pred[common_positions],labels=np.arange(num_classes),average=None,zero_division=0)[2]}).to_csv(REP_DIR/'classwise_probe_vs_model.csv',index=False)
    if len(embeddings)>2:
        save_projection('PCA',PCA(n_components=2).fit_transform(embeddings),labels,common_original_rows,class_names)
        save_projection('TSNE',TSNE(n_components=2,perplexity=min(30,len(embeddings)-1),init='pca',learning_rate='auto',random_state=SEED).fit_transform(embeddings),labels,common_original_rows,class_names)
        if umap is not None:
            save_projection('UMAP',umap.UMAP(n_components=2,n_neighbors=min(15,len(embeddings)-1),min_dist=.1,random_state=SEED).fit_transform(embeddings),labels,common_original_rows,class_names)
        else: print('UMAP unavailable; install umap-learn to generate UMAP plots')
    print('Saved results:',OUT_DIR)
    print('Matched subset SHA256:',metadata['common_original_row_ids_sha256'])

if __name__=='__main__': main()
