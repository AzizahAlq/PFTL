#!/usr/bin/env python3.10
"""Standalone Phase One binary baseline derived from corresponding PFTL client.
No aggregation, shared weights exchange, or gRPC. Identical local architecture,
splits, optimizer, class weighting and total local epochs (NUM_ROUNDS*LOCAL_EPOCHS).
"""
import os,random,time,csv,json
from pathlib import Path
SEED=int(os.environ.get('SEED','190'))
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))
os.environ['PYTHONHASHSEED']=str(SEED)
os.environ['TF_DETERMINISTIC_OPS']='1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import numpy as np
random.seed(SEED);np.random.seed(SEED)
import pandas as pd
import tensorflow as tf
tf.random.set_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
from tensorflow.keras import models,layers,initializers,optimizers

DATA_PATH = "/Users/azizahalq/Desktop/PFTL/datasets/phase_one_datasets/client1_CIC-IoT-2022.csv"
LABEL_COL = "binary_label"
TEST_SIZE = 0.15
VAL_SIZE = 0.15
CONV_FILTERS = 4
PRIVATE_DIM = 4
SHARED_DIM = 4
LR = 1e-3
BATCH_SIZE = 256
LOCAL_EPOCHS = 1
NUM_ROUNDS = 8
DATASET_NAME = "CIC-IoT-2022"
DATA_PATH=os.environ.get("CSV_PATH_CLIENT1",DATA_PATH)
CLIENT_ID="client1"


def load_dataset():
    df = pd.read_csv(DATA_PATH, encoding="ISO-8859-1", low_memory=False)
    df.columns = df.columns.str.strip()

    if LABEL_COL not in df.columns:
        raise ValueError(f"[{CLIENT_ID}] '{LABEL_COL}' not found. Example cols: {df.columns.tolist()[:25]}")

    # Match the FedProx Phase One label-validation protocol before splitting.
    numeric_labels = pd.to_numeric(df[LABEL_COL], errors="coerce")
    valid = numeric_labels.notna() & np.isfinite(numeric_labels) & numeric_labels.isin([0, 1])
    invalid_count = int((~valid).sum())
    print(f"[{CLIENT_ID}] Dropping {invalid_count} records with invalid binary labels", flush=True)
    df = df.loc[valid].copy()
    y = numeric_labels.loc[valid].astype(int)
    if y.nunique() != 2:
        raise ValueError(f"[{CLIENT_ID}] Expected labels 0 and 1; found {sorted(y.unique().tolist())}")
    print(f"[{CLIENT_ID}] Retained {len(df)} rows; class counts: {y.value_counts().to_dict()}", flush=True)

    X = df.drop(columns=[LABEL_COL], errors="ignore")
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Split: Test = 20% of total
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y
    )

    # Val = 10% of total => 0.10 / 0.80 = 0.125 of trainval
    val_frac = VAL_SIZE / (1.0 - TEST_SIZE)  # 0.125
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_frac, random_state=SPLIT_SEED, stratify=y_trainval
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    nf = X_train.shape[1]
    X_train = X_train.astype("float32").reshape((-1, nf, 1))
    X_val   = X_val.astype("float32").reshape((-1, nf, 1))
    X_test  = X_test.astype("float32").reshape((-1, nf, 1))

    return X_train, X_val, X_test, y_train.values, y_val.values, y_test.values, nf

def build_model(input_steps):
    ki = initializers.GlorotUniform(seed=SEED)
    bi = initializers.Zeros()

    return models.Sequential([
        layers.Input(shape=(input_steps, 1)),
        layers.Conv1D(CONV_FILTERS, 5, activation="relu", padding="same", name="input_adapter",
                      kernel_initializer=ki, bias_initializer=bi),
        layers.MaxPooling1D(2),
        layers.GlobalAveragePooling1D(),
        layers.Dense(PRIVATE_DIM, activation="relu", name="feat1",
                     kernel_initializer=ki, bias_initializer=bi),
        layers.Dense(SHARED_DIM, activation="relu", name="shared_dense",
                     kernel_initializer=ki, bias_initializer=bi),
        layers.Dense(1, activation="sigmoid", name="clf",
                     kernel_initializer=ki, bias_initializer=bi),
    ])

def main():
    Xtr,Xva,Xte,ytr,yva,yte,nf=load_dataset()
    classes=np.unique(ytr)
    weights=class_weight.compute_class_weight(class_weight='balanced',classes=classes,y=ytr)
    cw={int(c):float(w) for c,w in zip(classes,weights)}
    model=build_model(nf)
    model.compile(optimizer=optimizers.Adam(learning_rate=LR,clipnorm=1.0),
                  loss='binary_crossentropy',metrics=[tf.keras.metrics.BinaryAccuracy(name='accuracy')])
    t0=time.perf_counter()
    model.fit(Xtr,ytr,epochs=NUM_ROUNDS*LOCAL_EPOCHS,batch_size=BATCH_SIZE,
              class_weight=cw,validation_data=(Xva,yva),shuffle=True,verbose=0)
    elapsed=time.perf_counter()-t0
    prob=model.predict(Xte,batch_size=BATCH_SIZE,verbose=0).reshape(-1)
    pred=(prob>=0.5).astype(int)
    mp,mr,mf,_=precision_recall_fscore_support(yte,pred,average='macro',zero_division=0)
    wp,wr,wf,_=precision_recall_fscore_support(yte,pred,average='weighted',zero_division=0)
    acc=accuracy_score(yte,pred)
    result=dict(method='Standalone',client=CLIENT_ID,dataset=DATASET_NAME,seed=SEED,split_seed=SPLIT_SEED,
                test_accuracy=float(acc),test_macro_precision=float(mp),test_macro_recall=float(mr),test_macro_f1=float(mf),
                test_weighted_precision=float(wp),test_weighted_recall=float(wr),test_weighted_f1=float(wf),
                training_time_sec=float(elapsed),train_samples=len(ytr),val_samples=len(yva),test_samples=len(yte),
                model_parameters=int(model.count_params()))
    print('FINAL_RESULT_JSON='+json.dumps(result),flush=True)
if __name__=='__main__':main()
