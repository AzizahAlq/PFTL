#!/usr/bin/env python3.10

from pathlib import Path as _FixedPath
import sys as _fixed_sys
import os as _fixed_os
_fixed_os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
_fixed_sys.path.insert(0, str(_FixedPath(__file__).resolve().parents[1]))
import fixed_protocol as _fixed
SPLIT_SEED = _fixed.SPLIT_SEED
from standalone_seed_results import save_seed_results
# Standalone Client 4 CIC-IDS-2017 — matched PFTL split and representation analysis.
import os, time, csv, random, json, hashlib
from datetime import datetime
import numpy as np
import pandas as pd
SEED = int(os.environ.get("SEED", "123"))
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
random.seed(SEED)
np.random.seed(SEED)
import tensorflow as tf
tf.keras.utils.set_random_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, silhouette_score)
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tensorflow.keras import layers, models, optimizers, callbacks

CSV_PATH = str(_fixed.dataset_path("client4"))
LABEL_COL = "semantic_label"
# Corrected missing leading slash in the original output path.
OUT_DIR = os.environ.get("OUT_DIR", str(_fixed.default_output("Standalone", "client4", SEED, None)))
os.makedirs(OUT_DIR, exist_ok=True)
EPOCH_LOG_CSV = os.path.join(OUT_DIR, 'standalone_client4_epoch_log.csv')
RUN_SUMMARY_CSV = os.path.join(OUT_DIR, 'standalone_client4_run_summary.csv')
TEST_SIZE = 0.15
VAL_SIZE_FROM_TRAIN = 0.15 / (1.0 - TEST_SIZE)
EPOCHS = int(os.environ.get("NUM_ROUNDS", "20"))
BATCH_SIZE = 2048
LR = 1e-3
PRIVATE_DIM = 16
SHARED_DIM = 8

def now_str():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def ensure_csv_headers():
    if not os.path.exists(EPOCH_LOG_CSV):
        with open(EPOCH_LOG_CSV, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch','train_loss','train_acc','val_loss','val_acc',
                'val_macro_precision','val_macro_recall','val_macro_f1','val_weighted_f1',
                'epoch_time_sec','total_time_sec','timestamp'])
    if not os.path.exists(RUN_SUMMARY_CSV):
        with open(RUN_SUMMARY_CSV, 'w', newline='') as f:
            csv.writer(f).writerow(['timestamp','seed','samples_total','features','classes',
                'train_n','val_n','test_n','test_accuracy','test_macro_precision',
                'test_macro_recall','test_macro_f1','test_weighted_precision',
                'test_weighted_recall','test_weighted_f1','total_train_time_sec'])

class EpochCSVLogger(callbacks.Callback):
    def __init__(self, X_val, y_val, num_classes):
        super().__init__()
        self.X_val, self.y_val, self.num_classes = X_val, y_val, int(num_classes)
    def on_train_begin(self, logs=None):
        self.t0_all = time.perf_counter()
    def on_epoch_begin(self, epoch, logs=None):
        self.t0_epoch = time.perf_counter()
    def on_epoch_end(self, epoch, logs=None):
        epoch_time = time.perf_counter() - self.t0_epoch
        total_time = time.perf_counter() - self.t0_all
        probs = self.model.predict(self.X_val, batch_size=2048, verbose=0)
        y_pred = ((probs.reshape(-1) >= 0.5).astype(int) if self.num_classes == 2
                  else np.argmax(probs, axis=1))
        mp, mr, mf1, _ = precision_recall_fscore_support(self.y_val, y_pred, average='macro', zero_division=0)
        _, _, wf1, _ = precision_recall_fscore_support(self.y_val, y_pred, average='weighted', zero_division=0)
        logs = logs or {}
        with open(EPOCH_LOG_CSV, 'a', newline='') as f:
            csv.writer(f).writerow([epoch+1, f"{float(logs.get('loss', np.nan)):.6f}",
                f"{float(logs.get('accuracy', np.nan)):.6f}",
                f"{float(logs.get('val_loss', np.nan)):.6f}",
                f"{float(logs.get('val_accuracy', np.nan)):.6f}",
                f'{mp:.6f}', f'{mr:.6f}', f'{mf1:.6f}', f'{wf1:.6f}',
                f'{epoch_time:.4f}', f'{total_time:.4f}', now_str()])

def build_cnn(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, 3, padding='valid', activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv1D(128, 3, padding='valid', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv1D(128, 3, padding='valid', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(PRIVATE_DIM, activation='relu', name='private_dense')(x)
    x = layers.Dense(SHARED_DIM, activation='relu', name='shared_dense')(x)
    if num_classes == 2:
        out = layers.Dense(1, activation='sigmoid', name='y_out')(x)
        loss = 'binary_crossentropy'
        metrics = [tf.keras.metrics.BinaryAccuracy(name='accuracy')]
    else:
        out = layers.Dense(num_classes, activation='softmax', name='y_out')(x)
        loss = 'sparse_categorical_crossentropy'
        metrics = [tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')]
    model = models.Model(inp, out, name='Standalone_Client4_CNN')
    model.compile(optimizer=optimizers.Adam(learning_rate=LR, clipnorm=1.0), loss=loss, metrics=metrics)
    return model

def export_representation(model, X_train, y_train, X_test, y_test, test_rows, sample_positions, le):
    rep_dir = os.path.join(OUT_DIR, 'representation_v2')
    os.makedirs(rep_dir, exist_ok=True)
    encoder = models.Model(inputs=model.inputs, outputs=model.get_layer('shared_dense').output)
    X_vis = X_test[sample_positions]
    y_vis = y_test[sample_positions]
    row_ids = test_rows[sample_positions]
    embeddings = encoder.predict(X_vis, batch_size=1024, verbose=0)
    if embeddings.ndim != 2 or embeddings.shape[1] != SHARED_DIM:
        raise ValueError(f'Expected (N,{SHARED_DIM}) embeddings, got {embeddings.shape}')
    frame = pd.DataFrame(embeddings, columns=[f'shared_dim_{i+1}' for i in range(SHARED_DIM)])
    frame.insert(0, 'original_csv_row_id', row_ids)
    frame['label_id'] = y_vis
    frame['label_name'] = le.inverse_transform(y_vis)
    frame.to_csv(os.path.join(rep_dir, f'test_embeddings_seed{SEED}.csv'), index=False)
    np.savez_compressed(os.path.join(rep_dir, 'test_embeddings.npz'), embeddings=embeddings,
                        label_ids=y_vis, original_csv_row_ids=row_ids)
    summary = {'seed': SEED, 'samples': len(y_vis), 'embedding_dim': SHARED_DIM}
    if len(np.unique(y_vis)) > 1 and len(embeddings) > len(np.unique(y_vis)):
        sil_idx = np.arange(len(y_vis))
        if len(sil_idx) > 2000:
            sil_idx, _ = train_test_split(sil_idx, train_size=2000, random_state=SEED,
                                          stratify=y_vis)
        try:
            summary['silhouette'] = float(silhouette_score(embeddings[sil_idx], y_vis[sil_idx]))
        except ValueError as exc:
            summary['silhouette_error'] = str(exc)
    # Linear probe trained on TRAIN embeddings, evaluated on TEST embeddings.
    probe_positions = np.arange(len(y_train))
    if len(probe_positions) > 20000:
        probe_positions, _ = train_test_split(probe_positions, train_size=20000,
                                              random_state=SEED, stratify=y_train)
    probe_X = encoder.predict(X_train[probe_positions], batch_size=1024, verbose=0)
    if len(np.unique(y_train[probe_positions])) > 1:
        probe = LogisticRegression(max_iter=1000, random_state=SEED)
        probe.fit(probe_X, y_train[probe_positions])
        probe_preds = probe.predict(embeddings)
        summary['linear_probe_accuracy'] = float(accuracy_score(y_vis, probe_preds))
        summary['linear_probe_macro_f1'] = float(precision_recall_fscore_support(
            y_vis, probe_preds, average='macro', zero_division=0)[2])
        pd.DataFrame({'original_csv_row_id': row_ids, 'true_class_id': y_vis,
                      'linear_probe_pred_class_id': probe_preds}).to_csv(
                          os.path.join(rep_dir, 'linear_probe_predictions.csv'), index=False)
    pd.DataFrame([summary]).to_csv(os.path.join(rep_dir, 'representation_summary.csv'), index=False)
    if len(embeddings) >= 3:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        def save_projection(coords, name):
            pd.DataFrame({'original_csv_row_id': row_ids, f'{name.lower()}_1': coords[:, 0],
                          f'{name.lower()}_2': coords[:, 1], 'label_id': y_vis,
                          'label_name': le.inverse_transform(y_vis)}).to_csv(
                              os.path.join(rep_dir, f'{name.lower()}_coordinates.csv'), index=False)
            fig, ax = plt.subplots(figsize=(10, 8))
            for class_id in np.unique(y_vis):
                mask = y_vis == class_id
                ax.scatter(coords[mask, 0], coords[mask, 1], s=7, alpha=0.65,
                           label=str(le.classes_[class_id]))
            ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=7)
            ax.set_title(f'Standalone Client 4 — {name} (seed {SEED})')
            fig.tight_layout()
            fig.savefig(os.path.join(rep_dir, f'{name.lower()}.png'), dpi=220, bbox_inches='tight')
            plt.close(fig)
        pca = PCA(n_components=2, random_state=SEED).fit_transform(embeddings)
        save_projection(pca, 'PCA')
        tsne = TSNE(n_components=2, perplexity=min(30, max(1, len(embeddings)-1)),
                    random_state=SEED, init='pca', learning_rate='auto').fit_transform(embeddings)
        save_projection(tsne, 'TSNE')
        try:
            import umap.umap_ as umap
            umap_coords = umap.UMAP(n_components=2, n_neighbors=min(15, len(embeddings)-1),
                                     min_dist=0.1, random_state=SEED).fit_transform(embeddings)
            save_projection(umap_coords, 'UMAP')
        except ImportError:
            print('UMAP not installed; optional: pip install umap-learn')
    print('Representation analysis saved to:', rep_dir)

def main():
    ensure_csv_headers()
    df = _fixed.read_frame("client4", CSV_PATH, OUT_DIR)
    df.columns = df.columns.astype(str).str.replace('\ufeff', '', regex=False).str.strip()
    if LABEL_COL not in df.columns:
        raise ValueError(f"Label column '{LABEL_COL}' not found. Available columns: {list(df.columns)}")
    y_raw = (df[LABEL_COL].astype(str).str.replace('\ufeff', '', regex=False)
             .str.replace('�', '-', regex=False).str.replace(r'\s+', ' ', regex=True)
             .str.strip().values)
    X_df = _fixed.features(df)
    X_df = X_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = X_df.values.astype(np.float32)
    le = LabelEncoder()
    y = _fixed.encode(le, df, "client4")
    num_classes = len(le.classes_)
    # Exactly the same two-stage stratified split of original CSV row positions as PFTL Client 4.
    original_rows = np.arange(len(y), dtype=np.int64)
    trainval_rows, test_rows = _fixed.partition("client4", "test", original_rows, stratify=y)
    train_rows, val_rows = _fixed.partition("client4", "validation", trainval_rows, stratify=y[trainval_rows])
    X_train, y_train = X[train_rows], y[train_rows]
    X_val, y_val = X[val_rows], y[val_rows]
    X_test, y_test = X[test_rows], y[test_rows]
    sample_positions = np.arange(len(test_rows))
    if len(sample_positions) > 5000:
        sample_positions, _ = _fixed.partition("client4", "common", sample_positions, stratify=y_test)
    sample_positions = np.sort(sample_positions)
    common_row_ids = test_rows[sample_positions]
    manifest = pd.DataFrame({'original_csv_row_id': np.concatenate([train_rows, val_rows, test_rows]),
                             'split': (['train'] * len(train_rows) + ['validation'] * len(val_rows)
                                       + ['test'] * len(test_rows)),
                             'class_id': np.concatenate([y_train, y_val, y_test])})
    manifest['class_name'] = [str(le.classes_[i]) for i in manifest['class_id']]
    manifest['common_5000'] = manifest['original_csv_row_id'].isin(common_row_ids).astype(int)
    manifest.to_csv(os.path.join(OUT_DIR, 'split_manifest.csv'), index=False)
    with open(os.path.join(OUT_DIR, 'split_metadata.json'), 'w') as f:
        json.dump({'seed': SEED, 'dataset': CSV_PATH, 'dataset_sha256': sha256_file(CSV_PATH),
                   'rows': len(y), 'train': len(train_rows), 'validation': len(val_rows),
                   'test': len(test_rows), 'common_test_samples': len(sample_positions),
                   'common_test_original_row_ids_sha256': hashlib.sha256(
                       np.sort(common_row_ids).astype('<i8').tobytes()).hexdigest()}, f, indent=2)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)[..., np.newaxis]
    X_val = scaler.transform(X_val)[..., np.newaxis]
    X_test = scaler.transform(X_test)[..., np.newaxis]
    classes_idx = np.unique(y_train)
    cw = compute_class_weight(class_weight='balanced', classes=classes_idx, y=y_train)
    class_weight = {int(i): float(w) for i, w in zip(classes_idx, cw)}
    model = build_cnn((X_train.shape[1], 1), num_classes)
    model.summary()
    t0 = time.perf_counter()
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS,
              batch_size=BATCH_SIZE, class_weight=class_weight,
              callbacks=[EpochCSVLogger(X_val, y_val, num_classes)], verbose=1)
    total_train_time = time.perf_counter() - t0
    probs = model.predict(X_test, batch_size=2048, verbose=0)
    y_pred = ((probs.reshape(-1) >= 0.5).astype(int) if num_classes == 2
              else np.argmax(probs, axis=1))
    acc = float(accuracy_score(y_test, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
    print('\n===== STANDALONE RESULTS =====')
    print(f'Accuracy: {acc:.6f} | Macro-P: {mp:.6f} | Macro-R: {mr:.6f} | Macro-F1: {mf1:.6f}')
    print(f'Weighted-P: {wp:.6f} | Weighted-R: {wr:.6f} | Weighted-F1: {wf1:.6f}')
    print(classification_report(y_test, y_pred, labels=np.arange(num_classes),
                                target_names=[str(c) for c in le.classes_], zero_division=0))
    save_seed_results('client4', SEED, y_test, y_pred, le.classes_)
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(num_classes))
    print(cm)
    with open(RUN_SUMMARY_CSV, 'a', newline='') as f:
        csv.writer(f).writerow([now_str(), SEED, len(X), X.shape[1], num_classes,
            len(X_train), len(X_val), len(X_test), f'{acc:.6f}', f'{mp:.6f}', f'{mr:.6f}',
            f'{mf1:.6f}', f'{wp:.6f}', f'{wr:.6f}', f'{wf1:.6f}', f'{total_train_time:.4f}'])
    pd.DataFrame({'original_csv_row_id': test_rows, 'test_row': np.arange(len(test_rows)),
                  'true_class_id': y_test, 'pred_class_id': y_pred,
                  'true_class_name': le.inverse_transform(y_test),
                  'pred_class_name': le.inverse_transform(y_pred)}).to_csv(
                      os.path.join(OUT_DIR, 'predictions.csv'), index=False)
    pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(
        os.path.join(OUT_DIR, 'confusion_matrix.csv'))
    model.save(os.path.join(OUT_DIR, f'standalone_client4_final_seed{SEED}.keras'))
    export_representation(model, X_train, y_train, X_test, y_test, test_rows, sample_positions, le)
    print('DONE. Logs saved to:', OUT_DIR)

if __name__ == '__main__':
    main()
