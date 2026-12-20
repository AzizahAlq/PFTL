#!/usr/bin/env python3
"""Canonical, immutable train/validation/test and representation subset for FL baselines.

Create once per client and seed, then load in every baseline. Original row positions
are retained. The manifest is bound to the exact CSV bytes and configuration.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

DEFAULT_EXCLUDE = ("Label", "Attack", "binary_label", "local_label", "semantic_label", "original_label")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_labels(series):
    return (series.astype(str).str.replace("\ufeff", "", regex=False)
            .str.replace("\ufffd", "-", regex=False)
            .str.replace(r"\s+", " ", regex=True).str.strip())


def load_canonical(csv_path, label_col, exclude_cols):
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names after cleaning")
    if label_col not in df.columns:
        raise ValueError(f"Label column {label_col!r} not found")
    labels = clean_labels(df[label_col])
    if labels.isna().any() or labels.eq("").any():
        raise ValueError("Missing labels")
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels).astype(np.int32)
    excluded = set(exclude_cols) | {label_col}
    features = df.drop(columns=[c for c in excluded if c in df.columns])
    features = features.select_dtypes(include=[np.number]).copy()
    if features.empty or features.shape[1] == 0:
        raise ValueError("No numeric feature columns")
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = features.to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Features contain non-finite values after conversion")
    return X, y, encoder, features.columns.tolist()


def create(csv_path, out_dir, label_col="Label", seed=123, subset_size=5000,
           exclude_cols=DEFAULT_EXCLUDE):
    csv_path = Path(csv_path).resolve()
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}. Never overwrite an existing split.")
    X, y, encoder, columns = load_canonical(csv_path, label_col, exclude_cols)
    rows = np.arange(len(y), dtype=np.int64)
    train_val, test = train_test_split(rows, test_size=0.15,
                                       random_state=seed, stratify=y)
    train, val = train_test_split(train_val, test_size=0.15 / 0.85,
                                  random_state=seed, stratify=y[train_val])
    if subset_size > len(test):
        raise ValueError(f"Requested {subset_size} samples, test set has {len(test)}")
    if subset_size == len(test):
        subset = test.copy()
    else:
        # Stratify the positions IN THE ORDER OF THE SAVED TEST ARRAY.
        positions = np.arange(len(test), dtype=np.int64)
        chosen, _ = train_test_split(positions, train_size=subset_size,
                                      random_state=seed, stratify=y[test])
        subset = test[chosen]
    if len(set(train) & set(val)) or len(set(train) & set(test)) or len(set(val) & set(test)):
        raise AssertionError("Train/validation/test overlap")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "split_indices.npz", train_idx=train, val_idx=val,
                        test_idx=test, common_idx=subset)
    pd.DataFrame({"original_row": subset, "label_id": y[subset],
                  "label_name": encoder.inverse_transform(y[subset])}).to_csv(
                      out_dir / "common_5000_manifest.csv", index=False)
    meta = {"csv_path": str(csv_path), "csv_sha256": sha256_file(csv_path),
            "label_col": label_col, "exclude_cols": list(exclude_cols),
            "seed": seed, "n_rows": len(y), "n_features": len(columns),
            "feature_columns": columns, "class_names": encoder.classes_.tolist(),
            "train_count": len(train), "val_count": len(val), "test_count": len(test),
            "subset_count": len(subset), "protocol": "stratified 70/15/15; stratified fixed test subset"}
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Created immutable split: {out_dir}")
    print(json.dumps({k: meta[k] for k in ("train_count", "val_count", "test_count", "subset_count", "class_names")}, indent=2))


def load(csv_path, out_dir, cnn=False, scale=True):
    """Return a dict of arrays and metadata, validating CSV identity and feature order."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    csv_path = Path(csv_path).resolve()
    if sha256_file(csv_path) != meta["csv_sha256"]:
        raise ValueError("Dataset bytes differ from split creation; refuse to misalign rows")
    X, y, encoder, cols = load_canonical(csv_path, meta["label_col"], meta["exclude_cols"])
    if cols != meta["feature_columns"] or encoder.classes_.tolist() != meta["class_names"]:
        raise ValueError("Feature order or canonical label mapping differs")
    with np.load(out_dir / "split_indices.npz") as s:
        train, val, test, common = (s[k].copy() for k in ("train_idx", "val_idx", "test_idx", "common_idx"))
    if len(y) != meta["n_rows"] or not np.isin(common, test).all():
        raise ValueError("Split metadata or subset inconsistent")
    scaler = StandardScaler() if scale else None
    if scale:
        scaler.fit(X[train])
    def features(idx):
        arr = scaler.transform(X[idx]).astype(np.float32) if scale else X[idx].copy()
        return arr[..., None] if cnn else arr
    return {"X_train": features(train), "X_val": features(val),
            "X_test": features(test), "X_common": features(common),
            "y_train": y[train], "y_val": y[val], "y_test": y[test],
            "y_common": y[common], "train_idx": train, "val_idx": val,
            "test_idx": test, "common_idx": common,
            "common_test_positions": pd.Index(test).get_indexer(common),
            "class_names": meta["class_names"], "feature_columns": cols,
            "scaler": scaler, "metadata": meta}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["create", "verify"])
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label-col", default="Label")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--subset-size", type=int, default=5000)
    p.add_argument("--exclude-cols", nargs="*", default=list(DEFAULT_EXCLUDE))
    args = p.parse_args()
    if args.command == "create":
        create(args.csv, args.out, args.label_col, args.seed, args.subset_size, args.exclude_cols)
    else:
        d = load(args.csv, args.out)
        print("Verified", len(d["train_idx"]), len(d["val_idx"]), len(d["test_idx"]), len(d["common_idx"]))
        print(pd.Series(np.array(d["class_names"])[d["y_common"]]).value_counts().sort_index())


if __name__ == "__main__":
    main()
