import pandas as pd
import numpy as np
import os

# ============================================================
# PATHS
# ============================================================
INPUT_PATH = "/Users/azizahalq/Desktop/PFTL_project2/Datasets_processed/D4_CICIDS2017/Merged_ALL_CIC_IDS_2017_TOTAL_200K.csv"
OUT_PATH   = "/Users/azizahalq/Desktop/PFTL_project2/Datasets_processed/D4_CICIDS2017/Merged_ALL_CIC_IDS_2017_TOTAL_200K_CLEAN_FINAL.csv"

LABEL_COL = "Label"

# ============================================================
# LOAD
# ============================================================
df = pd.read_csv(INPUT_PATH, low_memory=False)

print("Samples:", len(df))
print("Columns:", df.shape[1])

# ============================================================
# FIX COLUMN NAMES
# ============================================================
df.columns = (
    df.columns.astype(str)
      .str.replace("\ufeff", "", regex=False)
      .str.strip()
)

# Ensure label column exists
if LABEL_COL not in df.columns:
    label_like = [c for c in df.columns if "label" in c.lower()]
    if len(label_like) == 1:
        df = df.rename(columns={label_like[0]: LABEL_COL})
    else:
        raise ValueError("Label column not found")

# ============================================================
# CLEAN LABEL STRINGS
# ============================================================
df[LABEL_COL] = (
    df[LABEL_COL].astype(str)
      .str.replace("\ufeff", "", regex=False)
      .str.replace("�", "-", regex=False)
      .str.replace(r"\s+", " ", regex=True)
      .str.strip()
)

print("\nLabel distribution:")
print(df[LABEL_COL].value_counts())

# ============================================================
# FEATURE CLEANING
# ============================================================
X = df.drop(columns=[LABEL_COL])

# Convert all to numeric
X = X.apply(pd.to_numeric, errors="coerce")

# Replace inf/-inf with NaN
X = X.replace([np.inf, -np.inf], np.nan)

# Fill NaN with 0
X = X.fillna(0)

# ============================================================
# CLIP EXTREME VALUES (VERY IMPORTANT FOR CIC DATA)
# ============================================================
for col in X.columns:
    vals = X[col].values
    if np.all(vals == 0):
        continue

    lo = np.percentile(vals, 0.1)
    hi = np.percentile(vals, 99.9)

    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        X[col] = np.clip(vals, lo, hi)

# ============================================================
# FINAL SAFETY CHECK
# ============================================================
X_np = X.values

if not np.isfinite(X_np).all():
    bad = np.where(~np.isfinite(X_np))
    raise ValueError(f"Non-finite values remain at row {bad[0][0]}, col {bad[1][0]}")

print("\nAll features are finite and safe.")

# ============================================================
# SAVE CLEAN DATASET
# ============================================================
clean_df = pd.concat([X, df[LABEL_COL]], axis=1)
clean_df.to_csv(OUT_PATH, index=False)

print("\nSaved clean dataset to:")
print(OUT_PATH)
