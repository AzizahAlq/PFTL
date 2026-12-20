import pandas as pd
import numpy as np

# ======================================================
# Dataset Path
# ======================================================
CSV_PATH = "/nfs/aalqahtani/PFTL_Multi_class/M_PFTL_codes/Multi_class_Datasets/D2_cic_iot_2023_200k_keep_selected_new.csv"

LABEL_COL = "Label"

# ======================================================
# Load Dataset
# ======================================================
df = pd.read_csv(CSV_PATH, low_memory=False)

# Clean column names
df.columns = (
    df.columns.astype(str)
    .str.replace("\ufeff", "", regex=False)
    .str.strip()
)

print("="*80)
print("FIRST 10 ROWS")
print("="*80)
print(df.head(10))

print("\n" + "="*80)
print("LAST 10 ROWS")
print("="*80)
print(df.tail(10))

print("\n" + "="*80)
print("DATASET SHAPE")
print("="*80)
print(f"Rows    : {df.shape[0]:,}")
print(f"Columns : {df.shape[1]}")

print("\n" + "="*80)
print("COLUMN NAMES")
print("="*80)
for i, col in enumerate(df.columns):
    print(f"{i+1:3d}. {col}")

print("\n" + "="*80)
print("DATA TYPES")
print("="*80)
print(df.dtypes)

print("\n" + "="*80)
print("NUMERIC SUMMARY")
print("="*80)
print(df.describe().T)

print("\n" + "="*80)
print("MISSING VALUES")
print("="*80)
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(missing)

print("\n" + "="*80)
print(f"CLASS DISTRIBUTION ({LABEL_COL})")
print("="*80)

labels = (
    df[LABEL_COL]
    .astype(str)
    .str.replace("\ufeff", "", regex=False)
    .str.replace("�", "-", regex=False)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

print(labels.value_counts())

print("\n" + "="*80)
print("CLASS PERCENTAGES")
print("="*80)
print((labels.value_counts(normalize=True)*100).round(3))

print("\n" + "="*80)
print("UNIQUE CLASSES")
print("="*80)
print(labels.unique())
print(f"\nTotal Classes: {labels.nunique()}")