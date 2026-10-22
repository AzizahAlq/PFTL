# ============================================================
# Client 5 – CIC-IDS-2017 (NEW DATASET)
# Analysis + Horizontal Label Distribution Plots ONLY
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# CONFIG
# -------------------------------
INPUT_PATH = "/Users/azizahalq/Desktop/HPFTL_project/Datasets_processed/D3_CICIDS2017/clients_10_3labels/client10.csv"
LABEL_COL = "Label"

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv(INPUT_PATH, low_memory=False)
assert LABEL_COL in df.columns, "Label column not found."

print("\n=== DATASET LOADED ===")
print("Shape:", df.shape)

# -------------------------------
# 2. Clean label strings
# -------------------------------
df[LABEL_COL] = (
    df[LABEL_COL].astype(str)
      .str.replace("\ufeff", "", regex=False)
      .str.replace("�", "-", regex=False)
      .str.replace(r"\s+", " ", regex=True)
      .str.strip()
)

# -------------------------------
# 3. Label distribution (FINAL DATASET)
# -------------------------------
print("\n===== FINAL LABEL DISTRIBUTION =====")
label_counts = df[LABEL_COL].value_counts()
print(label_counts)

print("\nLabel Percentage (%)")
print((label_counts / len(df)) * 100)

# -------------------------------
# 4. Horizontal plot – linear scale
# -------------------------------
plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    y=LABEL_COL,
    order=label_counts.index
)

plt.title("Client 5 – CIC-IDS-2017 (Final Dataset)")
plt.xlabel("Number of Samples")
plt.ylabel("Attack Class")
plt.tight_layout()
plt.show()

# -------------------------------
# 5. Horizontal plot – log scale
# -------------------------------
plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    y=LABEL_COL,
    order=label_counts.index
)

plt.xscale("log")
plt.title("Client 5 – CIC-IDS-2017 (Final Dataset, Log Scale)")
plt.xlabel("Number of Samples (log scale)")
plt.ylabel("Attack Class")
plt.tight_layout()
plt.show()

# -------------------------------
# 6. Quick summary (paper-ready)
# -------------------------------
print("\n=== SUMMARY ===")
print(f"Total samples : {len(df)}")
print(f"Total classes : {df[LABEL_COL].nunique()}")
print("Classes:")
for c in label_counts.index:
    print(f" - {c}")
