import pandas as pd
import numpy as np

# ============================================================
# CONFIG
# ============================================================
INPUT_PATH = "/Users/azizahalq/Desktop/PFTL_project3/Datasets_processed/D4_CICIDS2017/Merged_ALL_CIC_IDS_2017_SHUFFLED_DEDUP.csv"
OUT_PATH   = "/Users/azizahalq/Desktop/PFTL_project3/Datasets_processed/D4_CICIDS2017/Merged_ALL_CIC_IDS_2017_TOTAL_200K.csv"

LABEL_COL = "Label"
TOTAL_TARGET = 200_000
SEED = 123

RARE_CLASSES = {
    "FTP-Patator",
    "DoS slowloris",
    "DoS Slowhttptest",
    "SSH-Patator",
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
    "Heartbleed",
}

# ============================================================
# LOAD
# ============================================================
df = pd.read_csv(INPUT_PATH, low_memory=False)
assert LABEL_COL in df.columns, " Label column not found"

print("\n===== ORIGINAL LABEL DISTRIBUTION =====")
print(df[LABEL_COL].value_counts())

# ============================================================
# 1) KEEP ALL RARE CLASSES
# ============================================================
rare_df = df[df[LABEL_COL].isin(RARE_CLASSES)]
rare_count = len(rare_df)

print("\n===== RARE CLASSES (KEPT ALL) =====")
print(rare_df[LABEL_COL].value_counts())
print("Total rare samples:", rare_count)

assert rare_count < TOTAL_TARGET, "Rare classes exceed total target!"

# ============================================================
# 2) SAMPLE REMAINING CLASSES TO FILL UP TO 200K
# ============================================================
remaining_budget = TOTAL_TARGET - rare_count
print("\nRemaining budget for non-rare classes:", remaining_budget)

non_rare_df = df[~df[LABEL_COL].isin(RARE_CLASSES)]

# Count per non-rare class
non_rare_counts = non_rare_df[LABEL_COL].value_counts()
total_non_rare = non_rare_counts.sum()

sampled_parts = []

print("\n===== SAMPLING NON-RARE CLASSES =====")
for label, count in non_rare_counts.items():
    # proportional allocation
    alloc = int((count / total_non_rare) * remaining_budget)

    alloc = max(1, alloc)  # ensure at least 1 sample per class

    sampled = non_rare_df[non_rare_df[LABEL_COL] == label].sample(
        n=min(alloc, count),
        random_state=SEED
    )

    print(f"{label:25s}: {count:8d} → {len(sampled):6d}")
    sampled_parts.append(sampled)

non_rare_sampled_df = pd.concat(sampled_parts, ignore_index=True)

# ============================================================
# 3) ADJUST IN CASE OF ROUNDING ERROR
# ============================================================
current_total = rare_count + len(non_rare_sampled_df)

if current_total > TOTAL_TARGET:
    # trim extras
    excess = current_total - TOTAL_TARGET
    non_rare_sampled_df = non_rare_sampled_df.sample(
        n=len(non_rare_sampled_df) - excess,
        random_state=SEED
    )

elif current_total < TOTAL_TARGET:
    # add more from non-rare pool
    deficit = TOTAL_TARGET - current_total
    extra = non_rare_df.sample(n=deficit, random_state=SEED)
    non_rare_sampled_df = pd.concat([non_rare_sampled_df, extra], ignore_index=True)

# ============================================================
# 4) FINAL MERGE + SHUFFLE
# ============================================================
final_df = pd.concat([rare_df, non_rare_sampled_df], ignore_index=True)

final_df = final_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

# ============================================================
# FINAL REPORT
# ============================================================
print("\n===== FINAL LABEL DISTRIBUTION (TOTAL = 200K) =====")
print(final_df[LABEL_COL].value_counts())
print("\nTOTAL SAMPLES:", len(final_df))

# ============================================================
# SAVE
# ============================================================
final_df.to_csv(OUT_PATH, index=False)
print("\nSAVED TO:", OUT_PATH)
