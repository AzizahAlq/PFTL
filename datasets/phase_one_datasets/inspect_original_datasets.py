from pathlib import Path
from itertools import combinations
import pandas as pd

BASE = Path("/Users/azizahalq/Desktop/PFTL/datasets/phase_one_datasets")

DATASETS = {
    "Client 1": "client1_CIC-IoT-2022.csv",
    "Client 2": "client2_CIC_BCCC_NRC.csv",
    "Client 3": "client3_cic_iot_2023.csv",
    "Client 4": "client4_Balanced_TON_IOT.csv",
    "Client 5": "client5_nusw_nb15.csv",
    "Client 6": "client6_cic_ids_2017.csv",
}

LABEL_COLUMNS = {
    "label", "binary_label", "attack", "attack_label",
    "class", "target", "category", "attack_type"
}

METADATA_COLUMNS = {
    "flow id", "src ip", "dst ip",
    "src port", "dst port", "timestamp"
}

frames = {}
summary = []

for client, filename in DATASETS.items():
    path = BASE / filename

    print("\n" + "=" * 75)
    print(f"{client}: {filename}")
    print("=" * 75)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()

    frames[client] = df

    labels = [
        c for c in df.columns
        if c.lower() in LABEL_COLUMNS
    ]

    metadata = [
        c for c in df.columns
        if c.lower() in METADATA_COLUMNS
    ]

    features = [
        c for c in df.columns
        if c not in labels and c not in metadata
    ]

    target = next(
        (c for c in df.columns if c.lower() == "binary_label"),
        labels[0] if labels else None
    )

    print("Samples:", len(df))
    print("Total columns:", len(df.columns))
    print("Feature columns:", len(features))
    print("Label columns:", labels)
    print("Metadata columns:", metadata)
    print("Target:", target)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))

    if target:
        print("\nClass distribution:")
        print(df[target].value_counts(dropna=False).to_string())

    print("\nFirst 10 feature names:")
    print(features[:10])

    summary.append({
        "Client": client,
        "Dataset": filename,
        "Samples": len(df),
        "Total_Columns": len(df.columns),
        "Input_Features": len(features),
        "Classes": df[target].nunique(dropna=True) if target else None,
        "Missing_Values": int(df.isna().sum().sum()),
        "Duplicate_Rows": int(df.duplicated().sum())
    })

print("\n" + "=" * 75)
print("PAIRWISE DATASET OVERLAP")
print("=" * 75)

for (name1, a), (name2, b) in combinations(frames.items(), 2):

    # Compare only if feature schemas match.
    cols1 = set(a.columns) - {
        c for c in a.columns if c.lower() in LABEL_COLUMNS
    }
    cols2 = set(b.columns) - {
        c for c in b.columns if c.lower() in LABEL_COLUMNS
    }

    if cols1 != cols2:
        print(
            f"{name1} vs {name2}: Different feature schemas "
            f"({len(cols1)} vs {len(cols2)} columns)"
        )
        continue

    cols = sorted(cols1)

    x = a[cols].copy()
    y = b[cols].copy()

    # Normalize numeric values and missing values.
    for col in cols:
        x[col] = x[col].astype("string").str.strip().fillna("<MISSING>")
        y[col] = y[col].astype("string").str.strip().fillna("<MISSING>")

    counts_x = x.value_counts(dropna=False)
    counts_y = y.value_counts(dropna=False)

    matched = counts_x.to_frame("a").join(
        counts_y.to_frame("b"),
        how="inner"
    )

    overlap = int(matched[["a", "b"]].min(axis=1).sum())

    print(
        f"{name1} vs {name2}: "
        f"{overlap:,} matching rows | "
        f"{overlap / len(a) * 100:.2f}% of {name1} | "
        f"{overlap / len(b) * 100:.2f}% of {name2}"
    )

summary_df = pd.DataFrame(summary)

print("\n" + "=" * 75)
print("FINAL SUMMARY")
print("=" * 75)
print(summary_df.to_string(index=False))

output = BASE / "original_datasets_audit.csv"
summary_df.to_csv(output, index=False)

print("\nSaved:", output)
