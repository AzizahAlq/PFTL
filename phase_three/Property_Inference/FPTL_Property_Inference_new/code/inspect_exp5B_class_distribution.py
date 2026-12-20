from pathlib import Path
import pandas as pd

DATA_DIR = Path(
    "/nfs/aalqahtani/PFTL/datasets/"
    "phase_two_datasets/ton_iot_10_virtual_clients"
)

OUTPUT_DIR = Path(
    "/nfs/aalqahtani/PFTL/phase_two/"
    "/nfs/aalqahtani/PFTL/phase_three/Experiment5B_FPTL_Property_Inference/dataset_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#LABEL_CANDIDATES = [
 #   "Label", "label", "Attack", "attack",
#    "attack_type", "Attack_type", "Class",
 #   "class", "target", "Target"
#]

LABEL_CANDIDATES = [
    "Attack"
]
records = []

for client_id in range(1, 10):
    path = DATA_DIR / f"ton_iot_client{client_id:02d}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    header = pd.read_csv(path, nrows=0).columns.tolist()
    label_col = next(
        (col for col in LABEL_CANDIDATES if col in header),
        None
    )

    if label_col is None:
        raise ValueError(
            f"Cannot identify label column in {path.name}. "
            f"Available columns: {header}"
        )

    labels = pd.read_csv(path, usecols=[label_col])[label_col]
    counts = labels.value_counts(dropna=False)
    total = len(labels)

    for label, count in counts.items():
        records.append({
            "client": f"C{client_id}",
            "architecture": (
                "MLP" if client_id in (1, 5, 9)
                else "1D-CNN" if client_id in (2, 6)
                else "LSTM" if client_id in (3, 7)
                else "Transformer"
            ),
            "class": str(label),
            "count": int(count),
            "percentage": round(count / total * 100, 4),
            "total_samples": total
        })

    print(
        f"C{client_id}: {total:,} samples, "
        f"{len(counts)} classes, label column={label_col}"
    )

df = pd.DataFrame(records)

counts = df.pivot(
    index="client", columns="class", values="count"
).fillna(0).astype(int)

percentages = df.pivot(
    index="client", columns="class", values="percentage"
).fillna(0).round(2)

df.to_csv(OUTPUT_DIR / "class_distribution_long.csv", index=False)
counts.to_csv(OUTPUT_DIR / "class_counts_by_client.csv")
percentages.to_csv(OUTPUT_DIR / "class_percentages_by_client.csv")

print("\nCLASS PERCENTAGES BY CLIENT:")
print(percentages.to_string())

print("\nCLASS PREVALENCE RANGE:")
ranges = percentages.max() - percentages.min()
print(ranges.sort_values(ascending=False).to_string())

print("\nSaved results to:", OUTPUT_DIR)
