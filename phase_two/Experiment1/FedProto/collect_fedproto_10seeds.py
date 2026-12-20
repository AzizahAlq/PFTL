from pathlib import Path
import pandas as pd

BASE = Path("/Users/azizahalq/Desktop/PFTL/phase_two/Experiment1/FedProto")
LOGS = BASE / "fedproto_logs"

SEEDS = [64, 256, 321, 456, 567, 678, 789, 1024, 2048, 3141]

METRICS = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
]

records = []
issues = []

for seed in SEEDS:
    for client_id in range(1, 7):
        matches = list(
            (LOGS / f"seed_{seed}").glob(
                f"client{client_id}_*/client{client_id}_final_metrics.csv"
            )
        )

        if len(matches) != 1:
            issues.append({
                "seed": seed,
                "client": f"client{client_id}",
                "issue": f"Expected 1 final metrics file, found {len(matches)}"
            })
            continue

        path = matches[0]

        try:
            df = pd.read_csv(path)

            if len(df) != 1:
                raise ValueError(f"Expected 1 row, found {len(df)}")

            missing = [c for c in ["seed", "dataset"] + METRICS
                       if c not in df.columns]
            if missing:
                raise ValueError(f"Missing columns: {missing}")

            row = df.iloc[0]

            if int(row["seed"]) != seed:
                raise ValueError("Seed mismatch")

            values = pd.to_numeric(row[METRICS], errors="coerce")

            if values.isna().any():
                raise ValueError("Missing or invalid final metrics")

            if not values.between(0, 1).all():
                raise ValueError("Metrics outside [0, 1]")

            records.append({
                "Seed": seed,
                "Client": f"client{client_id}",
                "Dataset": row["dataset"],
                "Method": "FedProto",
                "Accuracy": values["accuracy"],
                "Precision_Macro": values["macro_precision"],
                "Recall_Macro": values["macro_recall"],
                "F1_Macro": values["macro_f1"],
                "Precision_Weighted": values["weighted_precision"],
                "Recall_Weighted": values["weighted_recall"],
                "F1_Weighted": values["weighted_f1"],
            })

        except Exception as exc:
            issues.append({
                "seed": seed,
                "client": f"client{client_id}",
                "issue": str(exc)
            })

output = BASE / "FedProto_10seeds_final_test.csv"
pd.DataFrame(records, columns=[
    "Seed", "Client", "Dataset", "Method",
    "Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro",
    "Precision_Weighted", "Recall_Weighted", "F1_Weighted"
]).to_csv(output, index=False)

issue_file = BASE / "FedProto_10seeds_missing_or_invalid.csv"
pd.DataFrame(issues, columns=["seed", "client", "issue"]).to_csv(
    issue_file, index=False
)

print(f"\nSaved: {output}")
print(f"Valid final-test records: {len(records)}/60")
print(f"Missing/invalid records: {len(issues)}")

if issues:
    print("\nIssues:")
    print(pd.DataFrame(issues).to_string(index=False))

print("\nRecords per seed:")
if records:
    print(pd.DataFrame(records).groupby("Seed").size().to_string())
