#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

BASE = Path(
    "/nfs/aalqahtani/PFTL/phase_three/"
    "Experiment5_Fedproto_Label_Flipping"
)

RESULTS = BASE / "results"
ANALYSIS = BASE / "analysis"
ANALYSIS.mkdir(parents=True, exist_ok=True)

SEEDS = [64, 256, 321, 456, 567, 678, 789, 1024, 2048, 3141]
CLIENTS = range(1, 10)
MALICIOUS = range(4)

records = []
coverage = []

for m in MALICIOUS:
    for seed in SEEDS:
        for client in CLIENTS:

            path = (
                RESULTS
                / f"malicious_{m}"
                / f"seed_{seed}"
                / f"client{client}"
                / f"client{client}_final_metrics.csv"
            )

            status = "missing"
            rows = 0
            error = ""

            if path.exists():
                try:
                    df = pd.read_csv(path)
                    rows = len(df)

                    if df.empty:
                        status = "empty"
                    else:
                        status = "complete"

                        # Preserve original metrics and add metadata.
                        for col in [
                            "method", "malicious_count",
                            "malicious_percentage", "seed", "client"
                        ]:
                            if col in df.columns:
                                df = df.rename(
                                    columns={col: f"original_{col}"}
                                )

                        df.insert(0, "client", f"client{client}")
                        df.insert(0, "seed", seed)
                        df.insert(0, "malicious_percentage", round(m / 9 * 100, 2))
                        df.insert(0, "malicious_count", m)
                        df.insert(0, "method", "FedProto")

                        records.append(df)

                except Exception as exc:
                    status = "error"
                    error = str(exc)

            coverage.append({
                "malicious_count": m,
                "seed": seed,
                "client": f"client{client}",
                "status": status,
                "rows": rows,
                "error": error,
                "file": str(path)
            })

coverage_df = pd.DataFrame(coverage)

coverage_path = ANALYSIS / "fedproto_coverage.csv"
coverage_df.to_csv(coverage_path, index=False)

if records:
    combined = pd.concat(records, ignore_index=True, sort=False)

    output = ANALYSIS / "fedproto_all_final_metrics.csv"
    combined.to_csv(output, index=False)

    print("\nSaved:", output)
    print("Total metric rows:", len(combined))
    print("Complete client files:",
          (coverage_df["status"] == "complete").sum())

    print("\nRows by malicious setting:")
    print(combined.groupby("malicious_count").size().to_string())

    print("\nColumns collected:")
    print(combined.columns.tolist())
else:
    print("No valid final metrics files found.")

print("\nCoverage summary:")
print(coverage_df["status"].value_counts().to_string())

print("\nSaved:", coverage_path)
print("\nExpected client files:", 4 * 10 * 9)
