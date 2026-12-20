
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

AGGS = ["mean", "median", "trimmed_mean"]
SEEDS = [64, 256, 321, 456, 567, 678, 789, 1024, 2048, 3141]
METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]


def calculate_benign_fpr(path):
    """Compute benign-to-attack FPR from a row-normalized confusion matrix."""
    cm = pd.read_csv(path, index_col=0)

    cm.index = cm.index.astype(str).str.strip()
    cm.columns = cm.columns.astype(str).str.strip()

    if "BENIGN" not in cm.index or "BENIGN" not in cm.columns:
        raise ValueError("BENIGN row/column not found")

    row = pd.to_numeric(cm.loc["BENIGN"], errors="raise")

    if row.isna().any() or not np.isfinite(row.to_numpy()).all():
        raise ValueError("Invalid BENIGN confusion-matrix row")

    if not np.isclose(row.sum(), 1.0, atol=1e-5):
        raise ValueError("Confusion matrix is not row-normalized")

    fpr = float(row.drop("BENIGN").sum())

    if not 0 <= fpr <= 1:
        raise ValueError("Invalid benign FPR")

    return fpr


rows = []
manifest = []

for agg in AGGS:
    for attack in range(4):
        for seed in SEEDS:
            run = RESULTS / agg / f"attack_{attack}of9" / f"seed_{seed}"
            current = []
            errors = []

            for i in range(1, 10):
                client = f"client{i}"
                path = run / client / f"{client}_final_metrics.csv"

                try:
                    df = pd.read_csv(path)

                    if len(df) != 1:
                        raise ValueError("Expected one final-metrics row")

                    required = {"seed", "client_id", *METRICS}
                    if not required.issubset(df.columns):
                        raise ValueError("Missing required columns")

                    r = df.iloc[0]

                    if int(r["seed"]) != seed:
                        raise ValueError("Seed mismatch")

                    if str(r["client_id"]).lower() != client:
                        raise ValueError("Client mismatch")

                    values = {m: float(r[m]) for m in METRICS}

                    if any(
                        not np.isfinite(v) or not 0 <= v <= 1
                        for v in values.values()
                    ):
                        raise ValueError("Invalid metric")

                    current.append({
                        "method": "FedProto",
                        "aggregator": agg,
                        "gate_on": np.nan,
                        "malicious_count": attack,
                        "is_malicious": int(i <= attack),
                        "client": client,
                        "seed": seed,
                        "split_seed": 42,
                        "rounds": 50,
                        **values,
                        "fpr_benign_as_attack": calculate_benign_fpr(
                            run / client /
                            f"{client}_confusion_matrix_normalized.csv"
                        ),
                        "dataset": r.get("dataset", ""),
                        "source_file": str(path.relative_to(ROOT))
                    })

                except Exception as e:
                    errors.append(f"{client}: {e}")

            complete = len(current) == 9 and not errors

            manifest.append({
                "aggregator": agg,
                "malicious_count": attack,
                "seed": seed,
                "clients_valid": len(current),
                "complete": complete,
                "status": "COMPLETE" if complete else "; ".join(errors)
            })

            if complete:
                rows.extend(current)

manifest_df = pd.DataFrame(manifest)
manifest_df.to_csv(OUT / "run_manifest.csv", index=False)

manifest_df.pivot(
    index="seed",
    columns=["aggregator", "malicious_count"],
    values="complete"
).to_csv(OUT / "seed_coverage_matrix.csv")

all_df = pd.DataFrame(rows)
all_df.to_csv(OUT / "all_client_results.csv", index=False)

print(f"Complete runs: {manifest_df.complete.sum()}/120")
print(f"Client records: {len(all_df)}/1080")
print(f"Saved to: {OUT}")
print("Benign FPR collected from normalized confusion matrices.")
