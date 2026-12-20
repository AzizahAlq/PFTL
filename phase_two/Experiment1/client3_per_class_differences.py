
from pathlib import Path
import pandas as pd

BASE = Path(
    "/Users/azizahalq/Desktop/PFTL/phase_two/Experiment1"
)

files = {
    "Standalone": (
        BASE / "Standalone/results/seed_123/"
        "client3_unsw_nb15/"
        "client3_standalone_classification_report_seed123.csv"
    ),
    "PFTL": (
        BASE / "PFTL/results/seed_123/client3/"
        "per_class_metrics.csv"
    ),
    "FedProto": (
        BASE / "FedProto/fedproto_logs/seed_123/"
        "client3_unsw_nb15/"
        "client3_classification_report.csv"
    ),
}

for method, path in files.items():
    print(f"\n{'=' * 60}")
    print(method)
    print(f"{'=' * 60}")

    if not path.exists():
        print("MISSING:", path)
        continue

    df = pd.read_csv(path)
    print("Columns:", list(df.columns))
    print(df.to_string(index=False))
