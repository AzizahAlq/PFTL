#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results_fixed_split_42"
OUTPUT = BASE / "fedavg_fixed_split_42_all_30_seeds.csv"
ISSUES = BASE / "fedavg_fixed_split_42_collection_issues.csv"

SEEDS = [32, 123, 12, 999, 308, 5, 77, 45, 101, 190, 17, 42, 88, 202, 314, 512, 2468, 8088, 2026, 4096, 64, 1357, 321, 456, 567, 678, 9099, 1024, 2048, 3141]

CLIENTS = [f"client{i}" for i in range(1, 7)]

METHOD = "fedavg_full_model"
EXPECTED_ROUND = 8
SPLIT_SEED = 42

COLUMNS = [
    "timestamp", "method", "dataset", "seed", "split_seed", "client",
    "round", "phase", "acc",
    "prec_macro", "rec_macro", "f1_macro",
    "prec_weighted", "rec_weighted", "f1_weighted",
    "prec0", "rec0", "f10",
    "prec1", "rec1", "f11",
    "tn", "fp", "fn", "tp"
]

all_results = []
issues = []
complete_seeds = []

for seed in SEEDS:
    seed_results = []
    seed_ok = True

    for client in CLIENTS:
        path = (
            RESULTS
            / f"seed_{seed}"
            / "logs"
            / METHOD
            / f"{client}_metrics.csv"
        )

        if not path.exists():
            issues.append({
                "seed": seed,
                "client": client,
                "issue": "Missing metrics file",
                "path": str(path)
            })
            seed_ok = False
            continue

        try:
            df = pd.read_csv(path)

            missing = [c for c in COLUMNS if c != "split_seed" and c not in df.columns]
            if missing:
                raise ValueError(f"Missing columns: {missing}")

            final = df[
                df["phase"].astype(str).str.strip() == "final"
            ].copy()

            final["seed"] = pd.to_numeric(
                final["seed"], errors="coerce"
            )
            final["round"] = pd.to_numeric(
                final["round"], errors="coerce"
            )

            final = final[
                (final["seed"] == seed)
                & (final["client"].astype(str).str.strip() == client)
                & (final["method"].astype(str).str.strip() == METHOD)
                & (final["round"] == EXPECTED_ROUND)
            ]

            if len(final) != 1:
                raise ValueError(
                    f"Expected exactly 1 final row at round "
                    f"{EXPECTED_ROUND}; found {len(final)}"
                )

            final["split_seed"] = 42
            seed_results.append(final[COLUMNS])

            print(f"[OK] Seed {seed}, {client}")

        except Exception as e:
            issues.append({
                "seed": seed,
                "client": client,
                "issue": str(e),
                "path": str(path)
            })
            seed_ok = False
            print(f"[ERROR] Seed {seed}, {client}: {e}")

    # Include a seed only when all six clients have valid final results.
    if seed_ok and len(seed_results) == len(CLIENTS):
        all_results.extend(seed_results)
        complete_seeds.append(seed)
    else:
        print(f"[SKIPPED] Seed {seed} is incomplete")

if all_results:
    result = pd.concat(all_results, ignore_index=True)
    result["client_number"] = result["client"].str.extract(
        r"(\d+)"
    ).astype(int)

    result = result.sort_values(
        ["seed", "client_number"]
    ).drop(columns="client_number")

    result = result[COLUMNS]
else:
    result = pd.DataFrame(columns=COLUMNS)

result.to_csv(OUTPUT, index=False)

pd.DataFrame(
    issues,
    columns=["seed", "client", "issue", "path"]
).to_csv(ISSUES, index=False)

print("\n" + "=" * 60)
print("FEDAVG FINAL RESULTS COLLECTION")
print("=" * 60)
print(f"Expected seeds       : {len(SEEDS)}")
print(f"Completed seeds      : {len(complete_seeds)}")
print(f"Clients per seed     : {len(CLIENTS)}")
print(f"Total final rows     : {len(result)}")
print(f"Expected final rows  : {len(SEEDS) * len(CLIENTS)}")
print(f"Output CSV           : {OUTPUT}")
print(f"Issues CSV           : {ISSUES}")
print(f"Completed seed IDs   : {complete_seeds}")
print("=" * 60)
