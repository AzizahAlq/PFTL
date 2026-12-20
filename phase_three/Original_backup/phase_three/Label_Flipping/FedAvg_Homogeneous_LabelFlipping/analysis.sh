
cd /nfs/aalqahtani/PFTL/phase_three/Label_Flipping/FedAvg_Homogeneous_LabelFlipping

mkdir -p analysis

cat > analysis/collect_all_results.py <<'PY'
#!/usr/bin/env python3
"""Collect and compare all FedAvg homogeneous label-flipping results."""

from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

AGGREGATORS = ["mean", "median", "trimmed_mean"]
ATTACK_LEVELS = [0, 1, 2, 3]
EXPECTED_CLIENTS = {f"client{i}" for i in range(1, 10)}

METRICS = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "fpr_benign_as_attack",
]

EXPECTED_COLUMNS = {
    "method", "aggregator", "malicious_count",
    "client", "seed", "rounds", *METRICS
}

all_frames = []
manifest = []

for aggregator in AGGREGATORS:
    for attack in ATTACK_LEVELS:
        attack_dir = RESULTS / aggregator / f"attack_{attack}of9"

        for seed_dir in sorted(attack_dir.glob("seed_*")):
            match = re.fullmatch(r"seed_(\d+)", seed_dir.name)
            if not match:
                continue

            seed = int(match.group(1))
            file = seed_dir / "client_final_metrics.csv"

            info = {
                "aggregator": aggregator,
                "malicious_count": attack,
                "seed": seed,
                "file_exists": file.exists(),
                "complete": False,
                "n_clients": 0,
                "status": "",
            }

            if not file.exists():
                info["status"] = "MISSING_FILE"
                manifest.append(info)
                continue

            try:
                df = pd.read_csv(file)
                missing = EXPECTED_COLUMNS - set(df.columns)
                if missing:
                    raise ValueError(f"Missing columns: {sorted(missing)}")

                df["client"] = df["client"].astype(str).str.lower()
                df["seed"] = pd.to_numeric(df["seed"], errors="coerce")
                df["malicious_count"] = pd.to_numeric(
                    df["malicious_count"], errors="coerce"
                )
                df["rounds"] = pd.to_numeric(
                    df["rounds"], errors="coerce"
                )

                for metric in METRICS:
                    df[metric] = pd.to_numeric(
                        df[metric], errors="coerce"
                    )

                valid_clients = set(df["client"])
                info["n_clients"] = len(valid_clients)

                complete = (
                    len(df) == 9
                    and valid_clients == EXPECTED_CLIENTS
                    and df["client"].is_unique
                    and df["seed"].eq(seed).all()
                    and df["malicious_count"].eq(attack).all()
                    and df["aggregator"].astype(str).eq(aggregator).all()
                    and df["method"].astype(str).str.lower().eq("fedavg").all()
                    and df["rounds"].eq(50).all()
                    and df[METRICS].notna().all().all()
                )

                info["complete"] = bool(complete)
                info["status"] = "COMPLETE" if complete else "INCOMPLETE"

                if complete:
                    df["source_file"] = str(file.relative_to(ROOT))
                    all_frames.append(df)

            except Exception as exc:
                info["status"] = f"ERROR: {exc}"

            manifest.append(info)

manifest_df = pd.DataFrame(manifest)
manifest_df.to_csv(OUT / "run_manifest.csv", index=False)

if not all_frames:
    raise SystemExit(
        "No complete runs found. Check analysis/run_manifest.csv"
    )

all_df = pd.concat(all_frames, ignore_index=True)

# 1. Every client result from complete runs
all_df = all_df.sort_values(
    ["aggregator", "malicious_count", "seed", "client"]
)
all_df.to_csv(OUT / "all_client_results.csv", index=False)

# 2. Average the nine clients within each seed
seed_keys = ["aggregator", "malicious_count", "seed"]

per_seed = (
    all_df.groupby(seed_keys, as_index=False)[METRICS]
    .mean()
)
per_seed.to_csv(OUT / "per_seed_summary.csv", index=False)

# 3. Statistical summary across independent training seeds
group_keys = ["aggregator", "malicious_count"]

stats = (
    per_seed.groupby(group_keys)[METRICS]
    .agg(["mean", "std", "count"])
)

stats.columns = [
    f"{metric}_{stat}" for metric, stat in stats.columns
]
stats = stats.reset_index()

for metric in METRICS:
    n = stats[f"{metric}_count"]
    std = stats[f"{metric}_std"]
    stats[f"{metric}_ci95_halfwidth"] = (
        1.96 * std / np.sqrt(n)
    )

stats.to_csv(OUT / "overall_statistical_summary.csv", index=False)

# 4. Per-client results across seeds
client_stats = (
    all_df.groupby(
        ["aggregator", "malicious_count", "client"]
    )[METRICS]
    .agg(["mean", "std", "count"])
)
client_stats.columns = [
    f"{metric}_{stat}" for metric, stat in client_stats.columns
]
client_stats.reset_index().to_csv(
    OUT / "per_client_statistical_summary.csv",
    index=False
)

# 5. Comparison matrices: aggregators versus attack levels
for metric in METRICS:
    pivot = stats.pivot(
        index="malicious_count",
        columns="aggregator",
        values=f"{metric}_mean"
    )
    pivot.to_csv(OUT / f"comparison_{metric}.csv")

# 6. Robustness degradation relative to clean (0/9) baseline
baseline = stats.loc[
    stats["malicious_count"] == 0,
    ["aggregator"] + [f"{m}_mean" for m in METRICS]
].copy()

baseline = baseline.rename(
    columns={f"{m}_mean": f"{m}_clean" for m in METRICS}
)

degradation = stats.merge(
    baseline, on="aggregator", how="left"
)

for metric in METRICS:
    degradation[f"{metric}_change"] = (
        degradation[f"{metric}_mean"]
        - degradation[f"{metric}_clean"]
    )

degradation.to_csv(
    OUT / "robustness_degradation.csv",
    index=False
)

# 7. Check seed coverage across all 12 configurations
coverage = (
    per_seed.assign(present=1)
    .pivot_table(
        index="seed",
        columns=["aggregator", "malicious_count"],
        values="present",
        fill_value=0,
        aggfunc="max"
    )
)

coverage.to_csv(OUT / "seed_coverage_matrix.csv")

# 8. Print compact results
print("\n" + "=" * 75)
print("FEDAVG HOMOGENEOUS LABEL FLIPPING — COMPLETE ANALYSIS")
print("=" * 75)

print(f"Complete runs: {len(per_seed)}")
print(f"Client records: {len(all_df)}")
print(f"Unique seeds: {per_seed['seed'].nunique()}")
print(f"Incomplete/missing discovered runs: "
      f"{(manifest_df['complete'] == False).sum()}")

print("\n=== MACRO-F1 AND BENIGN FPR ===")

display_cols = [
    "aggregator",
    "malicious_count",
    "macro_f1_mean",
    "macro_f1_std",
    "macro_f1_count",
    "fpr_benign_as_attack_mean",
    "fpr_benign_as_attack_std",
]

print(stats[display_cols].round(4).to_string(index=False))

print("\n=== MACRO-F1 COMPARISON MATRIX ===")
print(
    stats.pivot(
        index="malicious_count",
        columns="aggregator",
        values="macro_f1_mean"
    ).round(4).to_string()
)

print(f"\nSaved all analysis CSV files in: {OUT}")
PY

python analysis/collect_all_results.py
