
#!/usr/bin/env python3
"""
FedProto Membership Inference - Results Summarizer

Reads:
    results/seed_*/client*/client*_mia_metrics.csv

Creates:
    analysis/fedproto_mia_all_seeds.csv
    analysis/fedproto_mia_summary.csv
    analysis/fedproto_mia_coverage.csv

Usage:
    python scripts/summarize_results.py

Optional:
    python scripts/summarize_results.py RESULTS_DIR OUTPUT_CSV
"""

import argparse
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parents[1]

DEFAULT_RESULTS = BASE / "results"
DEFAULT_OUTPUT = BASE / "analysis" / "fedproto_mia_all_seeds.csv"

REQUIRED_COLUMNS = [
    "seed",
    "client",
    "attack",
    "auc",
    "auc_ci_lo",
    "auc_ci_hi",
    "tpr_at_1pct_fpr",
    "tpr_at_0_1pct_fpr",
    "advantage",
    "n_members",
    "n_nonmembers",
]

METRICS = [
    "auc",
    "advantage",
    "tpr_at_1pct_fpr",
    "tpr_at_0_1pct_fpr",
]


def load_results(results_dir):
    files = sorted(
        results_dir.glob(
            "seed_*/client*/client*_mia_metrics.csv"
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No MIA CSV files found in {results_dir}"
        )

    frames = []

    for file in files:
        df = pd.read_csv(file)

        missing = set(REQUIRED_COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {file}: "
                f"{sorted(missing)}"
            )

        expected_seed = int(
            file.parent.parent.name.split("_", 1)[1]
        )
        expected_client = file.parent.name

        df["seed"] = pd.to_numeric(
            df["seed"], errors="raise"
        ).astype(int)

        if not (df["seed"] == expected_seed).all():
            raise ValueError(
                f"Seed mismatch in {file}"
            )

        if not (
            df["client"].astype(str) == expected_client
        ).all():
            raise ValueError(
                f"Client mismatch in {file}"
            )

        for metric in METRICS + [
            "auc_ci_lo",
            "auc_ci_hi",
            "n_members",
            "n_nonmembers",
        ]:
            df[metric] = pd.to_numeric(
                df[metric], errors="raise"
            )

        if df[REQUIRED_COLUMNS].isna().any().any():
            raise ValueError(
                f"Missing values in {file}"
            )

        if not df["auc"].between(0, 1).all():
            raise ValueError(
                f"Invalid AUC in {file}"
            )

        frames.append(df[REQUIRED_COLUMNS].copy())

    combined = pd.concat(
        frames, ignore_index=True
    )

    keys = ["seed", "client", "attack"]

    duplicates = combined.duplicated(
        keys, keep=False
    )

    if duplicates.any():
        raise ValueError(
            "Duplicate seed/client/attack records:\n"
            + combined.loc[
                duplicates, keys
            ].to_string(index=False)
        )

    combined = combined.sort_values(
        keys
    ).reset_index(drop=True)

    return combined, len(files)


def create_summary(df):
    summary = (
        df.groupby(["client", "attack"])
        .agg(
            n_seeds=("seed", "nunique"),
            mean_auc=("auc", "mean"),
            sd_auc=("auc", "std"),
            mean_advantage=("advantage", "mean"),
            sd_advantage=("advantage", "std"),
            mean_tpr_1pct=(
                "tpr_at_1pct_fpr", "mean"
            ),
            mean_tpr_0_1pct=(
                "tpr_at_0_1pct_fpr", "mean"
            ),
        )
        .reset_index()
    )

    return summary


def create_coverage(df):
    seeds = sorted(df["seed"].unique())
    clients = sorted(df["client"].unique())
    attacks = sorted(df["attack"].unique())

    present = set(
        zip(df["seed"], df["client"], df["attack"])
    )

    rows = []

    for seed in seeds:
        for client in clients:
            for attack in attacks:
                rows.append({
                    "seed": int(seed),
                    "client": client,
                    "attack": attack,
                    "present": (
                        seed, client, attack
                    ) in present,
                })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Directory containing seed results",
    )

    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Consolidated CSV output path",
    )

    args = parser.parse_args()

    df, file_count = load_results(args.root)

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    summary = create_summary(df)
    coverage = create_coverage(df)

    summary_path = (
        args.output.parent
        / "fedproto_mia_summary.csv"
    )

    coverage_path = (
        args.output.parent
        / "fedproto_mia_coverage.csv"
    )

    df.to_csv(args.output, index=False)
    summary.to_csv(summary_path, index=False)
    coverage.to_csv(coverage_path, index=False)

    print("\n" + "=" * 65)
    print("FEDPROTO MEMBERSHIP INFERENCE ANALYSIS")
    print("=" * 65)

    print(f"Files read: {file_count}")
    print(f"Unique seeds: {df['seed'].nunique()}")
    print(f"Unique clients: {df['client'].nunique()}")
    print(f"Attack types: {df['attack'].nunique()}")
    print(f"Total rows: {len(df)}")

    print("\nSeeds:")
    print(sorted(df["seed"].unique().tolist()))

    print("\nSeed coverage per client:")
    print(
        df.groupby("client")["seed"]
        .nunique()
        .to_string()
    )

    print("\nAverage attack performance:")
    print(
        df.groupby("attack")
        .agg(
            n=("auc", "size"),
            mean_auc=("auc", "mean"),
            sd_auc=("auc", "std"),
            mean_advantage=("advantage", "mean"),
        )
        .round(5)
        .to_string()
    )

    missing = coverage[
        ~coverage["present"]
    ]

    print("\nMissing combinations:", len(missing))

    if not missing.empty:
        print(
            missing.to_string(index=False)
        )

    print("\nSaved files:")
    print(args.output)
    print(summary_path)
    print(coverage_path)

    print("\nDONE")


if __name__ == "__main__":
    main()
