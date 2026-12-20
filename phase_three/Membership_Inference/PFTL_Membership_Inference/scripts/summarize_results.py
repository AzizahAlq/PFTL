
#!/usr/bin/env python3
"""
PFTL Membership Inference Results Summarizer

Input:
    results/seed_*/client*/client*_mia.json
    results/seed_*/client*/client*_final_fpr.csv

Outputs:
    analysis/pftl_mia_all_seeds.csv
    analysis/pftl_mia_summary.csv
    analysis/pftl_mia_overall_summary.csv
    analysis/pftl_mia_seed_summary.csv
    analysis/pftl_mia_coverage.csv
    analysis/pftl_ids_fpr_all_seeds.csv

Run:
    python scripts/summarize_results.py

Optional:
    python scripts/summarize_results.py \
        --results /path/to/results \
        --analysis /path/to/analysis
"""

import argparse
import json
from pathlib import Path
from itertools import product

import pandas as pd


BASE = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = BASE / "results"
DEFAULT_ANALYSIS = BASE / "analysis"

# Set these if you want to check all planned runs.
# Empty lists mean infer values from discovered files.
EXPECTED_SEEDS = [64, 256, 321, 456, 567, 678, 789, 1024, 2048, 3141]
EXPECTED_CLIENTS = [f"client{i}" for i in range(1, 10)]
EXPECTED_ATTACKS = ["A0_loss_final_model", "A1_shared_grad_align", "A1_shared_loss_delta", "A1full_grad_align", "A1full_loss_delta"]

METRIC_COLUMNS = [
    "auc",
    "advantage",
    "tpr_at_1pct_fpr",
    "tpr_at_0_1pct_fpr",
]

REQUIRED_MIA_COLUMNS = [
    "seed",
    "client",
    "attack",
    "auc",
    "advantage",
    "n_members",
    "n_nonmembers",
]


def normalize_attack_records(data, file):
    """Accept a JSON list or a dictionary containing attacks."""

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        attacks = data.get("attacks")

        if isinstance(attacks, list):
            return attacks

        if isinstance(attacks, dict):
            records = []

            for name, metrics in attacks.items():
                if not isinstance(metrics, dict):
                    raise ValueError(
                        f"Invalid attack metrics in {file}: {name}"
                    )

                records.append({
                    **metrics,
                    "attack": name,
                })

            return records

    raise ValueError(
        f"Unsupported MIA JSON structure: {file}"
    )


def read_mia(results_dir):
    files = sorted(
        results_dir.glob(
            "seed_*/client*/client*_mia.json"
        )
    )

    rows = []

    for file in files:
        expected_seed = int(
            file.parent.parent.name.split("_", 1)[1]
        )

        expected_client = file.parent.name

        with file.open("r", encoding="utf-8") as f:
            data = json.load(f)

        records = normalize_attack_records(data, file)

        for item in records:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Attack record is not a dictionary: {file}"
                )

            row = dict(item)

            # Historical MIA JSON files use different metric names.
            # Normalize without changing the underlying measurements.
            aliases = {
                "roc_auc": "auc",
                "ci_lower": "auc_ci_lo",
                "ci_upper": "auc_ci_hi",
                "tpr_at_0.1pct_fpr": "tpr_at_0_1pct_fpr",
            }
            for old, new in aliases.items():
                if old in row:
                    if new in row and pd.notna(row[new]) and pd.notna(row[old]):
                        if str(row[new]) != str(row[old]):
                            raise ValueError(f"Conflicting {old}/{new} in {file}")
                    if new not in row or pd.isna(row[new]):
                        row[new] = row[old]

            if not row.get("attack"):
                raise ValueError(
                    f"Missing attack name: {file}"
                )

            if (
                "seed" in row
                and int(row["seed"]) != expected_seed
            ):
                raise ValueError(
                    f"Seed mismatch in {file}"
                )

            if (
                "client_id" in row
                and str(row["client_id"]) != expected_client
            ):
                raise ValueError(
                    f"Client mismatch in {file}"
                )

            if (
                "client" in row
                and str(row["client"]) != expected_client
            ):
                raise ValueError(
                    f"Client mismatch in {file}"
                )

            row["seed"] = expected_seed
            row["client"] = expected_client
            row["method"] = "PFTL"

            rows.append(row)

    if not rows:
        return pd.DataFrame(), len(files)

    df = pd.DataFrame(rows)

    missing = set(REQUIRED_MIA_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required MIA columns: {sorted(missing)}"
        )

    numeric_columns = [
        "auc",
        "auc_ci_lo",
        "auc_ci_hi",
        "advantage",
        "tpr_at_1pct_fpr",
        "tpr_at_0_1pct_fpr",
        "n_members",
        "n_nonmembers",
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col], errors="raise"
            )

    # Save malformed/incomplete records separately instead of aborting the
    # analysis of valid seeds. Never impute an AUC or advantage.
    invalid = df[REQUIRED_MIA_COLUMNS].isna().any(axis=1)
    for col in ["auc", "advantage", "n_members", "n_nonmembers"]:
        invalid |= ~pd.Series(__import__("numpy").isfinite(df[col]), index=df.index)
    invalid |= ~df["auc"].between(0, 1)
    invalid |= (df["n_members"] <= 0) | (df["n_nonmembers"] <= 0)
    if invalid.any():
        invalid_path = read_mia.analysis_dir / "pftl_mia_invalid_records.csv"
        invalid_path.parent.mkdir(parents=True, exist_ok=True)
        df.loc[invalid].to_csv(invalid_path, index=False)
        print(f"WARNING: {invalid.sum()} invalid/incomplete MIA records; details: {invalid_path}")
        df = df.loc[~invalid].copy()
    else:
        # Remove stale diagnostic output from a previous analysis.
        invalid_path = read_mia.analysis_dir / "pftl_mia_invalid_records.csv"
        if invalid_path.exists():
            invalid_path.unlink()

    bounded_columns = [
        "auc",
        "auc_ci_lo",
        "auc_ci_hi",
        "tpr_at_1pct_fpr",
        "tpr_at_0_1pct_fpr",
    ]

    for col in bounded_columns:
        if col in df.columns:
            if not df[col].dropna().between(0, 1).all():
                raise ValueError(
                    f"Values outside [0, 1] in {col}"
                )

    if "auc_ci_lo" in df and "auc_ci_hi" in df:
        invalid_ci = (
            (df["auc_ci_lo"] > df["auc"])
            | (df["auc"] > df["auc_ci_hi"])
        )

        if invalid_ci.any():
            raise ValueError(
                "Invalid AUC confidence interval"
            )

    if (
        (df["n_members"] <= 0).any()
        or (df["n_nonmembers"] <= 0).any()
    ):
        raise ValueError(
            "Member and nonmember counts must be positive"
        )

    if df.empty:
        return pd.DataFrame(), len(files)

    keys = ["seed", "client", "attack"]

    duplicates = df.duplicated(keys, keep=False)

    if duplicates.any():
        raise ValueError(
            "Duplicate seed/client/attack records:\n"
            + df.loc[duplicates, keys].to_string(index=False)
        )

    # Match FedProto per-client MIA CSV schema without changing attack scores.
    canonical = [
        "seed", "client", "attack", "auc", "auc_ci_lo", "auc_ci_hi",
        "tpr_at_1pct_fpr", "tpr_at_0_1pct_fpr", "advantage",
        "n_members", "n_nonmembers",
    ]
    for column in canonical:
        if column not in df.columns:
            df[column] = float("nan")
    for (seed, client), group in df.groupby(["seed", "client"], sort=True):
        destination = results_dir / f"seed_{int(seed)}" / client / f"{client}_mia_metrics.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(".tmp")
        group[canonical].sort_values("attack").to_csv(temp, index=False)
        temp.replace(destination)

    df = df.sort_values(keys).reset_index(drop=True)

    first_columns = [
        "method",
        "seed",
        "client",
        "attack",
    ]

    remaining = [
        c for c in df.columns
        if c not in first_columns
    ]

    df = df[first_columns + remaining]

    return df, len(files)


def metric_summary(df, group_columns):
    """Calculate mean, SD and sample count for each metric."""

    available = [
        col for col in METRIC_COLUMNS
        if col in df.columns
    ]

    if not available:
        return pd.DataFrame()

    result = (
        df.groupby(group_columns)[available]
        .agg(["count", "mean", "std"])
        .reset_index()
    )

    result.columns = [
        "_".join(str(x) for x in col if x != "")
        if isinstance(col, tuple)
        else col
        for col in result.columns
    ]

    return result


def create_coverage(df):
    """Check discovered or explicitly expected combinations."""

    seeds = (
        EXPECTED_SEEDS
        if EXPECTED_SEEDS
        else sorted(df["seed"].unique())
    )

    clients = (
        EXPECTED_CLIENTS
        if EXPECTED_CLIENTS
        else sorted(df["client"].unique())
    )

    attacks = (
        EXPECTED_ATTACKS
        if EXPECTED_ATTACKS
        else sorted(df["attack"].unique())
    )

    present = set(
        zip(
            df["seed"],
            df["client"],
            df["attack"],
        )
    )

    rows = []

    for seed, client, attack in product(
        seeds, clients, attacks
    ):
        rows.append({
            "seed": int(seed),
            "client": client,
            "attack": attack,
            "present": (
                seed, client, attack
            ) in present,
        })

    return pd.DataFrame(rows)


def read_ids_fpr(results_dir):
    """Keep IDS classifier FPR separate from MIA metrics."""

    files = sorted(
        results_dir.glob(
            "seed_*/client*/client*_final_fpr.csv"
        )
    )

    frames = []

    for file in files:
        seed = int(
            file.parent.parent.name.split("_", 1)[1]
        )

        client = file.parent.name

        df = pd.read_csv(file)

        # Avoid duplicate metadata columns.
        for col in ["method", "seed", "client"]:
            if col in df.columns:
                df = df.drop(columns=[col])

        df.insert(0, "client", client)
        df.insert(0, "seed", seed)
        df.insert(0, "method", "PFTL")

        frames.append(df)

    if not frames:
        return pd.DataFrame(), 0

    combined = pd.concat(
        frames, ignore_index=True
    )

    return combined, len(files)


def save_csv(df, path):
    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(path, index=False)
    print("Saved:", path)




def export_analysis_tables(mia, analysis_dir):
    """Export reviewer-ready CSV tables; never impute missing attack scores."""
    import numpy as np
    from scipy import stats

    keys = ["seed", "client", "attack"]
    if mia.duplicated(keys).any():
        raise ValueError("Duplicate seed/client/attack combinations")

    # Client x attack: descriptive statistics, including number of independent seeds.
    client = (mia.groupby(["client", "attack"], as_index=False)
              .agg(n_seeds=("seed", "nunique"), mean_auc=("auc", "mean"),
                   sd_auc=("auc", "std"), min_auc=("auc", "min"),
                   max_auc=("auc", "max"), mean_advantage=("advantage", "mean")))
    client["se_auc"] = client["sd_auc"] / np.sqrt(client["n_seeds"])
    critical = stats.t.ppf(0.975, client["n_seeds"] - 1)
    client["auc_ci95_low"] = (client["mean_auc"] - critical * client["se_auc"]).clip(0, 1)
    client["auc_ci95_high"] = (client["mean_auc"] + critical * client["se_auc"]).clip(0, 1)
    save_csv(client, analysis_dir / "pftl_mia_client_analysis.csv")

    # Long-form seed x attack averages; the client count makes missingness visible.
    seed = (mia.groupby(["seed", "attack"], as_index=False)
            .agg(mean_auc=("auc", "mean"), sd_auc=("auc", "std"),
                 n_clients=("client", "nunique"),
                 mean_advantage=("advantage", "mean")))
    save_csv(seed, analysis_dir / "pftl_mia_seed_analysis.csv")

    # Matrix for inspecting all seed/client/attack AUCs, with missing values as NaN.
    wide = mia.pivot(index=["seed", "client"], columns="attack", values="auc")
    wide.columns.name = None
    save_csv(wide.reset_index(), analysis_dir / "pftl_mia_auc_matrix.csv")

    # Fully observed seed-client pairs (all expected attacks), no fabricated scores.
    expected_attacks = EXPECTED_ATTACKS or sorted(mia["attack"].unique())
    complete = wide.dropna(subset=expected_attacks).reset_index()
    save_csv(complete, analysis_dir / "pftl_mia_complete_client_seed.csv")

    # Balanced panel: only seeds with all expected clients and all attacks.
    expected_clients = EXPECTED_CLIENTS or sorted(mia["client"].unique())
    counts = complete.groupby("seed")["client"].nunique()
    balanced_seeds = counts[counts == len(expected_clients)].index
    balanced = mia[mia["seed"].isin(balanced_seeds)].copy()
    save_csv(balanced, analysis_dir / "pftl_mia_balanced_panel.csv")
    balanced_seed = (balanced.groupby(["seed", "attack"], as_index=False)
                     .agg(mean_auc=("auc", "mean"), n_clients=("client", "nunique")))
    save_csv(balanced_seed, analysis_dir / "pftl_mia_balanced_seed_summary.csv")

    # Per-attack descriptive 95% t CI across seed means on the balanced panel.
    overall = (balanced_seed.groupby("attack", as_index=False)
               .agg(n_seeds=("seed", "nunique"), mean_auc=("mean_auc", "mean"),
                    sd_auc=("mean_auc", "std")))
    if not overall.empty:
        overall["se_auc"] = overall["sd_auc"] / np.sqrt(overall["n_seeds"])
        tcrit = stats.t.ppf(0.975, overall["n_seeds"] - 1)
        overall["auc_ci95_low"] = (overall["mean_auc"] - tcrit * overall["se_auc"]).clip(0, 1)
        overall["auc_ci95_high"] = (overall["mean_auc"] + tcrit * overall["se_auc"]).clip(0, 1)
    save_csv(overall, analysis_dir / "pftl_mia_balanced_overall_ci.csv")

    print(f"\nBalanced seeds (all {len(expected_clients)} clients, all {len(expected_attacks)} attacks): {list(balanced_seeds)}")
    print(f"Excluded from balanced-panel analysis: {sorted(set(mia['seed']) - set(balanced_seeds))}")
    print("Missing AUC values are not imputed. Confidence intervals describe variation across seeds.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
    )

    parser.add_argument(
        "--analysis",
        type=Path,
        default=DEFAULT_ANALYSIS,
    )

    args = parser.parse_args()

    args.analysis.mkdir(
        parents=True, exist_ok=True
    )

    read_mia.analysis_dir = args.analysis
    mia, mia_file_count = read_mia(args.results)
    ids_fpr, ids_file_count = read_ids_fpr(args.results)

    print("\n" + "=" * 65)
    print("PFTL MEMBERSHIP INFERENCE ANALYSIS")
    print("=" * 65)

    print("MIA JSON files:", mia_file_count)
    print("IDS FPR CSV files:", ids_file_count)

    if mia.empty:
        print("\nNo MIA results found.")
    else:
        all_path = (
            args.analysis / "pftl_mia_all_seeds.csv"
        )

        save_csv(mia, all_path)

        client_summary = metric_summary(
            mia, ["client", "attack"]
        )

        overall_summary = metric_summary(
            mia, ["attack"]
        )

        # Average across clients within each seed.
        # These seed-level rows are useful for paired analysis.
        seed_summary = (
            mia.groupby(["seed", "attack"])[
                [
                    c for c in METRIC_COLUMNS
                    if c in mia.columns
                ]
            ]
            .mean()
            .reset_index()
        )

        coverage = create_coverage(mia)

        export_analysis_tables(mia, args.analysis)

        # Keep the richer historical summary under a distinct name.
        save_csv(
            client_summary,
            args.analysis / "pftl_mia_detailed_summary.csv",
        )
        # FedProto-compatible client x attack summary.
        aligned_summary = (
            mia.groupby(["client", "attack"])
            .agg(
                n_seeds=("seed", "nunique"),
                mean_auc=("auc", "mean"),
                sd_auc=("auc", "std"),
                mean_advantage=("advantage", "mean"),
                sd_advantage=("advantage", "std"),
                mean_tpr_1pct=("tpr_at_1pct_fpr", "mean"),
                mean_tpr_0_1pct=("tpr_at_0_1pct_fpr", "mean"),
            ).reset_index()
        )
        save_csv(
            aligned_summary,
            args.analysis / "pftl_mia_summary.csv",
        )

        save_csv(
            overall_summary,
            args.analysis / "pftl_mia_overall_summary.csv",
        )

        save_csv(
            seed_summary,
            args.analysis / "pftl_mia_seed_summary.csv",
        )

        save_csv(
            coverage,
            args.analysis / "pftl_mia_coverage.csv",
        )

        print("\nRESULTS")
        print("-" * 65)

        print("Unique seeds:", mia["seed"].nunique())
        print("Unique clients:", mia["client"].nunique())
        print("Attack types:", mia["attack"].nunique())
        print("Total MIA rows:", len(mia))

        print("\nSeeds:")
        print(sorted(mia["seed"].unique().tolist()))

        print("\nAttack names:")
        for attack in sorted(mia["attack"].unique()):
            print(" ", attack)

        print("\nSeed coverage per client:")
        print(
            mia.groupby("client")["seed"]
            .nunique()
            .to_string()
        )

        print("\nAverage attack performance:")
        columns = [
            c for c in ["auc", "advantage"]
            if c in mia.columns
        ]

        print(
            mia.groupby("attack")[columns]
            .agg(["count", "mean", "std"])
            .round(5)
            .to_string()
        )

        missing = coverage[
            ~coverage["present"]
        ]

        print("\nMissing combinations:", len(missing))

        if not missing.empty:
            print(
                missing.head(50).to_string(index=False)
            )

        print(
            "\nNote: Coverage uses discovered seeds, "
            "clients and attacks unless EXPECTED_* "
            "lists are configured."
        )

    if not ids_fpr.empty:
        save_csv(
            ids_fpr,
            args.analysis / "pftl_ids_fpr_all_seeds.csv",
        )

        print("\nIDS FPR rows:", len(ids_fpr))

    print("\nDONE")


if __name__ == "__main__":
    main()
