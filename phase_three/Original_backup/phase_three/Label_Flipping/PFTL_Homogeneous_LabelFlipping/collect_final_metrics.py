
#!/usr/bin/env python3
"""
PFTL Homogeneous Label-Flipping: Final Metrics Collector

Experiment:
    9 clients
    3 aggregators: mean, median, trimmed_mean
    4 attack levels: 0, 1, 2, 3 malicious clients
    10 seeds
    50 rounds
    Split seed: 42

Modes:
    --all:
        Read existing client_final_metrics.csv files
        from all experiment runs and consolidate them.

    --run-dir:
        Rebuild one run's client_final_metrics.csv
        from individual client output files.

The script never overwrites individual client results.
"""

import argparse
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"

AGGREGATORS = ["mean", "median", "trimmed_mean"]
ATTACK_LEVELS = [0, 1, 2, 3]
SEEDS = [
    64, 256, 321, 456, 567,
    678, 789, 1024, 2048, 3141
]

N_CLIENTS = 9
SPLIT_SEED = 42
ROUNDS = 50


def collect_single_run(
    run_dir,
    aggregator,
    malicious_count,
    seed,
):
    """Collect final metrics from nine clients."""

    run_dir = Path(run_dir)
    rows = []

    for i in range(1, N_CLIENTS + 1):
        client_dir = run_dir / f"client{i}"

        metrics_path = (
            client_dir /
            f"client{i}_pftl_final_metrics.csv"
        )

        fpr_path = (
            client_dir /
            f"client{i}_final_fpr.csv"
        )

        if not metrics_path.exists():
            raise FileNotFoundError(metrics_path)

        if not fpr_path.exists():
            raise FileNotFoundError(fpr_path)

        metrics = pd.read_csv(metrics_path)
        fpr = pd.read_csv(fpr_path)

        if len(metrics) != 1 or len(fpr) != 1:
            raise ValueError(
                f"Invalid metrics for client{i}"
            )

        r = metrics.iloc[0]
        f = fpr.iloc[0]

        if int(r["seed"]) != seed:
            raise ValueError(
                f"Seed mismatch for client{i}"
            )

        if int(r["rounds"]) != ROUNDS:
            raise ValueError(
                f"Round mismatch for client{i}"
            )

        expected_malicious = int(
            i <= malicious_count
        )

        if int(r["is_malicious"]) != expected_malicious:
            raise ValueError(
                f"Malicious flag mismatch for client{i}"
            )

        flipped = int(
            r["flipped_training_samples"]
        )

        total = int(
            r["total_training_samples"]
        )

        rows.append({
            "method": "pftl",
            "aggregator": aggregator,
            "gate_on": int(r["gate_enabled"]),
            "malicious_count": malicious_count,
            "is_malicious": expected_malicious,
            "client": f"client{i}",
            "seed": seed,
            "split_seed": SPLIT_SEED,
            "rounds": ROUNDS,
            "accuracy": float(
                r["test_accuracy"]
            ),
            "macro_precision": float(
                r["test_macro_precision"]
            ),
            "macro_recall": float(
                r["test_macro_recall"]
            ),
            "macro_f1": float(
                r["test_macro_f1"]
            ),
            "fpr_benign_as_attack": float(
                f["fpr_benign_as_attack"]
            ),
            "flipped_training_samples": flipped,
            "total_training_samples": total,
            "actual_flip_fraction": (
                flipped / max(1, total)
            ),
            "label_flip_rate_requested": float(
                r["label_flip_rate"]
            ),
        })

    df = pd.DataFrame(rows)

    if len(df) != N_CLIENTS:
        raise ValueError(
            "Expected exactly nine clients"
        )

    if df.isna().any().any():
        raise ValueError(
            "Missing values detected"
        )

    output = run_dir / "client_final_metrics.csv"
    df.to_csv(output, index=False)

    print(f"Saved: {output}")

    return df


def validate_existing_run(
    csv_path,
    aggregator,
    attack,
    seed,
):
    """Validate an existing nine-client results CSV."""

    df = pd.read_csv(csv_path)

    required = [
        "client",
        "accuracy",
        "macro_f1",
        "fpr_benign_as_attack",
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if len(df) != N_CLIENTS:
        raise ValueError(
            f"Expected 9 rows, found {len(df)}"
        )

    expected_clients = {
        f"client{i}"
        for i in range(1, N_CLIENTS + 1)
    }

    if set(df["client"]) != expected_clients:
        raise ValueError(
            "Missing or duplicate client IDs"
        )

    expected_metadata = {
        "aggregator": aggregator,
        "malicious_count": attack,
        "seed": seed,
        "split_seed": SPLIT_SEED,
        "rounds": ROUNDS,
    }

    for column, expected in expected_metadata.items():
        if column in df.columns:
            if not df[column].eq(expected).all():
                raise ValueError(
                    f"{column} mismatch"
                )

    if "is_malicious" in df.columns:
        for _, row in df.iterrows():
            client_id = int(
                str(row["client"]).replace(
                    "client", ""
                )
            )

            expected = int(
                client_id <= attack
            )

            if int(row["is_malicious"]) != expected:
                raise ValueError(
                    f"Malicious flag mismatch: "
                    f"client{client_id}"
                )

    numeric = [
        "accuracy",
        "macro_f1",
        "fpr_benign_as_attack",
    ]

    for column in numeric:
        values = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"Invalid {column} values"
            )

        if not values.between(0, 1).all():
            raise ValueError(
                f"{column} outside [0, 1]"
            )

    df = df.copy()

    df["method"] = "pftl"
    df["aggregator"] = aggregator
    df["malicious_count"] = attack
    df["seed"] = seed
    df["split_seed"] = SPLIT_SEED
    df["rounds"] = ROUNDS

    return df


def collect_all():
    """Combine all completed runs without changing originals."""

    frames = []
    integrity = []

    for aggregator in AGGREGATORS:
        for attack in ATTACK_LEVELS:
            for seed in SEEDS:

                run_dir = (
                    RESULTS /
                    aggregator /
                    f"attack_{attack}of9" /
                    f"seed_{seed}"
                )

                csv_path = (
                    run_dir /
                    "client_final_metrics.csv"
                )

                status = "complete"
                error = ""

                try:
                    if not csv_path.exists():
                        raise FileNotFoundError(
                            str(csv_path)
                        )

                    df = validate_existing_run(
                        csv_path,
                        aggregator,
                        attack,
                        seed,
                    )

                    frames.append(df)

                    print(
                        f"OK: {aggregator}, "
                        f"attack={attack}/9, "
                        f"seed={seed}"
                    )

                except Exception as exc:
                    status = "failed"
                    error = str(exc)

                    print(
                        f"FAILED: {aggregator}, "
                        f"attack={attack}/9, "
                        f"seed={seed}: {error}"
                    )

                integrity.append({
                    "aggregator": aggregator,
                    "malicious_count": attack,
                    "seed": seed,
                    "status": status,
                    "error": error,
                    "source_file": str(csv_path),
                })

    integrity_df = pd.DataFrame(integrity)

    integrity_path = (
        RESULTS /
        "pftl_homogeneous_run_integrity.csv"
    )

    integrity_df.to_csv(
        integrity_path,
        index=False,
    )

    if frames:
        combined = pd.concat(
            frames,
            ignore_index=True,
        )

        combined = combined.sort_values([
            "aggregator",
            "malicious_count",
            "seed",
            "client",
        ])

        combined_path = (
            RESULTS /
            "pftl_homogeneous_all_client_metrics.csv"
        )

        combined.to_csv(
            combined_path,
            index=False,
        )

        print(
            f"\nSaved: {combined_path}"
        )

        print(
            f"Client records: {len(combined)}"
        )

    completed = sum(
        r["status"] == "complete"
        for r in integrity
    )

    expected = (
        len(AGGREGATORS)
        * len(ATTACK_LEVELS)
        * len(SEEDS)
    )

    print(
        f"\nCompleted runs: {completed}/{expected}"
    )

    print(
        f"Integrity report: {integrity_path}"
    )


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--all",
        action="store_true",
    )

    mode.add_argument(
        "--run-dir",
        type=Path,
    )

    parser.add_argument("--aggregator")
    parser.add_argument("--malicious", type=int)
    parser.add_argument("--seed", type=int)

    args = parser.parse_args()

    if args.all:
        collect_all()
        return

    if (
        args.aggregator is None
        or args.malicious is None
        or args.seed is None
    ):
        parser.error(
            "--run-dir requires --aggregator, "
            "--malicious, and --seed"
        )

    collect_single_run(
        args.run_dir,
        args.aggregator,
        args.malicious,
        args.seed,
    )


if __name__ == "__main__":
    main()
