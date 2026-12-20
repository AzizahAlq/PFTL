
#!/usr/bin/env python3
"""
Homogeneous PFTL label-flipping statistical analysis.

Reads existing client_final_metrics.csv files.
Does not modify original experiment results.

Outputs:
  run_manifest.csv
  seed_coverage_matrix.csv
  all_client_results.csv
  per_seed_summary.csv
  overall_statistical_summary.csv
  per_client_statistical_summary.csv
  comparison_<metric>.csv
  robustness_degradation.csv
  clean_vs_attack_by_seed.csv
  honest_vs_malicious_summary.csv
  honest_client_matched_degradation_by_seed.csv
  honest_client_matched_degradation_summary.csv
  paired_wilcoxon_results.csv
  clean_vs_attack_wilcoxon.csv
"""

from pathlib import Path
import itertools

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

AGGREGATORS = ["mean", "median", "trimmed_mean"]
ATTACK_LEVELS = [0, 1, 2, 3]

SEEDS = [
    64, 256, 321, 456, 567,
    678, 789, 1024, 2048, 3141
]

CLIENTS = {f"client{i}" for i in range(1, 10)}

METRICS = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "fpr_benign_as_attack",
]


def save(df, name):
    path = OUT / name
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def summary(df, group_cols, metrics=METRICS):
    result = (
        df.groupby(group_cols)[metrics]
        .agg(["mean", "std", "count"])
    )

    result.columns = [
        f"{metric}_{stat}"
        for metric, stat in result.columns
    ]

    result = result.reset_index()

    for metric in metrics:
        n = result[f"{metric}_count"]
        sd = result[f"{metric}_std"]

        halfwidth = (
            t.ppf(0.975, n - 1)
            * sd / np.sqrt(n)
        )

        result[f"{metric}_ci95_lower"] = (
            result[f"{metric}_mean"] - halfwidth
        )

        result[f"{metric}_ci95_upper"] = (
            result[f"{metric}_mean"] + halfwidth
        )

    return result


def holm_correction(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(pvalues), np.nan)

    valid = np.where(np.isfinite(pvalues))[0]
    ordered = valid[np.argsort(pvalues[valid])]

    previous = 0.0

    for rank, idx in enumerate(ordered):
        value = min(
            1.0,
            pvalues[idx] * (len(ordered) - rank)
        )

        previous = max(previous, value)
        adjusted[idx] = previous

    return adjusted


def paired_test(x, y):
    paired = pd.concat(
        [x.rename("x"), y.rename("y")],
        axis=1
    ).dropna()

    differences = paired["x"] - paired["y"]

    if len(differences) < 2:
        return len(differences), np.nan, np.nan

    if (differences == 0).all():
        return len(differences), 0.0, 1.0

    p = wilcoxon(
        differences,
        alternative="two-sided"
    ).pvalue

    return (
        len(differences),
        differences.mean(),
        p
    )


# -------------------------------------------------
# 1. Collect and validate all runs
# -------------------------------------------------

frames = []
manifest = []

for agg, attack, seed in itertools.product(
    AGGREGATORS, ATTACK_LEVELS, SEEDS
):
    file = (
        RESULTS / agg
        / f"attack_{attack}of9"
        / f"seed_{seed}"
        / "client_final_metrics.csv"
    )

    record = {
        "aggregator": agg,
        "malicious_count": attack,
        "seed": seed,
        "file_exists": file.exists(),
        "complete": False,
        "status": "",
    }

    try:
        if not file.exists():
            raise FileNotFoundError(str(file))

        df = pd.read_csv(file)

        required = {
            "method", "aggregator",
            "malicious_count", "seed",
            "client", "rounds",
            "is_malicious", "gate_on",
            *METRICS
        }

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        df["client"] = (
            df["client"].astype(str).str.lower()
        )

        if (
            len(df) != 9
            or set(df["client"]) != CLIENTS
            or not df["client"].is_unique
        ):
            raise ValueError(
                "Expected nine unique clients"
            )

        for col in [
            "seed", "malicious_count",
            "rounds", "is_malicious",
            "gate_on", *METRICS
        ]:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        if not df["seed"].eq(seed).all():
            raise ValueError("Seed mismatch")

        if not df["malicious_count"].eq(attack).all():
            raise ValueError("Attack mismatch")

        if not df["aggregator"].eq(agg).all():
            raise ValueError("Aggregator mismatch")

        if not df["method"].str.lower().eq("pftl").all():
            raise ValueError("Method mismatch")

        if not df["rounds"].eq(50).all():
            raise ValueError("Round mismatch")

        if not df["gate_on"].eq(1).all():
            raise ValueError("Expected gate ON")

        if "split_seed" in df.columns:
            if not pd.to_numeric(
                df["split_seed"], errors="coerce"
            ).eq(42).all():
                raise ValueError("Split-seed mismatch")

        if df[METRICS].isna().any().any():
            raise ValueError("Missing metric values")

        if not (
            df[METRICS].ge(0).all().all()
            and df[METRICS].le(1).all().all()
        ):
            raise ValueError("Metrics outside [0,1]")

        expected_malicious = (
            df["client"]
            .str.replace("client", "", regex=False)
            .astype(int)
            .le(attack)
            .astype(int)
        )

        if not df["is_malicious"].eq(
            expected_malicious
        ).all():
            raise ValueError("Malicious flag mismatch")

        df["role"] = np.where(
            df["is_malicious"] == 1,
            "malicious",
            "honest"
        )

        df["source_file"] = str(
            file.relative_to(ROOT)
        )

        frames.append(df)

        record["complete"] = True
        record["status"] = "COMPLETE"

    except Exception as exc:
        record["status"] = f"ERROR: {exc}"

    manifest.append(record)


manifest_df = pd.DataFrame(manifest)
save(manifest_df, "run_manifest.csv")

coverage = manifest_df.pivot(
    index="seed",
    columns=["aggregator", "malicious_count"],
    values="complete"
)

coverage.to_csv(
    OUT / "seed_coverage_matrix.csv"
)

if not frames:
    raise SystemExit("No complete runs found")

all_df = pd.concat(frames, ignore_index=True)

all_df = all_df.sort_values([
    "aggregator",
    "malicious_count",
    "seed",
    "client"
])

save(all_df, "all_client_results.csv")


# -------------------------------------------------
# 2. Per-seed and overall statistics
# -------------------------------------------------

KEYS = [
    "aggregator",
    "malicious_count",
    "seed"
]

per_seed = (
    all_df.groupby(KEYS, as_index=False)[METRICS]
    .mean()
)

save(per_seed, "per_seed_summary.csv")

stats = summary(
    per_seed,
    ["aggregator", "malicious_count"]
)

save(stats, "overall_statistical_summary.csv")

client_stats = summary(
    all_df,
    ["aggregator", "malicious_count", "client"]
)

save(
    client_stats,
    "per_client_statistical_summary.csv"
)

for metric in METRICS:
    comparison = stats.pivot(
        index="malicious_count",
        columns="aggregator",
        values=f"{metric}_mean"
    )

    comparison.to_csv(
        OUT / f"comparison_{metric}.csv"
    )


# -------------------------------------------------
# 3. Overall robustness degradation
# -------------------------------------------------

clean = per_seed[
    per_seed["malicious_count"] == 0
].copy()

clean = clean[
    ["aggregator", "seed", *METRICS]
]

clean = clean.rename(
    columns={
        m: f"{m}_clean"
        for m in METRICS
    }
)

matched = per_seed.merge(
    clean,
    on=["aggregator", "seed"],
    how="left",
    validate="many_to_one"
)

for metric in METRICS:
    matched[f"{metric}_degradation"] = (
        matched[f"{metric}_clean"]
        - matched[metric]
    )

save(
    matched,
    "clean_vs_attack_by_seed.csv"
)

degradation_metrics = [
    f"{m}_degradation"
    for m in METRICS
]

degradation = summary(
    matched,
    ["aggregator", "malicious_count"],
    degradation_metrics
)

save(
    degradation,
    "robustness_degradation.csv"
)


# -------------------------------------------------
# 4. Honest versus malicious clients
# -------------------------------------------------

role_seed = (
    all_df.groupby(
        [*KEYS, "role"],
        as_index=False
    )[METRICS]
    .mean()
)

save(
    role_seed,
    "seed_level_by_role.csv"
)

role_summary = summary(
    role_seed,
    ["aggregator", "malicious_count", "role"]
)

save(
    role_summary,
    "honest_vs_malicious_summary.csv"
)


# -------------------------------------------------
# 5. Matched honest-client degradation
# -------------------------------------------------

clean_clients = all_df[
    all_df["malicious_count"] == 0
][
    ["aggregator", "seed", "client", *METRICS]
].copy()

clean_clients = clean_clients.rename(
    columns={
        m: f"{m}_clean"
        for m in METRICS
    }
)

honest = all_df[
    all_df["role"] == "honest"
].copy()

honest = honest.merge(
    clean_clients,
    on=["aggregator", "seed", "client"],
    how="left",
    validate="many_to_one"
)

for metric in METRICS:
    honest[f"{metric}_degradation"] = (
        honest[f"{metric}_clean"]
        - honest[metric]
    )

honest_seed = (
    honest.groupby(KEYS, as_index=False)[
        degradation_metrics
    ]
    .mean()
)

save(
    honest_seed,
    "honest_client_matched_degradation_by_seed.csv"
)

honest_summary = summary(
    honest_seed,
    ["aggregator", "malicious_count"],
    degradation_metrics
)

save(
    honest_summary,
    "honest_client_matched_degradation_summary.csv"
)


# -------------------------------------------------
# 6. Paired aggregator comparisons
# -------------------------------------------------

pairs = [
    ("median", "mean"),
    ("median", "trimmed_mean"),
    ("trimmed_mean", "mean")
]

tests = []

for attack in ATTACK_LEVELS:
    for metric in METRICS:

        family = []

        subset = per_seed[
            per_seed["malicious_count"] == attack
        ]

        for a, b in pairs:
            x = subset[
                subset["aggregator"] == a
            ].set_index("seed")[metric]

            y = subset[
                subset["aggregator"] == b
            ].set_index("seed")[metric]

            n, difference, p = paired_test(x, y)

            family.append({
                "malicious_count": attack,
                "metric": metric,
                "comparison": f"{a}_vs_{b}",
                "n_pairs": n,
                "mean_difference": difference,
                "p_raw": p
            })

        adjusted = holm_correction([
            row["p_raw"] for row in family
        ])

        for row, p_adj in zip(family, adjusted):
            row["p_holm"] = p_adj

        tests.extend(family)

save(
    pd.DataFrame(tests),
    "paired_wilcoxon_results.csv"
)


# -------------------------------------------------
# 7. Clean versus attacked Wilcoxon tests
# -------------------------------------------------

attack_tests = []

for population, data in [
    ("all_clients", matched),
    ("matched_honest_clients", honest_seed)
]:
    for agg in AGGREGATORS:

        family = []

        for attack in [1, 2, 3]:
            subset = data[
                (data["aggregator"] == agg)
                & (data["malicious_count"] == attack)
            ]

            differences = subset.set_index("seed")[
                "macro_f1_degradation"
            ]

            zeros = pd.Series(
                0.0,
                index=differences.index
            )

            n, mean_drop, p = paired_test(
                differences,
                zeros
            )

            family.append({
                "population": population,
                "aggregator": agg,
                "malicious_count": attack,
                "n_pairs": n,
                "mean_degradation": mean_drop,
                "p_raw": p
            })

        adjusted = holm_correction([
            row["p_raw"] for row in family
        ])

        for row, p_adj in zip(family, adjusted):
            row["p_holm"] = p_adj

        attack_tests.extend(family)

save(
    pd.DataFrame(attack_tests),
    "clean_vs_attack_wilcoxon.csv"
)


# -------------------------------------------------
# 8. Final integrity and summary
# -------------------------------------------------

completed = int(manifest_df["complete"].sum())

print("\n" + "=" * 70)
print("PFTL HOMOGENEOUS LABEL-FLIPPING ANALYSIS")
print("=" * 70)

print(f"Complete runs: {completed}/120")
print(f"Client records: {len(all_df)}")
print(f"Unique seeds: {per_seed['seed'].nunique()}")

print("\nMACRO-F1 AND BENIGN FPR")
print(
    stats[
        [
            "aggregator",
            "malicious_count",
            "macro_f1_mean",
            "macro_f1_std",
            "fpr_benign_as_attack_mean",
            "fpr_benign_as_attack_std"
        ]
    ].round(4).to_string(index=False)
)

print("\nHONEST VS MALICIOUS MACRO-F1")
print(
    role_summary[
        [
            "aggregator",
            "malicious_count",
            "role",
            "macro_f1_mean",
            "macro_f1_std"
        ]
    ].round(4).to_string(index=False)
)

print(f"\nAnalysis saved to: {OUT}")

if completed != 120:
    print(
        "\nWARNING: Some runs are missing or invalid. "
        "Check run_manifest.csv before reporting results."
    )
