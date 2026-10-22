#!/usr/bin/env python3.10

"""
Final Paired Statistical Analysis
=================================

Experiment 4:
Cross-Architecture Heterogeneity with Disjoint Attack-Label Spaces

Methods:
    1. Standalone
    2. PFTL
    3. FedProto

Statistical unit:
    Seed-level overall Macro-F1

Tests:
    - PFTL vs Standalone
    - FedProto vs Standalone
    - PFTL vs FedProto

For each comparison:
    - Mean paired difference
    - SD of paired difference
    - 95% CI
    - Shapiro-Wilk normality test
    - Paired t-test
    - Wilcoxon signed-rank test
    - Cohen's dz
    - Win / loss / tie counts

IMPORTANT:
The statistical test is performed across matched SEEDS,
not across individual client-seed observations.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import (
    t,
    ttest_rel,
    wilcoxon,
    shapiro,
)


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT"
)

RESULT_DIR = (
    BASE_DIR
    / "comparison_results"
)

INPUT_FILE = (
    RESULT_DIR
    / "overall_seed_level_paired.csv"
)

OUTPUT_FILE = (
    RESULT_DIR
    / "final_paired_significance_tests.csv"
)


# ============================================================
# Helper: find method column
# ============================================================

def find_column(df, method_name):
    """
    Find a method column without being sensitive to
    capitalization or surrounding spaces.
    """

    target = (
        method_name
        .strip()
        .lower()
    )

    for col in df.columns:

        if str(col).strip().lower() == target:
            return col

    return None


# ============================================================
# Paired statistical test
# ============================================================

def paired_test(
    df,
    method_a,
    method_b,
):
    """
    Calculate paired statistical tests.

    Difference is defined as:

        method_a - method_b

    Positive delta:
        method_a performs better.

    Negative delta:
        method_b performs better.
    """

    col_a = find_column(
        df,
        method_a,
    )

    col_b = find_column(
        df,
        method_b,
    )

    if col_a is None:
        raise ValueError(
            f"Could not find column for {method_a}.\n"
            f"Available columns: {list(df.columns)}"
        )

    if col_b is None:
        raise ValueError(
            f"Could not find column for {method_b}.\n"
            f"Available columns: {list(df.columns)}"
        )

    # --------------------------------------------------------
    # Keep only matched non-missing observations
    # --------------------------------------------------------

    paired = df[
        [
            col_a,
            col_b,
        ]
    ].dropna()

    a = paired[
        col_a
    ].to_numpy(
        dtype=float
    )

    b = paired[
        col_b
    ].to_numpy(
        dtype=float
    )

    if len(a) < 2:
        raise ValueError(
            f"Not enough paired observations for "
            f"{method_a} vs {method_b}."
        )

    # ========================================================
    # Paired difference
    # ========================================================

    delta = a - b

    n = len(delta)

    mean_a = np.mean(a)
    mean_b = np.mean(b)

    mean_delta = np.mean(delta)

    sd_delta = np.std(
        delta,
        ddof=1,
    )

    se_delta = (
        sd_delta
        / np.sqrt(n)
    )

    # ========================================================
    # 95% CI
    # ========================================================

    critical_t = t.ppf(
        0.975,
        df=n - 1,
    )

    ci_low = (
        mean_delta
        - critical_t * se_delta
    )

    ci_high = (
        mean_delta
        + critical_t * se_delta
    )

    # ========================================================
    # Shapiro-Wilk
    # ========================================================

    if n >= 3:

        shapiro_stat, shapiro_p = shapiro(
            delta
        )

    else:

        shapiro_stat = np.nan
        shapiro_p = np.nan

    # ========================================================
    # Paired t-test
    # ========================================================

    t_stat, t_p = ttest_rel(
        a,
        b,
    )

    # ========================================================
    # Wilcoxon signed-rank test
    # ========================================================

    try:

        w_stat, w_p = wilcoxon(
            a,
            b,
            alternative="two-sided",
            zero_method="wilcox",
        )

    except ValueError:

        w_stat = np.nan
        w_p = np.nan

    # ========================================================
    # Cohen's dz
    # ========================================================

    if sd_delta > 0:

        cohen_dz = (
            mean_delta
            / sd_delta
        )

    else:

        cohen_dz = np.nan

    # ========================================================
    # Win / loss / tie
    # ========================================================

    wins = int(
        np.sum(delta > 0)
    )

    losses = int(
        np.sum(delta < 0)
    )

    ties = int(
        np.sum(
            np.isclose(
                delta,
                0.0,
                atol=1e-12,
            )
        )
    )

    # ========================================================
    # Significance interpretation
    # ========================================================

    t_significant = (
        t_p < 0.05
    )

    w_significant = (
        (not np.isnan(w_p))
        and
        (w_p < 0.05)
    )

    if (
        t_significant
        and
        w_significant
    ):

        if mean_delta > 0:

            conclusion = (
                f"{method_a} significantly better "
                f"than {method_b}"
            )

        elif mean_delta < 0:

            conclusion = (
                f"{method_b} significantly better "
                f"than {method_a}"
            )

        else:

            conclusion = (
                "Significant tests but zero "
                "mean difference"
            )

    elif (
        t_significant
        or
        w_significant
    ):

        conclusion = (
            "Mixed statistical evidence"
        )

    else:

        conclusion = (
            "No statistically significant difference"
        )

    # ========================================================
    # Return results
    # ========================================================

    return {

        "comparison":
            f"{method_a} - {method_b}",

        "method_a":
            method_a,

        "method_b":
            method_b,

        "n_seeds":
            n,

        "method_a_mean":
            mean_a,

        "method_b_mean":
            mean_b,

        "mean_delta":
            mean_delta,

        "sd_delta":
            sd_delta,

        "ci95_low":
            ci_low,

        "ci95_high":
            ci_high,

        "shapiro_stat":
            shapiro_stat,

        "shapiro_p":
            shapiro_p,

        "paired_t_stat":
            t_stat,

        "paired_t_p":
            t_p,

        "wilcoxon_stat":
            w_stat,

        "wilcoxon_p":
            w_p,

        "cohen_dz":
            cohen_dz,

        "wins":
            wins,

        "losses":
            losses,

        "ties":
            ties,

        "conclusion":
            conclusion,

        "_delta":
            delta,
    }


# ============================================================
# Pretty print
# ============================================================

def print_result(
    result,
    seeds=None,
):

    print()
    print("=" * 88)

    print(
        f"PAIRED TEST: "
        f"{result['method_a']} "
        f"vs "
        f"{result['method_b']}"
    )

    print("=" * 88)

    print(
        f"Number of matched seeds : "
        f"{result['n_seeds']}"
    )

    print()

    print(
        f"{result['method_a']:<20}: "
        f"{result['method_a_mean']:.6f}"
    )

    print(
        f"{result['method_b']:<20}: "
        f"{result['method_b_mean']:.6f}"
    )

    print()

    print(
        f"Difference definition   : "
        f"{result['method_a']} - "
        f"{result['method_b']}"
    )

    print(
        f"Mean paired difference  : "
        f"{result['mean_delta']:+.6f}"
    )

    print(
        f"SD paired difference    : "
        f"{result['sd_delta']:.6f}"
    )

    print(
        f"95% CI                  : "
        f"[{result['ci95_low']:+.6f}, "
        f"{result['ci95_high']:+.6f}]"
    )

    print()

    print("-" * 88)
    print("NORMALITY OF PAIRED DIFFERENCES")
    print("-" * 88)

    print(
        f"Shapiro-Wilk statistic  : "
        f"{result['shapiro_stat']:.6f}"
    )

    print(
        f"Shapiro-Wilk p-value    : "
        f"{result['shapiro_p']:.8f}"
    )

    if not np.isnan(
        result["shapiro_p"]
    ):

        if result["shapiro_p"] >= 0.05:

            print(
                "Normality conclusion    : "
                "No evidence against normality"
            )

        else:

            print(
                "Normality conclusion    : "
                "Paired differences deviate "
                "from normality"
            )

    print()

    print("-" * 88)
    print("PAIRED T-TEST")
    print("-" * 88)

    print(
        f"t-statistic             : "
        f"{result['paired_t_stat']:.6f}"
    )

    print(
        f"p-value                 : "
        f"{result['paired_t_p']:.10f}"
    )

    print()

    print("-" * 88)
    print("WILCOXON SIGNED-RANK TEST")
    print("-" * 88)

    print(
        f"W statistic             : "
        f"{result['wilcoxon_stat']:.6f}"
    )

    print(
        f"p-value                 : "
        f"{result['wilcoxon_p']:.10f}"
    )

    print()

    print("-" * 88)
    print("EFFECT SIZE")
    print("-" * 88)

    print(
        f"Cohen's dz              : "
        f"{result['cohen_dz']:.6f}"
    )

    print()

    print("-" * 88)
    print("SEED-LEVEL OUTCOMES")
    print("-" * 88)

    print(
        f"{result['method_a']} wins"
        f"{'':<10}: "
        f"{result['wins']}/"
        f"{result['n_seeds']}"
    )

    print(
        f"{result['method_b']} wins"
        f"{'':<10}: "
        f"{result['losses']}/"
        f"{result['n_seeds']}"
    )

    print(
        f"Ties                    : "
        f"{result['ties']}/"
        f"{result['n_seeds']}"
    )

    # ========================================================
    # Per-seed differences
    # ========================================================

    print()

    print("-" * 88)
    print("PER-SEED PAIRED DIFFERENCES")
    print("-" * 88)

    delta = result["_delta"]

    if (
        seeds is not None
        and
        len(seeds) == len(delta)
    ):

        for seed, d in zip(
            seeds,
            delta,
        ):

            print(
                f"Seed {seed:<5}: "
                f"{d:+.6f}"
            )

    else:

        for i, d in enumerate(
            delta,
            start=1,
        ):

            print(
                f"Pair {i:<5}: "
                f"{d:+.6f}"
            )

    print()

    print("-" * 88)
    print("FINAL INTERPRETATION")
    print("-" * 88)

    print(
        result["conclusion"]
    )

    print("=" * 88)


# ============================================================
# Main
# ============================================================

def main():

    print()
    print("=" * 88)
    print("EXPERIMENT 4 — FINAL PAIRED STATISTICAL ANALYSIS")
    print("=" * 88)

    print(
        f"Input file:\n{INPUT_FILE}"
    )

    # ========================================================
    # Check file
    # ========================================================

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"\nInput file not found:\n"
            f"{INPUT_FILE}"
        )

    # ========================================================
    # Load
    # ========================================================

    df = pd.read_csv(
        INPUT_FILE
    )

    print()
    print(
        f"Rows loaded: {len(df)}"
    )

    print(
        f"Columns: {list(df.columns)}"
    )

    print()

    print(df.to_string(index=False))

    # ========================================================
    # Find seed column
    # ========================================================

    seed_col = find_column(
        df,
        "seed",
    )

    if seed_col is not None:

        seeds = (
            df[seed_col]
            .to_numpy()
        )

        print()
        print(
            f"Matched seeds: "
            f"{list(seeds)}"
        )

    else:

        seeds = None

        print(
            "\nWARNING: seed column not found."
        )

    # ========================================================
    # Check required method columns
    # ========================================================

    required_methods = [
        "Standalone",
        "PFTL",
        "FedProto",
    ]

    for method in required_methods:

        if find_column(
            df,
            method,
        ) is None:

            raise ValueError(
                f"\nCould not find '{method}' "
                f"in CSV columns.\n"
                f"Columns found: "
                f"{list(df.columns)}"
            )

    # ========================================================
    # Test 1:
    # PFTL vs Standalone
    # ========================================================

    pftl_vs_standalone = paired_test(
        df,
        "PFTL",
        "Standalone",
    )

    print_result(
        pftl_vs_standalone,
        seeds,
    )

    # ========================================================
    # Test 2:
    # FedProto vs Standalone
    # ========================================================

    fedproto_vs_standalone = paired_test(
        df,
        "FedProto",
        "Standalone",
    )

    print_result(
        fedproto_vs_standalone,
        seeds,
    )

    # ========================================================
    # Test 3:
    # PFTL vs FedProto
    #
    # THIS IS THE IMPORTANT TEST FOR YOUR QUESTION
    # ========================================================

    pftl_vs_fedproto = paired_test(
        df,
        "PFTL",
        "FedProto",
    )

    print_result(
        pftl_vs_fedproto,
        seeds,
    )

    # ========================================================
    # Save summary
    # ========================================================

    results = [
        pftl_vs_standalone,
        fedproto_vs_standalone,
        pftl_vs_fedproto,
    ]

    clean_results = []

    for result in results:

        clean_result = {
            key: value
            for key, value in result.items()
            if key != "_delta"
        }

        clean_results.append(
            clean_result
        )

    output_df = pd.DataFrame(
        clean_results
    )

    output_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ========================================================
    # Final summary
    # ========================================================

    print()
    print("=" * 88)
    print("FINAL SUMMARY")
    print("=" * 88)

    for result in results:

        print()

        print(
            f"{result['method_a']} "
            f"vs "
            f"{result['method_b']}"
        )

        print(
            f"  Mean delta: "
            f"{result['mean_delta']:+.6f}"
        )

        print(
            f"  95% CI: "
            f"[{result['ci95_low']:+.6f}, "
            f"{result['ci95_high']:+.6f}]"
        )

        print(
            f"  Paired t-test p: "
            f"{result['paired_t_p']:.10f}"
        )

        print(
            f"  Wilcoxon p: "
            f"{result['wilcoxon_p']:.10f}"
        )

        print(
            f"  Cohen's dz: "
            f"{result['cohen_dz']:.6f}"
        )

        print(
            f"  Conclusion: "
            f"{result['conclusion']}"
        )

    print()

    print("=" * 88)

    print(
        f"Results saved to:\n"
        f"{OUTPUT_FILE}"
    )

    print("=" * 88)


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    main()