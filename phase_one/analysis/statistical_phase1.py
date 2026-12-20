import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestPower
from statsmodels.stats.multitest import multipletests

# ============================================================
# SETTINGS
# ============================================================

FILE = (
    "/Users/azizahalq/Desktop/PFTL/phase_one/analysis/"
    "all_methods_analysis.csv"
)

OUTPUT = (
    "/Users/azizahalq/Desktop/PFTL/phase_one/analysis/"
    "phase1_statistical_analysis.xlsx"
)

METHODS = [
    "Standalone",
    "FedAvg",
    "FedClassAvg",
    "FedPer",
    "FedRep",
    "PFTL",
    "FedBN",
    "FedProx"
]

METRICS = [
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

ALPHA = 0.05
PFTL_NAME = "PFTL"

EXPECTED_CLIENTS = 6
EXPECTED_METHODS = 8
EXPECTED_SEEDS = 30

EXPECTED_ROWS = (
    EXPECTED_CLIENTS
    * EXPECTED_METHODS
    * EXPECTED_SEEDS
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(FILE)

# CSV uses:
# method, client, seed
# Rename once so the rest of the script is consistent.

df = df.rename(
    columns={
        "method": "Method",
        "client": "Client",
        "seed": "Seed"
    }
)

print("=" * 80)
print("PHASE ONE STATISTICAL ANALYSIS")
print("=" * 80)

print("\nRows:", len(df))
print("Columns:", df.columns.tolist())


# ============================================================
# BASIC CHECKS
# ============================================================

required_cols = [
    "Client",
    "Method",
    "Seed",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

missing = [
    c
    for c in required_cols
    if c not in df.columns
]

if missing:

    raise ValueError(
        f"Missing columns: {missing}"
    )


# ============================================================
# KEEP ONLY THE SIX PHASE-ONE METHODS
# ============================================================

df = df[
    df["Method"].isin(METHODS)
].copy()

print(
    "\nRows after method filtering:",
    len(df)
)

print(
    f"Expected rows: {EXPECTED_ROWS}"
)

if len(df) != EXPECTED_ROWS:

    raise ValueError(
        f"Expected {EXPECTED_ROWS} rows "
        f"(6 clients x 8 methods x 30 seeds), "
        f"but found {len(df)} rows."
    )

else:

    print(
        "Row count check: OK "
        "(1440 rows)"
    )


# ============================================================
# CHECK METHODS
# ============================================================

found_methods = sorted(
    df["Method"]
    .dropna()
    .unique()
    .tolist()
)

missing_methods = [
    method
    for method in METHODS
    if method not in found_methods
]

if missing_methods:

    raise ValueError(
        f"Missing methods: {missing_methods}"
    )

print("\nMethods found:")

for method in METHODS:

    print(f"  - {method}")

print("\nMethod check: OK")


# ============================================================
# MAKE SEED AND METRICS NUMERIC
# ============================================================

df["Seed"] = pd.to_numeric(
    df["Seed"],
    errors="coerce"
)

for metric in METRICS:

    df[metric] = pd.to_numeric(
        df[metric],
        errors="coerce"
    )

if df["Seed"].isna().any():

    raise ValueError(
        "Missing or non-numeric seed values found."
    )

for metric in METRICS:

    missing_metric = (
        df[metric]
        .isna()
        .sum()
    )

    if missing_metric > 0:

        raise ValueError(
            f"{metric} contains "
            f"{missing_metric} missing values."
        )

print("Numeric/missing-value check: OK")


# ============================================================
# CHECK DUPLICATES
# ============================================================

duplicates = df.duplicated(
    subset=[
        "Client",
        "Method",
        "Seed"
    ]
).sum()

print(
    "Duplicate Client-Method-Seed rows:",
    duplicates
)

if duplicates > 0:

    duplicate_rows = df[
        df.duplicated(
            subset=[
                "Client",
                "Method",
                "Seed"
            ],
            keep=False
        )
    ].sort_values(
        [
            "Client",
            "Method",
            "Seed"
        ]
    )

    print(
        duplicate_rows[
            [
                "Client",
                "Method",
                "Seed"
            ]
        ].to_string(
            index=False
        )
    )

    raise ValueError(
        "Duplicate Client-Method-Seed rows found. "
        "Fix duplicates before statistical analysis."
    )

print("Duplicate check: OK")


# ============================================================
# CHECK NUMBER OF SEEDS
# ============================================================

seed_counts = (
    df
    .groupby(
        [
            "Client",
            "Method"
        ]
    )["Seed"]
    .nunique()
    .unstack()
)

# Force method order
seed_counts = seed_counts.reindex(
    columns=METHODS
)

print(
    "\nUnique seed counts "
    "per Client/Method:"
)

print(seed_counts)

if not (
    seed_counts == EXPECTED_SEEDS
).all().all():

    raise ValueError(
        "Not every Client/Method combination "
        "contains exactly 30 seeds."
    )

print(
    "\n30-seed count check: OK"
)


# ============================================================
# CHECK MATCHED SEEDS
# ============================================================

for client in sorted(
    df["Client"].unique()
):

    method_seed_sets = {}

    for method in METHODS:

        seeds = set(
            df[
                (df["Client"] == client)
                &
                (df["Method"] == method)
            ]["Seed"].tolist()
        )

        method_seed_sets[
            method
        ] = seeds

    reference = (
        method_seed_sets[
            METHODS[0]
        ]
    )

    for method in METHODS[1:]:

        if (
            method_seed_sets[method]
            != reference
        ):

            missing_seeds = (
                reference
                -
                method_seed_sets[method]
            )

            extra_seeds = (
                method_seed_sets[method]
                -
                reference
            )

            print(
                f"\nSeed mismatch: "
                f"{client} | {method}"
            )

            print(
                "Missing seeds:",
                sorted(missing_seeds)
            )

            print(
                "Extra seeds:",
                sorted(extra_seeds)
            )

            raise ValueError(
                f"Seed mismatch for Client "
                f"{client}: "
                f"{METHODS[0]} and {method} "
                f"do not use identical seeds."
            )

print(
    "Matched-seed check: OK"
)


# ============================================================
# FUNCTIONS
# ============================================================

def descriptive_stats(values):
    """
    Calculate:
        N
        Mean
        Sample SD
        SE
        95% t confidence interval
    """

    x = np.asarray(
        values,
        dtype=float
    )

    x = x[
        ~np.isnan(x)
    ]

    n = len(x)

    if n < 2:

        raise ValueError(
            "At least two observations "
            "are required."
        )

    mean = np.mean(x)

    sd = np.std(
        x,
        ddof=1
    )

    se = (
        sd
        /
        np.sqrt(n)
    )

    tcrit = stats.t.ppf(
        1 - ALPHA / 2,
        df=n - 1
    )

    ci_low = (
        mean
        -
        tcrit * se
    )

    ci_high = (
        mean
        +
        tcrit * se
    )

    return {
        "N": n,
        "Mean": mean,
        "SD": sd,
        "SE": se,
        "CI95_Low": ci_low,
        "CI95_High": ci_high
    }


def kendalls_w_from_friedman(
    chi2,
    n,
    k
):
    """
    Kendall's W from Friedman chi-square.

    W = chi2 / [n * (k - 1)]

    n = number of matched seeds
    k = number of methods
    """

    return (
        chi2
        /
        (
            n
            *
            (k - 1)
        )
    )


def paired_analysis(
    pftl,
    baseline
):
    """
    Paired comparison:

        Difference = PFTL - Baseline

    Calculates:
        Mean paired difference
        SD of paired differences
        SE
        95% CI
        Paired t-test
        Cohen's dz
        Achieved two-sided power
    """

    pftl = np.asarray(
        pftl,
        dtype=float
    )

    baseline = np.asarray(
        baseline,
        dtype=float
    )

    if len(pftl) != len(baseline):

        raise ValueError(
            "PFTL and baseline must "
            "have equal numbers of "
            "matched seeds."
        )

    diff = (
        pftl
        -
        baseline
    )

    n = len(diff)

    mean_diff = np.mean(
        diff
    )

    sd_diff = np.std(
        diff,
        ddof=1
    )

    se_diff = (
        sd_diff
        /
        np.sqrt(n)
    )

    tcrit = stats.t.ppf(
        1 - ALPHA / 2,
        df=n - 1
    )

    ci_low = (
        mean_diff
        -
        tcrit * se_diff
    )

    ci_high = (
        mean_diff
        +
        tcrit * se_diff
    )

    # --------------------------------------------------------
    # PAIRED T-TEST
    # --------------------------------------------------------

    t_stat, p_value = (
        stats.ttest_rel(
            pftl,
            baseline
        )
    )

    # --------------------------------------------------------
    # COHEN'S dz
    # --------------------------------------------------------

    if sd_diff > 0:

        dz = (
            mean_diff
            /
            sd_diff
        )

    else:

        dz = np.nan

    # --------------------------------------------------------
    # ACHIEVED POWER
    # --------------------------------------------------------

    if (
        np.isfinite(dz)
        and
        abs(dz) > 0
    ):

        power = (
            TTestPower()
            .power(
                effect_size=abs(dz),
                nobs=n,
                alpha=ALPHA,
                alternative="two-sided"
            )
        )

    else:

        power = np.nan

    return {
        "N": n,
        "Mean_Difference": mean_diff,
        "SD_Difference": sd_diff,
        "SE_Difference": se_diff,
        "CI95_Low": ci_low,
        "CI95_High": ci_high,
        "Paired_t": t_stat,
        "Paired_p_Raw": p_value,
        "Cohens_dz": dz,
        "Power": power
    }


# ============================================================
# POWER SENSITIVITY / MINIMUM DETECTABLE EFFECT
# ============================================================

minimum_detectable_dz = (
    TTestPower()
    .solve_power(
        effect_size=None,
        nobs=EXPECTED_SEEDS,
        alpha=ALPHA,
        power=0.80,
        alternative="two-sided"
    )
)

print(
    "\nMinimum detectable paired "
    "effect size for 80% power:"
)

print(
    f"|dz| = "
    f"{minimum_detectable_dz:.4f}"
)


# ============================================================
# 1. DESCRIPTIVE STATISTICS
# ============================================================

descriptive_rows = []

for client in sorted(
    df["Client"].unique()
):

    for metric in METRICS:

        for method in METHODS:

            values = df[
                (df["Client"] == client)
                &
                (df["Method"] == method)
            ][metric].values

            result = (
                descriptive_stats(
                    values
                )
            )

            descriptive_rows.append(
                {
                    "Client": client,
                    "Metric": metric,
                    "Method": method,
                    **result
                }
            )

descriptive_df = pd.DataFrame(
    descriptive_rows
)


# ============================================================
# 2. FRIEDMAN TEST + KENDALL'S W
# ============================================================

friedman_rows = []

for client in sorted(
    df["Client"].unique()
):

    for metric in METRICS:

        pivot = df[
            df["Client"] == client
        ].pivot(
            index="Seed",
            columns="Method",
            values=metric
        )

        # Exact method order
        pivot = pivot[
            METHODS
        ]

        # Remove incomplete matched rows
        pivot = pivot.dropna()

        if len(pivot) != EXPECTED_SEEDS:

            raise ValueError(
                f"Client {client}, "
                f"{metric}: expected "
                f"30 matched seeds, "
                f"found {len(pivot)}."
            )

        arrays = [
            pivot[
                method
            ].values
            for method in METHODS
        ]

        chi2, p_value = (
            stats.friedmanchisquare(
                *arrays
            )
        )

        n = len(pivot)

        k = len(METHODS)

        W = (
            kendalls_w_from_friedman(
                chi2,
                n,
                k
            )
        )

        friedman_rows.append(
            {
                "Client": client,
                "Metric": metric,
                "N_Seeds": n,
                "N_Methods": k,
                "Friedman_Chi2": chi2,
                "df": k - 1,
                "p_value": p_value,
                "Kendalls_W": W
            }
        )

friedman_df = pd.DataFrame(
    friedman_rows
)


# ============================================================
# 3. PFTL VS EACH BASELINE
# ============================================================

paired_rows = []

baselines = [
    method
    for method in METHODS
    if method != PFTL_NAME
]

print(
    "\nPFTL baselines:"
)

for baseline in baselines:

    print(
        f"  PFTL vs {baseline}"
    )


for client in sorted(
    df["Client"].unique()
):

    for metric in METRICS:

        pivot = df[
            df["Client"] == client
        ].pivot(
            index="Seed",
            columns="Method",
            values=metric
        )

        # ----------------------------------------------------
        # First calculate the five raw paired tests
        # ----------------------------------------------------

        group_results = []

        for baseline in baselines:

            pair = pivot[
                [
                    PFTL_NAME,
                    baseline
                ]
            ].dropna()

            if (
                len(pair)
                != EXPECTED_SEEDS
            ):

                raise ValueError(
                    f"Client {client}, "
                    f"{metric}, "
                    f"PFTL vs {baseline}: "
                    f"expected 30 paired seeds, "
                    f"found {len(pair)}."
                )

            result = paired_analysis(
                pair[
                    PFTL_NAME
                ].values,
                pair[
                    baseline
                ].values
            )

            group_results.append(
                {
                    "Client": client,
                    "Metric": metric,
                    "Baseline": baseline,
                    "Comparison":
                        f"PFTL - {baseline}",
                    **result
                }
            )

        # ----------------------------------------------------
        # HOLM MULTIPLE-COMPARISON CORRECTION
        #
        # Family:
        # 5 planned PFTL-vs-baseline comparisons
        # within this Client x Metric combination.
        # ----------------------------------------------------

        raw_pvalues = [
            row[
                "Paired_p_Raw"
            ]
            for row in group_results
        ]

        reject_holm, p_holm, _, _ = (
            multipletests(
                raw_pvalues,
                alpha=ALPHA,
                method="holm"
            )
        )

        # ----------------------------------------------------
        # Add Holm results
        # ----------------------------------------------------

        for (
            row,
            adjusted_p,
            reject
        ) in zip(
            group_results,
            p_holm,
            reject_holm
        ):

            row[
                "Paired_p_Holm"
            ] = adjusted_p

            row[
                "Significant_Holm"
            ] = bool(reject)

            paired_rows.append(
                row
            )


paired_df = pd.DataFrame(
    paired_rows
)


# ============================================================
# 4. SAVE ACTUAL SEED-LEVEL DIFFERENCES
# ============================================================

seed_difference_rows = []

for client in sorted(
    df["Client"].unique()
):

    for metric in METRICS:

        pivot = df[
            df["Client"] == client
        ].pivot(
            index="Seed",
            columns="Method",
            values=metric
        )

        for baseline in baselines:

            pair = pivot[
                [
                    PFTL_NAME,
                    baseline
                ]
            ].dropna()

            if (
                len(pair)
                != EXPECTED_SEEDS
            ):

                raise ValueError(
                    f"{client}, {metric}, "
                    f"{baseline}: "
                    f"expected 30 seeds."
                )

            for seed, row in (
                pair.iterrows()
            ):

                difference = (
                    row[
                        PFTL_NAME
                    ]
                    -
                    row[
                        baseline
                    ]
                )

                seed_difference_rows.append(
                    {
                        "Client": client,
                        "Metric": metric,
                        "Seed": seed,
                        "Baseline": baseline,
                        "PFTL":
                            row[
                                PFTL_NAME
                            ],
                        "Baseline_Value":
                            row[
                                baseline
                            ],
                        "Difference_PFTL_minus_Baseline":
                            difference
                    }
                )

seed_differences_df = (
    pd.DataFrame(
        seed_difference_rows
    )
)


# ============================================================
# 5. FORMATTED DESCRIPTIVE TABLE
# ============================================================

formatted_descriptive = (
    descriptive_df.copy()
)

formatted_descriptive[
    "Mean_SD"
] = (
    formatted_descriptive[
        "Mean"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
    +
    " ± "
    +
    formatted_descriptive[
        "SD"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
)

formatted_descriptive[
    "CI95"
] = (
    "["
    +
    formatted_descriptive[
        "CI95_Low"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
    +
    ", "
    +
    formatted_descriptive[
        "CI95_High"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
    +
    "]"
)

formatted_descriptive = (
    formatted_descriptive[
        [
            "Client",
            "Metric",
            "Method",
            "N",
            "Mean_SD",
            "CI95"
        ]
    ]
)


# ============================================================
# 6. FORMATTED PAIRED TABLE
# ============================================================

formatted_paired = (
    paired_df.copy()
)

formatted_paired[
    "Mean_Difference"
] = (
    formatted_paired[
        "Mean_Difference"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
)

formatted_paired[
    "CI95"
] = (
    "["
    +
    formatted_paired[
        "CI95_Low"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
    +
    ", "
    +
    formatted_paired[
        "CI95_High"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
    +
    "]"
)

formatted_paired[
    "Paired_p_Raw"
] = (
    formatted_paired[
        "Paired_p_Raw"
    ].map(
        lambda x:
        f"{x:.6g}"
    )
)

formatted_paired[
    "Paired_p_Holm"
] = (
    formatted_paired[
        "Paired_p_Holm"
    ].map(
        lambda x:
        f"{x:.6g}"
    )
)

formatted_paired[
    "Cohens_dz"
] = (
    formatted_paired[
        "Cohens_dz"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
)

formatted_paired[
    "Power"
] = (
    formatted_paired[
        "Power"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
)

formatted_paired = (
    formatted_paired[
        [
            "Client",
            "Metric",
            "Comparison",
            "N",
            "Mean_Difference",
            "CI95",
            "Paired_p_Raw",
            "Paired_p_Holm",
            "Significant_Holm",
            "Cohens_dz",
            "Power"
        ]
    ]
)


# ============================================================
# 7. HOLM-SIGNIFICANT COMPARISONS ONLY
# ============================================================

significant_holm_df = (
    paired_df[
        paired_df[
            "Significant_Holm"
        ]
    ]
    .copy()
)

if not significant_holm_df.empty:

    significant_holm_df = (
        significant_holm_df[
            [
                "Client",
                "Metric",
                "Comparison",
                "Mean_Difference",
                "CI95_Low",
                "CI95_High",
                "Paired_p_Raw",
                "Paired_p_Holm",
                "Cohens_dz",
                "Power"
            ]
        ]
    )


# ============================================================
# 8. POWER / SENSITIVITY SUMMARY
# ============================================================

power_summary_df = pd.DataFrame(
    [
        {
            "N_Paired_Seeds":
                EXPECTED_SEEDS,
            "Alpha":
                ALPHA,
            "Target_Power":
                0.80,
            "Minimum_Detectable_Abs_dz":
                minimum_detectable_dz,
            "Test":
                "Two-sided paired t-test"
        }
    ]
)


# ============================================================
# 9. SAVE EVERYTHING TO EXCEL
# ============================================================

with pd.ExcelWriter(
    OUTPUT,
    engine="openpyxl"
) as writer:

    descriptive_df.to_excel(
        writer,
        sheet_name="Mean_SD_CI95",
        index=False
    )

    formatted_descriptive.to_excel(
        writer,
        sheet_name="Formatted_Descriptive",
        index=False
    )

    friedman_df.to_excel(
        writer,
        sheet_name="Friedman_KendallW",
        index=False
    )

    paired_df.to_excel(
        writer,
        sheet_name="Paired_Differences_Power",
        index=False
    )

    formatted_paired.to_excel(
        writer,
        sheet_name="Formatted_Paired",
        index=False
    )

    seed_differences_df.to_excel(
        writer,
        sheet_name="Seed_Level_Differences",
        index=False
    )

    significant_holm_df.to_excel(
        writer,
        sheet_name="Holm_Significant",
        index=False
    )

    power_summary_df.to_excel(
        writer,
        sheet_name="Power_Sensitivity",
        index=False
    )


# ============================================================
# 10. PRINT RESULTS
# ============================================================

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

print("\nSaved to:")
print(OUTPUT)


# ------------------------------------------------------------
# DESCRIPTIVE STATISTICS
# ------------------------------------------------------------

print("\n")
print("=" * 80)
print("MEAN ± SD AND 95% CI")
print("=" * 80)

print(
    formatted_descriptive
    .to_string(
        index=False
    )
)


# ------------------------------------------------------------
# FRIEDMAN + KENDALL W
# ------------------------------------------------------------

print("\n")
print("=" * 80)
print(
    "FRIEDMAN TEST + KENDALL'S W "
    "(6 METHODS)"
)
print("=" * 80)

friedman_print = (
    friedman_df.copy()
)

friedman_print[
    "Friedman_Chi2"
] = (
    friedman_print[
        "Friedman_Chi2"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
)

friedman_print[
    "p_value"
] = (
    friedman_print[
        "p_value"
    ].map(
        lambda x:
        f"{x:.6g}"
    )
)

friedman_print[
    "Kendalls_W"
] = (
    friedman_print[
        "Kendalls_W"
    ].map(
        lambda x:
        f"{x:.4f}"
    )
)

print(
    friedman_print
    .to_string(
        index=False
    )
)


# ------------------------------------------------------------
# PAIRED DIFFERENCES
# ------------------------------------------------------------

print("\n")
print("=" * 80)
print(
    "PFTL VS FIVE BASELINES:"
)
print(
    "PAIRED DIFFERENCES + "
    "RAW p + HOLM p + EFFECT SIZE + POWER"
)
print("=" * 80)

print(
    formatted_paired
    .to_string(
        index=False
    )
)


# ------------------------------------------------------------
# SIGNIFICANT AFTER HOLM
# ------------------------------------------------------------

print("\n")
print("=" * 80)
print(
    "SIGNIFICANT PFTL COMPARISONS "
    "AFTER HOLM CORRECTION"
)
print("=" * 80)

if significant_holm_df.empty:

    print(
        "No comparisons are significant "
        "after Holm correction."
    )

else:

    sig_print = (
        significant_holm_df.copy()
    )

    sig_print[
        "Mean_Difference"
    ] = (
        sig_print[
            "Mean_Difference"
        ].map(
            lambda x:
            f"{x:.4f}"
        )
    )

    sig_print[
        "Paired_p_Raw"
    ] = (
        sig_print[
            "Paired_p_Raw"
        ].map(
            lambda x:
            f"{x:.6g}"
        )
    )

    sig_print[
        "Paired_p_Holm"
    ] = (
        sig_print[
            "Paired_p_Holm"
        ].map(
            lambda x:
            f"{x:.6g}"
        )
    )

    sig_print[
        "Cohens_dz"
    ] = (
        sig_print[
            "Cohens_dz"
        ].map(
            lambda x:
            f"{x:.4f}"
        )
    )

    print(
        sig_print
        .to_string(
            index=False
        )
    )


# ============================================================
# 11. SHORT SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("SUMMARY")
print("=" * 80)

print(
    f"Total analyzed rows: "
    f"{len(df)}"
)

print(
    f"Clients: "
    f"{df['Client'].nunique()}"
)

print(
    f"Methods: "
    f"{df['Method'].nunique()}"
)

print(
    "Methods analyzed: "
    +
    ", ".join(METHODS)
)

print(
    f"Seeds per method/client: "
    f"{EXPECTED_SEEDS}"
)

print(
    "Metrics analyzed: "
    +
    ", ".join(METRICS)
)

print(
    "\nPairwise comparisons:"
)

print(
    "PFTL vs "
    +
    ", ".join(baselines)
)

print(
    "\nMultiple-comparison correction:"
)

print(
    "Holm correction applied separately "
    "within each Client x Metric family "
    "across the five planned "
    "PFTL-vs-baseline comparisons."
)

print(
    "\nPower sensitivity:"
)

print(
    f"With n={EXPECTED_SEEDS} paired seeds, "
    f"alpha={ALPHA}, and 80% target power, "
    f"the minimum detectable paired "
    f"effect is |dz| = "
    f"{minimum_detectable_dz:.4f}."
)

print(
    "\nOutput workbook:"
)

print(OUTPUT)

print(
    "\nSheets created:"
)

print(
    "1. Mean_SD_CI95"
)

print(
    "2. Formatted_Descriptive"
)

print(
    "3. Friedman_KendallW"
)

print(
    "4. Paired_Differences_Power"
)

print(
    "5. Formatted_Paired"
)

print(
    "6. Seed_Level_Differences"
)

print(
    "7. Holm_Significant"
)

print(
    "8. Power_Sensitivity"
)

print("\n" + "=" * 80)
print(
    "DONE: EIGHT-METHOD ANALYSIS COMPLETE"
)
print("=" * 80)