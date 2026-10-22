#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Experiment 4 — FedProto Convergence / Stability Analysis
=========================================================

Setting:
    Cross-architecture heterogeneity with disjoint attack-label spaces.

Clients:
    C1 = MLP
    C2 = 1D-CNN
    C3 = LSTM
    C4 = Transformer
    C5 = MLP

Folder structure:
    fedproto_logs/
        client1_mlp/
            seed_5/
            seed_12/
            ...
        client2_cnn/
            seed_5/
            ...
        ...

Manuscript seeds:
    5, 12, 32, 45, 77, 101, 123, 190, 308, 999

Seed 17 is excluded.

Convergence/stability protocol:
    1. Extract round-wise validation Macro-F1.
    2. For each seed and round, average Macro-F1 across the five clients.
    3. Treat seed as the statistical unit.
    4. Compare:
           Rounds 41--45
       vs. Rounds 46--50
    5. Compute:
           Delta_stable =
           mean(F1_46:50) - mean(F1_41:45)
    6. Report mean change, SD, 95% CI, paired t-test,
       and Wilcoxon signed-rank test.

Interpretation:
    A small late-round change whose 95% CI includes zero is treated
    as empirical evidence that the training trajectory has reached
    a stable late-round region.

IMPORTANT:
    This is an empirical stability analysis.
    It is NOT a theoretical convergence guarantee.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats


# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT/"
    "fedproto_logs"
)

OUTPUT_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT/"
    "convergence_analysis_fedproto_exp4"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ---------------------------------------------------------------------
# Manuscript seeds
# ---------------------------------------------------------------------

SEEDS = [
    5,
    12,
    32,
    45,
    77,
    101,
    123,
    190,
    308,
    999,
]

EXCLUDED_SEED = 17


# ---------------------------------------------------------------------
# Rounds
# ---------------------------------------------------------------------

N_ROUNDS = 50

WINDOW_1 = list(
    range(41, 46)
)

WINDOW_2 = list(
    range(46, 51)
)


# ---------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------

CLIENTS = {
    "C1": "client1_mlp",
    "C2": "client2_cnn",
    "C3": "client3_lstm",
    "C4": "client4_transformer",
    "C5": "client5_mlp",
}


# ---------------------------------------------------------------------
# Candidate metric names
#
# The script searches these in order.
# ---------------------------------------------------------------------

METRIC_CANDIDATES = [
    "validation_macro_f1",
    "val_macro_f1",
    "local_val_macro_f1",
    "validation_f1",
    "val_f1",
    "macro_f1",
]


# =====================================================================
# FUNCTIONS
# =====================================================================

def mean_ci(values, confidence=0.95):
    """
    Calculate:
        mean
        sample SD
        t-based 95% CI
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    n = len(values)

    if n == 0:
        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        )

    mean = float(
        np.mean(values)
    )

    if n == 1:
        return (
            mean,
            np.nan,
            np.nan,
            np.nan,
        )

    sd = float(
        np.std(
            values,
            ddof=1,
        )
    )

    se = sd / np.sqrt(n)

    alpha = 1.0 - confidence

    tcrit = stats.t.ppf(
        1.0 - alpha / 2.0,
        df=n - 1,
    )

    lower = mean - tcrit * se
    upper = mean + tcrit * se

    return (
        mean,
        sd,
        float(lower),
        float(upper),
    )


# =====================================================================
# FILE DETECTION
# =====================================================================

def inspect_csv(file_path):
    """
    Check whether a CSV contains:
        seed/round information
        and
        one of the expected Macro-F1 columns.

    Returns:
        dataframe
        round column
        metric column

    or:
        None, None, None
    """

    try:
        df = pd.read_csv(
            file_path
        )

    except Exception:
        return None, None, None

    if df.empty:
        return None, None, None


    # -------------------------------------------------------------
    # Find round column
    # -------------------------------------------------------------

    round_candidates = [
        "round",
        "round_id",
        "communication_round",
        "global_round",
    ]

    round_col = None

    for col in round_candidates:

        if col in df.columns:

            round_col = col
            break


    if round_col is None:
        return None, None, None


    # -------------------------------------------------------------
    # Find Macro-F1 metric
    # -------------------------------------------------------------

    metric_col = None

    for col in METRIC_CANDIDATES:

        if col in df.columns:

            metric_col = col
            break


    # -------------------------------------------------------------
    # More flexible fallback
    # -------------------------------------------------------------

    if metric_col is None:

        possible = []

        for col in df.columns:

            name = col.lower()

            if (
                "f1" in name
                and
                "macro" in name
            ):
                possible.append(col)


        # Prefer validation metric
        validation_possible = [
            col
            for col in possible
            if (
                "val" in col.lower()
                or
                "validation" in col.lower()
            )
        ]


        if validation_possible:

            metric_col = (
                validation_possible[0]
            )

        elif possible:

            metric_col = possible[0]


    if metric_col is None:

        return None, None, None


    return (
        df,
        round_col,
        metric_col,
    )


def find_round_metrics_file(seed_dir):
    """
    Search all CSV files inside one seed directory.

    The function prefers files that:
        1. contain a round column
        2. contain validation Macro-F1
        3. contain at least approximately N_ROUNDS rows

    This prevents accidentally selecting a final-test summary CSV.
    """

    csv_files = sorted(
        seed_dir.glob("*.csv")
    )


    if not csv_files:

        raise FileNotFoundError(
            "\nNo CSV files found in:\n"
            f"{seed_dir}"
        )


    valid_candidates = []


    for file_path in csv_files:

        (
            df,
            round_col,
            metric_col,
        ) = inspect_csv(
            file_path
        )


        if df is None:
            continue


        # Count valid round values
        rounds = pd.to_numeric(
            df[round_col],
            errors="coerce",
        )

        valid_rounds = rounds[
            rounds.between(
                1,
                N_ROUNDS,
            )
        ]


        score = 0


        # ---------------------------------------------------------
        # Prefer validation metrics
        # ---------------------------------------------------------

        metric_lower = (
            metric_col.lower()
        )

        if (
            "validation" in metric_lower
            or
            "val" in metric_lower
        ):
            score += 100


        # ---------------------------------------------------------
        # Prefer filenames containing metrics / round
        # ---------------------------------------------------------

        filename_lower = (
            file_path.name.lower()
        )

        if "metric" in filename_lower:
            score += 20

        if "round" in filename_lower:
            score += 20

        if "fedproto" in filename_lower:
            score += 10


        # ---------------------------------------------------------
        # Prefer files containing the expected rounds
        # ---------------------------------------------------------

        unique_rounds = (
            valid_rounds
            .dropna()
            .astype(int)
            .nunique()
        )

        score += unique_rounds


        valid_candidates.append({
            "file": file_path,
            "df": df,
            "round_col": round_col,
            "metric_col": metric_col,
            "score": score,
            "unique_rounds": unique_rounds,
        })


    if not valid_candidates:

        print(
            "\nCSV files found but none contained "
            "both a round column and Macro-F1:"
        )

        for f in csv_files:
            print(
                "   ",
                f.name,
            )

        raise RuntimeError(
            "\nCould not identify the FedProto "
            "round-level metrics CSV in:\n"
            f"{seed_dir}"
        )


    # Highest score first
    valid_candidates = sorted(
        valid_candidates,
        key=lambda x: (
            x["score"],
            x["unique_rounds"],
        ),
        reverse=True,
    )


    selected = (
        valid_candidates[0]
    )


    return selected


# =====================================================================
# START
# =====================================================================

print(
    "\n" +
    "=" * 78
)

print(
    "EXPERIMENT 4 — FEDPROTO "
    "CONVERGENCE / STABILITY ANALYSIS"
)

print(
    "=" * 78
)


print(
    "\nBase directory:"
)

print(
    BASE_DIR
)


print(
    "\nOutput directory:"
)

print(
    OUTPUT_DIR
)


print(
    "\nManuscript seeds:"
)

print(
    SEEDS
)


print(
    f"\nSeed {EXCLUDED_SEED} excluded: "
    f"{'YES' if EXCLUDED_SEED not in SEEDS else 'NO'}"
)


print(
    f"\nExpected rounds: 1--{N_ROUNDS}"
)


print(
    "\nStability windows:"
)

print(
    f"Rounds "
    f"{WINDOW_1[0]}--{WINDOW_1[-1]}"
)

print(
    "versus"
)

print(
    f"Rounds "
    f"{WINDOW_2[0]}--{WINDOW_2[-1]}"
)


# =====================================================================
# LOAD CLIENT / SEED LOGS
# =====================================================================

print(
    "\n" +
    "=" * 78
)

print(
    "LOADING AND CHECKING LOGS"
)

print(
    "=" * 78
)


all_rows = []

file_selection_rows = []

duplicate_summary = []

duplicate_rows_all = []


for (
    client_label,
    client_folder,
) in CLIENTS.items():


    client_dir = (
        BASE_DIR /
        client_folder
    )


    print(
        f"\n{client_label} | "
        f"{client_folder}"
    )


    if not client_dir.exists():

        raise FileNotFoundError(
            "\nClient directory "
            "does not exist:\n"
            f"{client_dir}"
        )


    # -------------------------------------------------------------
    # Each seed has its own directory
    # -------------------------------------------------------------

    for seed in SEEDS:


        seed_dir = (
            client_dir /
            f"seed_{seed}"
        )


        if not seed_dir.exists():

            raise FileNotFoundError(
                "\nMissing seed directory:\n"
                f"{seed_dir}"
            )


        # ---------------------------------------------------------
        # Find correct round metrics CSV
        # ---------------------------------------------------------

        selected = (
            find_round_metrics_file(
                seed_dir
            )
        )


        metrics_file = (
            selected["file"]
        )

        df = (
            selected["df"].copy()
        )

        round_col = (
            selected["round_col"]
        )

        metric_col = (
            selected["metric_col"]
        )


        file_selection_rows.append({
            "client": client_label,
            "client_folder": client_folder,
            "seed": seed,
            "file": metrics_file.name,
            "round_column": round_col,
            "metric_column": metric_col,
            "unique_rounds_detected":
                selected["unique_rounds"],
        })


        # ---------------------------------------------------------
        # Normalize round and metric
        # ---------------------------------------------------------

        df[round_col] = (
            pd.to_numeric(
                df[round_col],
                errors="coerce",
            )
        )

        df[metric_col] = (
            pd.to_numeric(
                df[metric_col],
                errors="coerce",
            )
        )


        df = df.dropna(
            subset=[
                round_col,
                metric_col,
            ]
        ).copy()


        df[round_col] = (
            df[round_col]
            .astype(int)
        )


        # ---------------------------------------------------------
        # Keep only rounds 1--50
        # ---------------------------------------------------------

        df = df[
            df[round_col].between(
                1,
                N_ROUNDS,
            )
        ].copy()


        raw_count = len(df)


        # ---------------------------------------------------------
        # Duplicate detection
        # ---------------------------------------------------------

        duplicate_mask = (
            df.duplicated(
                subset=[
                    round_col,
                ],
                keep=False,
            )
        )


        duplicate_rows = (
            df[
                duplicate_mask
            ]
            .copy()
        )


        n_duplicate_rows = (
            len(
                duplicate_rows
            )
        )


        if n_duplicate_rows > 0:


            duplicate_rows[
                "client"
            ] = client_label

            duplicate_rows[
                "seed"
            ] = seed

            duplicate_rows[
                "source_file"
            ] = metrics_file.name


            duplicate_rows_all.append(
                duplicate_rows.copy()
            )


            # -----------------------------------------------------
            # Prefer latest timestamp for appended reruns
            # -----------------------------------------------------

            if "timestamp" in df.columns:


                df[
                    "_parsed_timestamp"
                ] = pd.to_datetime(
                    df["timestamp"],
                    errors="coerce",
                )


                df = df.sort_values(
                    by=[
                        round_col,
                        "_parsed_timestamp",
                    ]
                )


                df = df.drop_duplicates(
                    subset=[
                        round_col,
                    ],
                    keep="last",
                )


                df = df.drop(
                    columns=[
                        "_parsed_timestamp",
                    ],
                    errors="ignore",
                )


            else:


                warnings.warn(
                    f"{client_label}, "
                    f"seed {seed}: "
                    f"{n_duplicate_rows} duplicate "
                    "rows detected but no timestamp "
                    "column exists. Keeping the last "
                    "row in file order."
                )


                df = df.drop_duplicates(
                    subset=[
                        round_col,
                    ],
                    keep="last",
                )


        clean_count = len(df)


        duplicate_summary.append({
            "client": client_label,
            "client_folder":
                client_folder,
            "seed": seed,
            "raw_rows":
                raw_count,
            "duplicate_rows_detected":
                n_duplicate_rows,
            "clean_rows":
                clean_count,
        })


        # ---------------------------------------------------------
        # Round completeness
        # ---------------------------------------------------------

        expected_rounds = set(
            range(
                1,
                N_ROUNDS + 1,
            )
        )


        observed_rounds = set(
            df[
                round_col
            ].astype(int)
        )


        missing_rounds = sorted(
            expected_rounds
            -
            observed_rounds
        )


        extra_rounds = sorted(
            observed_rounds
            -
            expected_rounds
        )


        # ---------------------------------------------------------
        # Terminal information
        # ---------------------------------------------------------

        if (
            n_duplicate_rows == 0
        ):

            print(
                f"  seed {seed:>3}: "
                f"raw={raw_count}, "
                f"clean={clean_count}, "
                f"no duplicates"
            )

        else:

            print(
                f"  seed {seed:>3}: "
                f"raw={raw_count}, "
                f"duplicates="
                f"{n_duplicate_rows}, "
                f"clean={clean_count}"
            )


        print(
            f"      file   : "
            f"{metrics_file.name}"
        )

        print(
            f"      metric : "
            f"{metric_col}"
        )


        if missing_rounds:

            print(
                "      MISSING rounds: "
                f"{missing_rounds}"
            )


        if extra_rounds:

            print(
                "      EXTRA rounds: "
                f"{extra_rounds}"
            )


        # ---------------------------------------------------------
        # Standardize columns
        # ---------------------------------------------------------

        clean_seed_df = pd.DataFrame({
            "client":
                client_label,
            "client_folder":
                client_folder,
            "seed":
                seed,
            "round":
                df[round_col].astype(int),
            "macro_f1":
                df[metric_col].astype(float),
            "source_file":
                metrics_file.name,
            "source_metric":
                metric_col,
        })


        clean_seed_df = (
            clean_seed_df
            .sort_values(
                "round"
            )
            .reset_index(
                drop=True
            )
        )


        all_rows.append(
            clean_seed_df
        )


# =====================================================================
# SAVE FILE SELECTION INFORMATION
# =====================================================================

file_selection_df = (
    pd.DataFrame(
        file_selection_rows
    )
)


file_selection_file = (
    OUTPUT_DIR /
    "exp4_fedproto_selected_metric_files.csv"
)


file_selection_df.to_csv(
    file_selection_file,
    index=False,
)


# =====================================================================
# COMBINE CLEAN DATA
# =====================================================================

if not all_rows:

    raise RuntimeError(
        "\nNo valid FedProto "
        "round-level data found."
    )


clean_df = pd.concat(
    all_rows,
    ignore_index=True,
)


clean_df = clean_df.sort_values(
    by=[
        "client",
        "seed",
        "round",
    ]
).reset_index(
    drop=True
)


# =====================================================================
# DUPLICATE AUDIT FILES
# =====================================================================

duplicate_summary_df = (
    pd.DataFrame(
        duplicate_summary
    )
)


duplicate_summary_file = (
    OUTPUT_DIR /
    "exp4_fedproto_duplicate_cleanup_summary.csv"
)


duplicate_summary_df.to_csv(
    duplicate_summary_file,
    index=False,
)


duplicate_rows_file = (
    OUTPUT_DIR /
    "exp4_fedproto_duplicate_rows_before_cleanup.csv"
)


if duplicate_rows_all:

    duplicate_rows_df = (
        pd.concat(
            duplicate_rows_all,
            ignore_index=True,
        )
    )

    duplicate_rows_df.to_csv(
        duplicate_rows_file,
        index=False,
    )

else:

    pd.DataFrame(
        columns=[
            "client",
            "seed",
            "round",
        ]
    ).to_csv(
        duplicate_rows_file,
        index=False,
    )


# =====================================================================
# COMPLETENESS CHECK
# =====================================================================

print(
    "\n" +
    "=" * 78
)

print(
    "CLEAN DATA COMPLETENESS"
)

print(
    "=" * 78
)


expected_rows = (
    len(CLIENTS)
    *
    len(SEEDS)
    *
    N_ROUNDS
)


observed_rows = (
    len(clean_df)
)


print(
    f"Expected clean rows : "
    f"{expected_rows}"
)

print(
    f"Observed clean rows : "
    f"{observed_rows}"
)

print(
    f"Clients             : "
    f"{clean_df['client'].nunique()}"
)

print(
    f"Seeds               : "
    f"{clean_df['seed'].nunique()}"
)

print(
    f"Rounds              : "
    f"{clean_df['round'].min()}--"
    f"{clean_df['round'].max()}"
)


# ---------------------------------------------------------------------
# Check every client × seed has exactly 50 rounds
# ---------------------------------------------------------------------

count_table = (
    clean_df
    .groupby(
        [
            "client",
            "seed",
        ]
    )
    .size()
    .reset_index(
        name="n_rounds"
    )
)


bad_counts = (
    count_table[
        count_table[
            "n_rounds"
        ] != N_ROUNDS
    ]
)


# ---------------------------------------------------------------------
# Check exact round set
# ---------------------------------------------------------------------

bad_round_sets = []


expected_round_set = set(
    range(
        1,
        N_ROUNDS + 1,
    )
)


for (
    client,
    seed,
), group in clean_df.groupby(
    [
        "client",
        "seed",
    ]
):


    observed = set(
        group[
            "round"
        ].astype(int)
    )


    if (
        observed
        !=
        expected_round_set
    ):

        bad_round_sets.append({
            "client": client,
            "seed": seed,
            "missing":
                sorted(
                    expected_round_set
                    -
                    observed
                ),
            "extra":
                sorted(
                    observed
                    -
                    expected_round_set
                ),
        })


if (
    observed_rows
    !=
    expected_rows
    or
    not bad_counts.empty
    or
    bad_round_sets
):


    print(
        "\nERROR: "
        "CLEAN DATA CHECK FAILED."
    )


    if not bad_counts.empty:

        print(
            "\nIncorrect number "
            "of rounds:"
        )

        print(
            bad_counts.to_string(
                index=False
            )
        )


    if bad_round_sets:

        print(
            "\nIncorrect round sets:"
        )

        for item in bad_round_sets:
            print(item)


    raise RuntimeError(
        "\nAnalysis stopped. "
        "Expected exactly "
        "5 clients × 10 seeds × "
        "50 rounds = 2500 "
        "clean observations."
    )


print(
    "\nCLEAN DATA CHECK PASSED"
)

print(
    f"{len(CLIENTS)} clients × "
    f"{len(SEEDS)} seeds × "
    f"{N_ROUNDS} rounds = "
    f"{expected_rows} observations."
)


# =====================================================================
# DUPLICATE SUMMARY
# =====================================================================

print(
    "\n" +
    "=" * 78
)

print(
    "DUPLICATE CLEANUP SUMMARY"
)

print(
    "=" * 78
)


total_duplicate_rows = int(
    duplicate_summary_df[
        "duplicate_rows_detected"
    ].sum()
)


if total_duplicate_rows == 0:

    print(
        "\nNo duplicates detected."
    )

else:

    print(
        "\nDuplicate rows detected "
        "before cleanup: "
        f"{total_duplicate_rows}"
    )


    affected = (
        duplicate_summary_df[
            duplicate_summary_df[
                "duplicate_rows_detected"
            ] > 0
        ]
    )


    print(
        "\nAffected client-seed "
        "combinations:"
    )


    print(
        affected[
            [
                "client",
                "seed",
                "raw_rows",
                "duplicate_rows_detected",
                "clean_rows",
            ]
        ].to_string(
            index=False
        )
    )


# =====================================================================
# SAVE CLEAN ROUND DATA
# =====================================================================

clean_data_file = (
    OUTPUT_DIR /
    "exp4_fedproto_clean_round_data.csv"
)


clean_df.to_csv(
    clean_data_file,
    index=False,
)


# =====================================================================
# SEED × ROUND AGGREGATION
# =====================================================================

# Statistical unit = seed.
#
# For each seed and communication round:
#
#       F_bar(s,r)
#       =
#       mean across the five clients
#
# We DO NOT treat the 50 client-seed combinations
# as independent observations.


seed_round = (
    clean_df
    .groupby(
        [
            "seed",
            "round",
        ],
        as_index=False,
    )[
        "macro_f1"
    ]
    .mean()
    .rename(
        columns={
            "macro_f1":
                "mean_macro_f1_across_clients"
        }
    )
)


expected_seed_round_rows = (
    len(SEEDS)
    *
    N_ROUNDS
)


if (
    len(seed_round)
    !=
    expected_seed_round_rows
):

    raise RuntimeError(
        "\nSeed-round aggregation "
        "is incomplete."
    )


seed_round_file = (
    OUTPUT_DIR /
    "exp4_fedproto_seed_round_mean.csv"
)


seed_round.to_csv(
    seed_round_file,
    index=False,
)


# =====================================================================
# ROUND-WISE MEAN AND 95% CI ACROSS SEEDS
# =====================================================================

round_rows = []


for round_id in range(
    1,
    N_ROUNDS + 1,
):


    values = (
        seed_round.loc[
            seed_round[
                "round"
            ] == round_id,
            "mean_macro_f1_across_clients",
        ]
        .to_numpy(
            dtype=float
        )
    )


    if len(values) != len(SEEDS):

        raise RuntimeError(
            f"Round {round_id} "
            f"contains {len(values)} seeds "
            f"instead of {len(SEEDS)}."
        )


    (
        round_mean,
        round_sd,
        round_lower,
        round_upper,
    ) = mean_ci(
        values
    )


    round_rows.append({
        "round":
            round_id,
        "mean_macro_f1":
            round_mean,
        "sd_macro_f1":
            round_sd,
        "ci95_lower":
            round_lower,
        "ci95_upper":
            round_upper,
        "n_seeds":
            len(values),
    })


round_summary = (
    pd.DataFrame(
        round_rows
    )
)


round_summary_file = (
    OUTPUT_DIR /
    "exp4_fedproto_round_summary.csv"
)


round_summary.to_csv(
    round_summary_file,
    index=False,
)


# =====================================================================
# LATE-ROUND STABILITY
# =====================================================================

# -------------------------------------------------------------
# Mean of rounds 41--45 for each seed
# -------------------------------------------------------------

window1_seed = (
    seed_round[
        seed_round[
            "round"
        ].isin(
            WINDOW_1
        )
    ]
    .groupby(
        "seed"
    )[
        "mean_macro_f1_across_clients"
    ]
    .mean()
    .reindex(
        SEEDS
    )
)


# -------------------------------------------------------------
# Mean of rounds 46--50 for each seed
# -------------------------------------------------------------

window2_seed = (
    seed_round[
        seed_round[
            "round"
        ].isin(
            WINDOW_2
        )
    ]
    .groupby(
        "seed"
    )[
        "mean_macro_f1_across_clients"
    ]
    .mean()
    .reindex(
        SEEDS
    )
)


if (
    window1_seed.isna().any()
    or
    window2_seed.isna().any()
):

    raise RuntimeError(
        "\nMissing seed values "
        "in stability windows."
    )


# -------------------------------------------------------------
# Paired seed-level change
# -------------------------------------------------------------

late_change = (
    window2_seed
    -
    window1_seed
)


window1_mean = float(
    window1_seed.mean()
)


window2_mean = float(
    window2_seed.mean()
)


(
    change_mean,
    change_sd,
    change_lower,
    change_upper,
) = mean_ci(
    late_change.values
)


# =====================================================================
# STATISTICAL TESTS
# =====================================================================

t_stat, t_p = (
    stats.ttest_1samp(
        late_change.values,
        popmean=0.0,
    )
)


try:

    if np.allclose(
        late_change.values,
        0,
    ):

        wilcoxon_w = 0.0
        wilcoxon_p = 1.0

    else:

        (
            wilcoxon_w,
            wilcoxon_p,
        ) = stats.wilcoxon(
            late_change.values,
            zero_method="wilcox",
            alternative="two-sided",
        )

except ValueError:

    wilcoxon_w = np.nan
    wilcoxon_p = np.nan


# =====================================================================
# ROUND 50
# =====================================================================

round50_values = (
    seed_round.loc[
        seed_round[
            "round"
        ] == 50,
        [
            "seed",
            "mean_macro_f1_across_clients",
        ],
    ]
    .set_index(
        "seed"
    )
    .reindex(
        SEEDS
    )[
        "mean_macro_f1_across_clients"
    ]
)


if round50_values.isna().any():

    raise RuntimeError(
        "\nMissing Round 50 values."
    )


(
    round50_mean,
    round50_sd,
    round50_lower,
    round50_upper,
) = mean_ci(
    round50_values.values
)


# =====================================================================
# INTERPRETATION
# =====================================================================

if (
    change_lower
    <= 0
    <= change_upper
):

    interpretation = (
        "The 95% confidence interval includes zero. "
        "FedProto showed no evidence of a systematic "
        "late-round change and reached an empirically "
        "stable late-round region under the predefined "
        "criterion."
    )


elif change_lower > 0:

    interpretation = (
        "The 95% confidence interval is entirely above zero. "
        "FedProto was still systematically improving during "
        "the final rounds and had not reached the predefined "
        "late-round stability criterion by round 50."
    )


else:

    interpretation = (
        "The 95% confidence interval is entirely below zero. "
        "FedProto showed a systematic late-round decrease "
        "during the final rounds and therefore did not satisfy "
        "the predefined late-round stability criterion."
    )


# =====================================================================
# PRINT RESULTS
# =====================================================================

print(
    "\n" +
    "=" * 78
)

print(
    "LATE-ROUND STABILITY"
)

print(
    "=" * 78
)


print(
    f"Rounds "
    f"{WINDOW_1[0]}--"
    f"{WINDOW_1[-1]} mean : "
    f"{window1_mean:.6f}"
)


print(
    f"Rounds "
    f"{WINDOW_2[0]}--"
    f"{WINDOW_2[-1]} mean : "
    f"{window2_mean:.6f}"
)


print(
    f"Late-round change  : "
    f"{change_mean:+.6f}"
)


print(
    f"SD of change       : "
    f"{change_sd:.6f}"
)


print(
    f"95% CI             : "
    f"[{change_lower:+.6f}, "
    f"{change_upper:+.6f}]"
)


print(
    f"t-test             : "
    f"t={t_stat:.4f}, "
    f"p={t_p:.6f}"
)


print(
    f"Wilcoxon           : "
    f"W={wilcoxon_w:.1f}, "
    f"p={wilcoxon_p:.6f}"
)


print(
    "\nInterpretation:"
)

print(
    interpretation
)


print(
    "\n" +
    "=" * 78
)

print(
    "ROUND 50"
)

print(
    "=" * 78
)


print(
    f"Mean Macro-F1 : "
    f"{round50_mean:.6f}"
)


print(
    f"SD            : "
    f"{round50_sd:.6f}"
)


print(
    f"95% CI        : "
    f"[{round50_lower:.6f}, "
    f"{round50_upper:.6f}]"
)


# =====================================================================
# SEED-LEVEL STABILITY TABLE
# =====================================================================

seed_stability = (
    pd.DataFrame({
        "seed":
            SEEDS,

        "rounds_41_45_mean":
            window1_seed.values,

        "rounds_46_50_mean":
            window2_seed.values,

        "late_round_change":
            late_change.values,

        "round50_macro_f1":
            round50_values.values,
    })
)


seed_stability_file = (
    OUTPUT_DIR /
    "exp4_fedproto_seed_stability.csv"
)


seed_stability.to_csv(
    seed_stability_file,
    index=False,
)


# =====================================================================
# CONVERGENCE FIGURE
# =====================================================================

plt.figure(
    figsize=(
        8.5,
        5.2,
    )
)


x = (
    round_summary[
        "round"
    ]
    .to_numpy()
)


y = (
    round_summary[
        "mean_macro_f1"
    ]
    .to_numpy()
)


lower = (
    round_summary[
        "ci95_lower"
    ]
    .to_numpy()
)


upper = (
    round_summary[
        "ci95_upper"
    ]
    .to_numpy()
)


plt.plot(
    x,
    y,
    linewidth=2,
    label="FedProto",
)


plt.fill_between(
    x,
    lower,
    upper,
    alpha=0.20,
    label="95% CI",
)


plt.xlabel(
    "Communication Round"
)


plt.ylabel(
    "Validation Macro-F1"
)


plt.title(
    "Experiment 4 — "
    "FedProto Convergence and Stability"
)


plt.xlim(
    1,
    N_ROUNDS,
)


plt.grid(
    alpha=0.25
)


plt.legend()


plt.tight_layout()


png_file = (
    OUTPUT_DIR /
    "exp4_fedproto_convergence.png"
)


pdf_file = (
    OUTPUT_DIR /
    "exp4_fedproto_convergence.pdf"
)


plt.savefig(
    png_file,
    dpi=300,
    bbox_inches="tight",
)


plt.savefig(
    pdf_file,
    bbox_inches="tight",
)


plt.close()


# =====================================================================
# RESULTS TEXT FILE
# =====================================================================

results_file = (
    OUTPUT_DIR /
    "exp4_fedproto_convergence_results.txt"
)


with results_file.open(
    "w",
    encoding="utf-8",
) as f:


    f.write(
        "EXPERIMENT 4 — FEDPROTO "
        "CONVERGENCE / STABILITY ANALYSIS\n"
    )

    f.write(
        "=" * 70 +
        "\n\n"
    )


    f.write(
        "Experiment:\n"
    )

    f.write(
        "Cross-architecture heterogeneity "
        "with disjoint attack-label spaces\n\n"
    )


    f.write(
        f"Clients: "
        f"{len(CLIENTS)}\n"
    )


    f.write(
        f"Seeds: "
        f"{SEEDS}\n"
    )


    f.write(
        f"Rounds: "
        f"1--{N_ROUNDS}\n"
    )


    f.write(
        f"Seed {EXCLUDED_SEED} excluded: "
        f"YES\n\n"
    )


    f.write(
        "Statistical unit: random seed\n"
    )


    f.write(
        "For each seed and round, "
        "Macro-F1 was first averaged "
        "across the five clients.\n\n"
    )


    f.write(
        f"Rounds "
        f"{WINDOW_1[0]}--"
        f"{WINDOW_1[-1]} mean: "
        f"{window1_mean:.6f}\n"
    )


    f.write(
        f"Rounds "
        f"{WINDOW_2[0]}--"
        f"{WINDOW_2[-1]} mean: "
        f"{window2_mean:.6f}\n"
    )


    f.write(
        f"Late-round change: "
        f"{change_mean:+.6f}\n"
    )


    f.write(
        f"SD of change: "
        f"{change_sd:.6f}\n"
    )


    f.write(
        f"95% CI: "
        f"[{change_lower:+.6f}, "
        f"{change_upper:+.6f}]\n"
    )


    f.write(
        f"Paired t-test: "
        f"t={t_stat:.6f}, "
        f"p={t_p:.8f}\n"
    )


    f.write(
        f"Wilcoxon: "
        f"W={wilcoxon_w:.6f}, "
        f"p={wilcoxon_p:.8f}\n\n"
    )


    f.write(
        f"Round 50 mean Macro-F1: "
        f"{round50_mean:.6f}\n"
    )


    f.write(
        f"Round 50 SD: "
        f"{round50_sd:.6f}\n"
    )


    f.write(
        f"Round 50 95% CI: "
        f"[{round50_lower:.6f}, "
        f"{round50_upper:.6f}]\n\n"
    )


    f.write(
        "Interpretation:\n"
    )


    f.write(
        interpretation +
        "\n\n"
    )


    f.write(
        "This analysis provides empirical "
        "evidence of late-round stability "
        "under the evaluated conditions. "
        "It is not a theoretical convergence "
        "guarantee.\n"
    )


# =====================================================================
# FILE SUMMARY
# =====================================================================

print(
    "\n" +
    "=" * 78
)

print(
    "FILES CREATED"
)

print(
    "=" * 78
)


created_files = [
    png_file,
    pdf_file,
    results_file,
    file_selection_file,
    duplicate_summary_file,
    duplicate_rows_file,
    clean_data_file,
    seed_round_file,
    round_summary_file,
    seed_stability_file,
]


for file_path in created_files:

    print(
        f"{file_path.name:<60} "
        f"{file_path.exists()}"
    )


print(
    "\nOutput folder:"
)

print(
    OUTPUT_DIR
)


print(
    "\nDONE."
)