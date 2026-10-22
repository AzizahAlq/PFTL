#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


# ============================================================
# EXPERIMENT 4
# PFTL CONVERGENCE AND STABILITY ANALYSIS
#
# Correct duplicate handling:
#   - exact 10 manuscript seeds
#   - seed 17 excluded
#   - duplicates inspected before removal
#   - timestamp used to identify latest appended record
#   - duplicate-cleanup audit saved
#   - 5 clients x 10 seeds x 50 rounds required
#   - seed is the statistical unit
# ============================================================


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT/pftl_logs"
)

OUT_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT/"
    "convergence_analysis_pftl_exp4"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

CLIENTS = {
    "C1": "client1_mlp",
    "C2": "client2_cnn",
    "C3": "client3_lstm",
    "C4": "client4_transformer",
    "C5": "client5_mlp",
}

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

N_ROUNDS = 50

# Correct round-wise validation metric
METRIC_COL = "local_val_macro_f1"

# Stability windows
WINDOW_1 = list(range(41, 46))
WINDOW_2 = list(range(46, 51))

EXPECTED_CLEAN_ROWS = (
    len(CLIENTS)
    * len(SEEDS)
    * N_ROUNDS
)


# ============================================================
# 3. HELPER: MEAN + SD + 95% CI
# ============================================================

def mean_ci(values, confidence=0.95):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    n = len(values)

    if n == 0:
        return np.nan, np.nan, np.nan, np.nan

    mean = np.mean(values)

    if n == 1:
        return mean, np.nan, np.nan, np.nan

    sd = np.std(
        values,
        ddof=1
    )

    se = (
        sd
        / np.sqrt(n)
    )

    tcrit = stats.t.ppf(
        0.975,
        df=n - 1
    )

    margin = (
        tcrit
        * se
    )

    return (
        mean,
        sd,
        mean - margin,
        mean + margin
    )


# ============================================================
# 4. START
# ============================================================

print("\n" + "=" * 78)
print("EXPERIMENT 4 — PFTL CONVERGENCE / STABILITY ANALYSIS")
print("=" * 78)

print("\nBase directory:")
print(BASE_DIR)

print("\nOutput directory:")
print(OUT_DIR)

print("\nMetric:")
print(METRIC_COL)

print("\nManuscript seeds:")
print(SEEDS)

print("\nSeed 17 excluded: YES")


if not BASE_DIR.exists():

    raise FileNotFoundError(
        f"Base directory does not exist:\n"
        f"{BASE_DIR}"
    )


# ============================================================
# 5. LOAD + CLEAN DATA
# ============================================================

clean_frames = []

duplicate_summary = []
duplicate_details = []


print("\n" + "=" * 78)
print("LOADING AND CHECKING LOGS")
print("=" * 78)


for client_id, folder in CLIENTS.items():

    client_dir = (
        BASE_DIR
        / folder
    )

    if not client_dir.exists():

        raise FileNotFoundError(
            f"Missing client directory:\n"
            f"{client_dir}"
        )

    print(
        f"\n{client_id} | {folder}"
    )

    for seed in SEEDS:

        path = (
            client_dir
            / f"seed_{seed}"
            / "round_metrics.csv"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Missing file:\n{path}"
            )

        df = pd.read_csv(path)

        # ----------------------------------------------------
        # Required columns
        # ----------------------------------------------------

        required = [
            "seed",
            "round",
            "local_val_macro_f1",
            "mixed_val_macro_f1",
            "delta_macro_f1_mixed_minus_local",
            "switch_on",
            "gamma_local",
            "gamma_global",
            "sent_weights_type",
            "timestamp",
        ]

        missing = [
            c
            for c in required
            if c not in df.columns
        ]

        if missing:

            raise ValueError(
                f"\nMissing columns in:\n"
                f"{path}\n"
                f"{missing}"
            )

        # ----------------------------------------------------
        # Convert numerical columns
        # ----------------------------------------------------

        numeric_cols = [
            "seed",
            "round",
            "local_val_macro_f1",
            "mixed_val_macro_f1",
            "delta_macro_f1_mixed_minus_local",
            "switch_on",
            "gamma_local",
            "gamma_global",
        ]

        for col in numeric_cols:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        # ----------------------------------------------------
        # Parse timestamp
        # ----------------------------------------------------

        df["timestamp_parsed"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

        if df["timestamp_parsed"].isna().any():

            bad = df[
                df["timestamp_parsed"].isna()
            ]

            raise ValueError(
                f"\nInvalid timestamp found in:\n"
                f"{path}\n\n"
                f"{bad[['seed', 'round', 'timestamp']]}"
            )

        # ----------------------------------------------------
        # Select only requested seed
        # ----------------------------------------------------

        df = df[
            df["seed"] == seed
        ].copy()

        # ----------------------------------------------------
        # Keep only rounds 1--50
        # ----------------------------------------------------

        df = df[
            df["round"].between(
                1,
                N_ROUNDS
            )
        ].copy()

        raw_rows = len(df)

        # ----------------------------------------------------
        # DUPLICATE ANALYSIS
        # ----------------------------------------------------

        dup_mask = df.duplicated(
            subset=[
                "seed",
                "round"
            ],
            keep=False
        )

        dup_df = df[
            dup_mask
        ].copy()

        duplicate_rows = len(
            dup_df
        )

        if duplicate_rows > 0:

            duplicate_groups = (
                dup_df[
                    [
                        "seed",
                        "round"
                    ]
                ]
                .drop_duplicates()
                .shape[0]
            )

            print(
                f"  seed {seed:>3}: "
                f"raw={raw_rows}, "
                f"duplicate rows={duplicate_rows}, "
                f"duplicate rounds={duplicate_groups}"
            )

            # ------------------------------------------------
            # Save ALL duplicate candidates before cleaning
            # ------------------------------------------------

            detail = dup_df.copy()

            detail.insert(
                0,
                "client",
                client_id
            )

            detail.insert(
                1,
                "folder",
                folder
            )

            duplicate_details.append(
                detail
            )

        else:

            duplicate_groups = 0

            print(
                f"  seed {seed:>3}: "
                f"raw={raw_rows}, "
                f"no duplicates"
            )

        # ----------------------------------------------------
        # CLEANING RULE
        #
        # Sort by timestamp and retain the latest record for
        # each seed-round pair.
        #
        # This is appropriate for appended reruns because a
        # later execution has a later timestamp.
        # ----------------------------------------------------

        df = (
            df
            .sort_values(
                [
                    "seed",
                    "round",
                    "timestamp_parsed"
                ]
            )
            .drop_duplicates(
                subset=[
                    "seed",
                    "round"
                ],
                keep="last"
            )
            .sort_values(
                "round"
            )
            .reset_index(
                drop=True
            )
        )

        clean_rows = len(df)

        # ----------------------------------------------------
        # Audit record
        # ----------------------------------------------------

        duplicate_summary.append(
            {
                "client": client_id,
                "folder": folder,
                "seed": seed,
                "raw_rows": raw_rows,
                "duplicate_rows": duplicate_rows,
                "duplicate_round_groups": duplicate_groups,
                "clean_rows": clean_rows,
                "rows_removed": raw_rows - clean_rows,
            }
        )

        # ----------------------------------------------------
        # Verify exact rounds 1--50
        # ----------------------------------------------------

        observed_rounds = set(
            df[
                "round"
            ]
            .astype(int)
            .tolist()
        )

        expected_rounds = set(
            range(
                1,
                N_ROUNDS + 1
            )
        )

        missing_rounds = sorted(
            expected_rounds
            - observed_rounds
        )

        extra_rounds = sorted(
            observed_rounds
            - expected_rounds
        )

        if missing_rounds:

            raise ValueError(
                f"\nMissing rounds after cleanup:\n"
                f"Client: {client_id}\n"
                f"Seed: {seed}\n"
                f"Missing: {missing_rounds}"
            )

        if extra_rounds:

            raise ValueError(
                f"\nUnexpected rounds after cleanup:\n"
                f"{extra_rounds}"
            )

        if clean_rows != N_ROUNDS:

            raise ValueError(
                f"\nExpected exactly {N_ROUNDS} "
                f"clean rounds for {client_id}, "
                f"seed {seed}; found {clean_rows}."
            )

        # ----------------------------------------------------
        # Metric validation
        # ----------------------------------------------------

        if df[METRIC_COL].isna().any():

            raise ValueError(
                f"\nNaN in {METRIC_COL}:\n"
                f"{client_id}, seed {seed}"
            )

        # ----------------------------------------------------
        # Add metadata
        # ----------------------------------------------------

        df["client"] = client_id
        df["client_folder"] = folder

        clean_frames.append(
            df
        )


# ============================================================
# 6. SAVE DUPLICATE AUDIT
# ============================================================

duplicate_summary_df = pd.DataFrame(
    duplicate_summary
)

duplicate_summary_path = (
    OUT_DIR
    / "exp4_duplicate_cleanup_summary.csv"
)

duplicate_summary_df.to_csv(
    duplicate_summary_path,
    index=False
)


if duplicate_details:

    duplicate_details_df = pd.concat(
        duplicate_details,
        ignore_index=True
    )

else:

    duplicate_details_df = pd.DataFrame()


duplicate_details_path = (
    OUT_DIR
    / "exp4_duplicate_rows_before_cleanup.csv"
)

duplicate_details_df.to_csv(
    duplicate_details_path,
    index=False
)


# ============================================================
# 7. COMBINE CLEAN DATA
# ============================================================

data = pd.concat(
    clean_frames,
    ignore_index=True
)

data = (
    data
    .sort_values(
        [
            "seed",
            "round",
            "client"
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# 8. FINAL COMPLETENESS CHECK
# ============================================================

print("\n" + "=" * 78)
print("CLEAN DATA COMPLETENESS")
print("=" * 78)

print(
    f"Expected clean rows : "
    f"{EXPECTED_CLEAN_ROWS}"
)

print(
    f"Observed clean rows : "
    f"{len(data)}"
)

print(
    f"Clients             : "
    f"{data['client'].nunique()}"
)

print(
    f"Seeds               : "
    f"{data['seed'].nunique()}"
)

print(
    f"Rounds              : "
    f"{data['round'].min()}--"
    f"{data['round'].max()}"
)


if len(data) != EXPECTED_CLEAN_ROWS:

    raise RuntimeError(
        "\nClean dataset is incomplete."
    )


coverage = (
    data
    .groupby(
        [
            "client",
            "seed"
        ]
    )
    .size()
    .reset_index(
        name="n_rounds"
    )
)


bad_coverage = coverage[
    coverage[
        "n_rounds"
    ] != N_ROUNDS
]


if not bad_coverage.empty:

    print(
        bad_coverage.to_string(
            index=False
        )
    )

    raise RuntimeError(
        "Incomplete client-seed coverage."
    )


print(
    "\nCLEAN DATA CHECK PASSED"
)

print(
    f"{len(CLIENTS)} clients × {len(SEEDS)} seeds × "
    f"{N_ROUNDS} rounds = {EXPECTED_CLEAN_ROWS} observations."
)


# ============================================================
# 9. PRINT DUPLICATE CLEANUP SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("DUPLICATE CLEANUP SUMMARY")
print("=" * 78)


duplicates_only = (
    duplicate_summary_df[
        duplicate_summary_df[
            "duplicate_rows"
        ] > 0
    ]
)


if duplicates_only.empty:

    print(
        "\nNo duplicates detected."
    )

else:

    print(
        "\nClient-seed combinations "
        "containing duplicates:\n"
    )

    print(
        duplicates_only[
            [
                "client",
                "seed",
                "raw_rows",
                "duplicate_rows",
                "duplicate_round_groups",
                "clean_rows",
                "rows_removed",
            ]
        ]
        .to_string(
            index=False
        )
    )


# ============================================================
# 10. SAVE CLEAN DATA
# ============================================================

clean_data_path = (
    OUT_DIR
    / "exp4_pftl_clean_round_data.csv"
)

data.to_csv(
    clean_data_path,
    index=False
)


# ============================================================
# 11. SEED-LEVEL ROUND PERFORMANCE
#
# IMPORTANT:
#
# Average across clients WITHIN each seed first.
#
# Each seed is one independent observation.
# ============================================================

seed_round = (
    data
    .groupby(
        [
            "seed",
            "round"
        ],
        as_index=False
    )[
        METRIC_COL
    ]
    .mean()
    .rename(
        columns={
            METRIC_COL:
            "seed_mean_macro_f1"
        }
    )
)


expected_seed_round = (
    len(SEEDS)
    * N_ROUNDS
)


if len(seed_round) != expected_seed_round:

    raise RuntimeError(
        "Unexpected seed-round count."
    )


# ============================================================
# 12. ROUND-WISE SUMMARY
# ============================================================

round_rows = []


for round_id in range(
    1,
    N_ROUNDS + 1
):

    values = (
        seed_round.loc[
            seed_round[
                "round"
            ] == round_id,
            "seed_mean_macro_f1"
        ]
        .to_numpy()
    )

    if len(values) != len(SEEDS):

        raise RuntimeError(
            f"Round {round_id} does not "
            f"contain 10 seed-level values."
        )

    (
        mean,
        sd,
        ci_low,
        ci_high
    ) = mean_ci(
        values
    )

    round_rows.append(
        {
            "round": round_id,
            "mean_macro_f1": mean,
            "sd_across_seeds": sd,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "n_seeds": len(values),
        }
    )


round_summary = pd.DataFrame(
    round_rows
)


# ============================================================
# 13. LATE-ROUND STABILITY
#
# rounds 41--45 versus rounds 46--50
#
# paired at seed level
# ============================================================

stability_rows = []


for seed in SEEDS:

    temp = seed_round[
        seed_round[
            "seed"
        ] == seed
    ]

    first_window = (
        temp.loc[
            temp[
                "round"
            ].isin(
                WINDOW_1
            ),
            "seed_mean_macro_f1"
        ]
        .mean()
    )

    second_window = (
        temp.loc[
            temp[
                "round"
            ].isin(
                WINDOW_2
            ),
            "seed_mean_macro_f1"
        ]
        .mean()
    )

    delta = (
        second_window
        - first_window
    )

    stability_rows.append(
        {
            "seed": seed,
            "mean_rounds_41_45":
                first_window,
            "mean_rounds_46_50":
                second_window,
            "delta":
                delta,
        }
    )


stability_df = pd.DataFrame(
    stability_rows
)


mean_41_45 = (
    stability_df[
        "mean_rounds_41_45"
    ]
    .mean()
)


mean_46_50 = (
    stability_df[
        "mean_rounds_46_50"
    ]
    .mean()
)


(
    delta_mean,
    delta_sd,
    delta_ci_low,
    delta_ci_high
) = mean_ci(
    stability_df[
        "delta"
    ]
    .to_numpy()
)


# ============================================================
# 14. LATE-ROUND TESTS
# ============================================================

delta_values = (
    stability_df[
        "delta"
    ]
    .to_numpy()
)


t_result = stats.ttest_1samp(
    delta_values,
    popmean=0.0
)


try:

    w_result = stats.wilcoxon(
        delta_values,
        zero_method="wilcox",
        alternative="two-sided"
    )

    w_stat = (
        w_result.statistic
    )

    w_p = (
        w_result.pvalue
    )

except ValueError:

    w_stat = np.nan
    w_p = np.nan


# ============================================================
# 15. ROUND 50
# ============================================================

round50 = (
    seed_round.loc[
        seed_round[
            "round"
        ] == 50,
        "seed_mean_macro_f1"
    ]
    .to_numpy()
)


(
    round50_mean,
    round50_sd,
    round50_ci_low,
    round50_ci_high
) = mean_ci(
    round50
)


# ============================================================
# 16. GATE ANALYSIS
# ============================================================

overall_gate = (
    data[
        "switch_on"
    ]
    .mean()
    * 100
)


gate_client = (
    data
    .groupby(
        "client",
        as_index=False
    )[
        "switch_on"
    ]
    .mean()
)


gate_client[
    "acceptance_rate_percent"
] = (
    gate_client[
        "switch_on"
    ]
    * 100
)


# ============================================================
# 17. INTERPRET STABILITY
# ============================================================

if (
    delta_ci_low
    <= 0
    <= delta_ci_high
):

    interpretation = (
        "The 95% confidence interval includes zero. "
        "There is no evidence of a systematic "
        "late-round change under this criterion."
    )

elif delta_mean > 0:

    interpretation = (
        "The 95% confidence interval is entirely "
        "above zero. PFTL was still systematically "
        "improving during the final rounds and had "
        "not reached the late-round stability "
        "criterion by round 50."
    )

else:

    interpretation = (
        "The 95% confidence interval is entirely "
        "below zero, indicating a systematic "
        "late-round decrease."
    )


# ============================================================
# 18. PRINT RESULTS
# ============================================================

print("\n" + "=" * 78)
print("LATE-ROUND STABILITY")
print("=" * 78)

print(
    f"Rounds 41--45 mean : "
    f"{mean_41_45:.6f}"
)

print(
    f"Rounds 46--50 mean : "
    f"{mean_46_50:.6f}"
)

print(
    f"Late-round change  : "
    f"{delta_mean:+.6f}"
)

print(
    f"SD of change       : "
    f"{delta_sd:.6f}"
)

print(
    f"95% CI             : "
    f"[{delta_ci_low:+.6f}, "
    f"{delta_ci_high:+.6f}]"
)

print(
    f"t-test             : "
    f"t={t_result.statistic:.4f}, "
    f"p={t_result.pvalue:.6f}"
)

print(
    f"Wilcoxon           : "
    f"W={w_stat}, "
    f"p={w_p:.6f}"
)

print(
    "\nInterpretation:"
)

print(
    interpretation
)


print("\n" + "=" * 78)
print("ROUND 50")
print("=" * 78)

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
    f"[{round50_ci_low:.6f}, "
    f"{round50_ci_high:.6f}]"
)


print("\n" + "=" * 78)
print("GATE BEHAVIOR")
print("=" * 78)

print(
    f"Overall gate acceptance rate: "
    f"{overall_gate:.2f}%"
)

print()

print(
    gate_client[
        [
            "client",
            "acceptance_rate_percent"
        ]
    ]
    .to_string(
        index=False,
        float_format=lambda x:
        f"{x:.2f}"
    )
)


# ============================================================
# 19. SAVE NUMERICAL OUTPUTS
# ============================================================

seed_round.to_csv(
    OUT_DIR
    / "exp4_pftl_seed_round_means.csv",
    index=False
)

round_summary.to_csv(
    OUT_DIR
    / "exp4_pftl_round_summary.csv",
    index=False
)

stability_df.to_csv(
    OUT_DIR
    / "exp4_pftl_late_round_stability_by_seed.csv",
    index=False
)

gate_client.to_csv(
    OUT_DIR
    / "exp4_pftl_gate_by_client.csv",
    index=False
)


# ============================================================
# 20. FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        7.2,
        4.6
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
        "ci95_low"
    ]
    .to_numpy()
)

upper = (
    round_summary[
        "ci95_high"
    ]
    .to_numpy()
)


line, = ax.plot(
    x,
    y,
    linewidth=2.2,
    label="Mean Macro-F1"
)


line_color = (
    line.get_color()
)


ax.fill_between(
    x,
    lower,
    upper,
    color=line_color,
    alpha=0.20,
    label="95% CI"
)


ax.set_xlabel(
    "Communication Round",
    fontsize=11
)

ax.set_ylabel(
    "Macro-F1",
    fontsize=11
)


ax.set_xlim(
    1,
    N_ROUNDS
)


ax.set_xticks(
    [
        1,
        5,
        10,
        15,
        20,
        25,
        30,
        35,
        40,
        45,
        50
    ]
)


y_min = max(
    0,
    lower.min() - 0.02
)

y_max = min(
    1,
    upper.max() + 0.02
)


ax.set_ylim(
    y_min,
    y_max
)


ax.tick_params(
    axis="both",
    labelsize=10
)


ax.grid(
    alpha=0.25,
    linestyle="--",
    linewidth=0.6
)


ax.legend(
    frameon=False,
    fontsize=9,
    loc="best"
)


plt.tight_layout()


# ============================================================
# 21. SAVE FIGURE
# ============================================================

png_path = (
    OUT_DIR
    / "exp4_pftl_convergence.png"
)

pdf_path = (
    OUT_DIR
    / "exp4_pftl_convergence.pdf"
)


plt.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    pdf_path,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 22. TEXT REPORT
# ============================================================

report_path = (
    OUT_DIR
    / "exp4_pftl_convergence_results.txt"
)


with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "EXPERIMENT 4 — PFTL CONVERGENCE "
        "AND STABILITY ANALYSIS\n"
    )

    f.write(
        "=" * 70
        + "\n\n"
    )

    f.write(
        "Seeds used:\n"
    )

    f.write(
        f"{SEEDS}\n\n"
    )

    f.write(
        "Seed 17 excluded.\n\n"
    )

    f.write(
        "Duplicate handling:\n"
    )

    f.write(
        "Duplicate seed-round entries were "
        "identified before analysis. Entries "
        "were ordered by timestamp and the "
        "latest timestamp was retained for "
        "each duplicated seed-round pair. "
        "Full cleanup details are stored in "
        "the duplicate audit CSV files.\n\n"
    )

    f.write(
        "Aggregation:\n"
    )

    f.write(
        "Macro-F1 was first averaged across "
        "the five clients within each seed "
        "and communication round. Statistical "
        "summaries were then calculated across "
        "the 10 seed-level observations.\n\n"
    )

    f.write(
        "Late-round stability\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        f"Rounds 41-45 mean: "
        f"{mean_41_45:.6f}\n"
    )

    f.write(
        f"Rounds 46-50 mean: "
        f"{mean_46_50:.6f}\n"
    )

    f.write(
        f"Change: "
        f"{delta_mean:+.6f}\n"
    )

    f.write(
        f"95% CI: "
        f"[{delta_ci_low:+.6f}, "
        f"{delta_ci_high:+.6f}]\n"
    )

    f.write(
        f"t-test p: "
        f"{t_result.pvalue:.8f}\n"
    )

    f.write(
        f"Wilcoxon p: "
        f"{w_p:.8f}\n\n"
    )

    f.write(
        interpretation
        + "\n\n"
    )

    f.write(
        "Round 50\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        f"Mean Macro-F1: "
        f"{round50_mean:.6f}\n"
    )

    f.write(
        f"SD: "
        f"{round50_sd:.6f}\n"
    )

    f.write(
        f"95% CI: "
        f"[{round50_ci_low:.6f}, "
        f"{round50_ci_high:.6f}]\n\n"
    )

    f.write(
        f"Overall gate acceptance: "
        f"{overall_gate:.2f}%\n"
    )


# ============================================================
# 23. FINAL OUTPUT CHECK
# ============================================================

print("\n" + "=" * 78)
print("FILES CREATED")
print("=" * 78)

outputs = [
    png_path,
    pdf_path,
    report_path,
    duplicate_summary_path,
    duplicate_details_path,
    clean_data_path,
]


for p in outputs:

    print(
        f"{p.name:<55} "
        f"{p.exists()}"
    )


print("\nOutput folder:")
print(OUT_DIR)

print("\nDONE.")