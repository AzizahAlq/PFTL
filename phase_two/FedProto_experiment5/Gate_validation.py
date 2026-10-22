#!/usr/bin/env python3.10

# ============================================================
# Experiment 5
# Gate Validation Analysis
#
# Analyses:
#   1. Final clean-test Macro-F1: Gate ON vs Gate OFF
#   2. Available rounds / duplicate-round checks
#   3. Mean validation Macro-F1 curves
#   4. Gate acceptance/rejection behavior
#   5. Gate-margin trajectories
#   6. Adaptive gamma_global trajectories
#   7. Relationship between gamma and final performance
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/Exp5"
)

CLEAN_DIR = (
    BASE_DIR
    / "pftl_logs"
    / "clean"
)

GATE_ON_DIR = (
    CLEAN_DIR
    / "gate_on"
    / "seed_123"
)

GATE_OFF_DIR = (
    CLEAN_DIR
    / "gate_off"
    / "seed_123"
)

EXPECTED_CLIENTS = 9
EXPECTED_ROUNDS = 50


# ============================================================
# Helper
# ============================================================

def client_number(client_id):
    """
    Sort client1, client2, ..., client9 numerically.
    """

    try:
        return int(
            str(client_id)
            .lower()
            .replace("client", "")
        )
    except Exception:
        return 999


# ============================================================
# Load final-test files
# ============================================================

def load_final_files(root_dir, condition_name):

    files = sorted(
        root_dir.glob(
            "**/*_pftl_final_metrics.csv"
        )
    )

    print(
        f"{condition_name}: "
        f"found {len(files)} final files"
    )

    rows = []

    for file in files:

        df = pd.read_csv(file)

        if len(df) == 0:
            print(
                f"WARNING: empty final file: {file}"
            )
            continue

        row = df.iloc[-1]

        rows.append(
            {
                "condition": condition_name,

                "client": str(
                    row["client_id"]
                ),

                "architecture": str(
                    row["architecture"]
                ),

                "seed": int(
                    row["seed"]
                ),

                "gate_enabled": int(
                    row["gate_enabled"]
                ),

                "test_macro_f1": float(
                    row["test_macro_f1"]
                ),

                "test_accuracy": float(
                    row["test_accuracy"]
                )
                if "test_accuracy" in row.index
                else np.nan,

                "file": str(file),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# Load curve files
# ============================================================

def load_curve_files(root_dir, condition_name):

    files = sorted(
        root_dir.glob(
            "**/*_local_vs_global_curve.csv"
        )
    )

    print(
        f"\n{condition_name}: "
        f"found {len(files)} curve files"
    )

    frames = []

    for file in files:

        print(f"  {file}")

        df = pd.read_csv(file)

        if len(df) == 0:

            print(
                f"WARNING: empty curve file: {file}"
            )

            continue

        # Standardize names
        if "client_id" not in df.columns:

            raise ValueError(
                f"client_id missing from {file}"
            )

        required = [
            "round",
            "local_macro_f1",
            "mixed_macro_f1",
            "delta_macro_f1",
            "gate_margin",
            "switch_on",
            "gamma_local",
            "gamma_global",
        ]

        missing = [
            col
            for col in required
            if col not in df.columns
        ]

        if missing:

            raise ValueError(
                f"Missing columns in {file}: "
                f"{missing}"
            )

        df["gate_condition"] = (
            condition_name
        )

        df["source_file"] = str(file)

        # Force numeric
        numeric_columns = [
            "round",
            "local_macro_f1",
            "mixed_macro_f1",
            "delta_macro_f1",
            "eps",
            "gate_margin",
            "switch_on",
            "gamma_local",
            "gamma_global",
        ]

        for col in numeric_columns:

            if col in df.columns:

                df[col] = pd.to_numeric(
                    df[col],
                    errors="coerce"
                )

        frames.append(df)

    if not frames:

        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True
    )


# ============================================================
# 1. FINAL CLEAN TEST PERFORMANCE
# ============================================================

final_on = load_final_files(
    GATE_ON_DIR,
    "Gate ON"
)

final_off = load_final_files(
    GATE_OFF_DIR,
    "Gate OFF"
)

final_df = pd.concat(
    [
        final_on,
        final_off,
    ],
    ignore_index=True
)


# Sort clients
final_df["client_number"] = (
    final_df["client"]
    .apply(client_number)
)

final_df = final_df.sort_values(
    [
        "client_number",
        "condition",
    ]
)


# ============================================================
# Pivot final performance
# ============================================================

final_pivot = (
    final_df
    .pivot_table(
        index=[
            "client",
            "architecture",
        ],
        columns="condition",
        values="test_macro_f1",
        aggfunc="last",
    )
)


if (
    "Gate ON" in final_pivot.columns
    and
    "Gate OFF" in final_pivot.columns
):

    final_pivot[
        "Difference_ON_minus_OFF"
    ] = (
        final_pivot["Gate ON"]
        - final_pivot["Gate OFF"]
    )


# Sort pivot by client number
pivot_reset = (
    final_pivot
    .reset_index()
)

pivot_reset["client_number"] = (
    pivot_reset["client"]
    .apply(client_number)
)

pivot_reset = (
    pivot_reset
    .sort_values("client_number")
    .drop(columns="client_number")
)

final_pivot = (
    pivot_reset
    .set_index(
        [
            "client",
            "architecture",
        ]
    )
)


print(
    "\n===== FINAL CLEAN TEST MACRO-F1 ====="
)

print(
    final_pivot.round(6)
)


# ============================================================
# Overall final performance
# ============================================================

overall_final = (
    final_df
    .groupby("condition")[
        "test_macro_f1"
    ]
    .agg(
        [
            "mean",
            "std",
            "min",
            "max",
        ]
    )
)

print(
    "\n===== OVERALL FINAL PERFORMANCE ====="
)

print(
    overall_final.round(6)
)


# ============================================================
# Gate effect
# ============================================================

if (
    "Gate ON" in final_pivot.columns
    and
    "Gate OFF" in final_pivot.columns
):

    on_mean = float(
        final_pivot[
            "Gate ON"
        ].mean()
    )

    off_mean = float(
        final_pivot[
            "Gate OFF"
        ].mean()
    )

    difference = (
        on_mean - off_mean
    )

    differences = (
        final_pivot[
            "Difference_ON_minus_OFF"
        ]
    )

    on_better = int(
        (differences > 0).sum()
    )

    off_better = int(
        (differences < 0).sum()
    )

    ties = int(
        (differences == 0).sum()
    )

    print(
        "\n===== GATE EFFECT ON FINAL TEST ====="
    )

    print(
        f"Gate ON mean Macro-F1  : "
        f"{on_mean:.6f}"
    )

    print(
        f"Gate OFF mean Macro-F1 : "
        f"{off_mean:.6f}"
    )

    print(
        f"ON - OFF difference    : "
        f"{difference:+.6f}"
    )

    print(
        f"Gate ON better clients : "
        f"{on_better}"
    )

    print(
        f"Gate OFF better clients: "
        f"{off_better}"
    )

    print(
        f"Ties                   : "
        f"{ties}"
    )


# ============================================================
# Save final table
# ============================================================

final_table_path = (
    CLEAN_DIR
    / "clean_final_gate_on_vs_off.csv"
)

final_pivot.to_csv(
    final_table_path
)


# ============================================================
# Plot final test performance
# ============================================================

plot_df = (
    final_pivot
    .reset_index()
)

plot_df["client_number"] = (
    plot_df["client"]
    .apply(client_number)
)

plot_df = (
    plot_df
    .sort_values("client_number")
)

x = np.arange(
    len(plot_df)
)

width = 0.36


plt.figure(
    figsize=(11, 6)
)

plt.bar(
    x - width / 2,
    plot_df["Gate ON"],
    width,
    label="Gate ON",
)

plt.bar(
    x + width / 2,
    plot_df["Gate OFF"],
    width,
    label="Gate OFF",
)

plt.xticks(
    x,
    plot_df["client"],
    rotation=45,
)

plt.xlabel(
    "Client"
)

plt.ylabel(
    "Final Clean-Test Macro-F1"
)

plt.title(
    "Final Clean-Test Performance: Gate ON vs Gate OFF"
)

plt.legend()

plt.tight_layout()


final_plot_path = (
    CLEAN_DIR
    / "clean_final_test_gate_on_vs_off.pdf"
)

plt.savefig(
    final_plot_path,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 2. LOAD ROUND-WISE CURVES
# ============================================================

curves_on = load_curve_files(
    GATE_ON_DIR,
    "Gate ON"
)

curves_off = load_curve_files(
    GATE_OFF_DIR,
    "Gate OFF"
)

curves = pd.concat(
    [
        curves_on,
        curves_off,
    ],
    ignore_index=True
)


# ============================================================
# Check rounds
# ============================================================

round_check = (
    curves
    .groupby(
        [
            "gate_condition",
            "client_id",
        ]
    )
    .agg(
        rows=("round", "size"),
        unique_rounds=("round", "nunique"),
        min_round=("round", "min"),
        max_round=("round", "max"),
    )
)


print(
    "\n===== AVAILABLE ROUNDS ====="
)

print(
    round_check["max_round"]
)


print(
    "\n===== ROUND INTEGRITY CHECK ====="
)

print(
    round_check
)


# ============================================================
# Warnings
# ============================================================

problems = (
    round_check[
        (
            round_check["unique_rounds"]
            != EXPECTED_ROUNDS
        )
        |
        (
            round_check["max_round"]
            != EXPECTED_ROUNDS
        )
        |
        (
            round_check["rows"]
            != EXPECTED_ROUNDS
        )
    ]
)

if len(problems) > 0:

    print(
        "\nWARNING:"
        "\nSome runs are incomplete or contain "
        "duplicate rounds."
    )

    print(problems)

else:

    print(
        "\nAll Gate ON/OFF clients have "
        f"exactly {EXPECTED_ROUNDS} unique rounds."
    )


# ============================================================
# 3. MEAN VALIDATION MACRO-F1 CURVES
# ============================================================

curve_summary = (
    curves
    .groupby(
        [
            "gate_condition",
            "round",
        ]
    )
    .agg(
        mean_local_macro_f1=(
            "local_macro_f1",
            "mean"
        ),
        mean_mixed_macro_f1=(
            "mixed_macro_f1",
            "mean"
        ),
        std_mixed_macro_f1=(
            "mixed_macro_f1",
            "std"
        ),
    )
    .reset_index()
)


plt.figure(
    figsize=(10, 6)
)

for condition in [
    "Gate ON",
    "Gate OFF",
]:

    temp = (
        curve_summary[
            curve_summary[
                "gate_condition"
            ]
            == condition
        ]
        .sort_values("round")
    )

    plt.plot(
        temp["round"],
        temp["mean_mixed_macro_f1"],
        label=condition,
    )


plt.xlabel(
    "Communication Round"
)

plt.ylabel(
    "Mean Validation Macro-F1"
)

plt.title(
    "Clean Validation Performance: Gate ON vs Gate OFF"
)

plt.legend()

plt.tight_layout()


curve_plot_path = (
    CLEAN_DIR
    / "clean_gate_on_vs_off_macro_f1.pdf"
)

plt.savefig(
    curve_plot_path,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 4. GATE ON STATISTICS
# ============================================================

gate_on_only = (
    curves[
        curves["gate_condition"]
        == "Gate ON"
    ]
    .copy()
)


gate_stats = (
    gate_on_only
    .groupby("client_id")
    .agg(
        rounds=(
            "round",
            "nunique"
        ),

        accepted=(
            "switch_on",
            "sum"
        ),

        mean_delta=(
            "delta_macro_f1",
            "mean"
        ),

        mean_margin=(
            "gate_margin",
            "mean"
        ),
    )
)


gate_stats["rejected"] = (
    gate_stats["rounds"]
    - gate_stats["accepted"]
)


gate_stats[
    "acceptance_rate"
] = (
    100.0
    * gate_stats["accepted"]
    / gate_stats["rounds"]
)


gate_stats[
    "rejection_rate"
] = (
    100.0
    * gate_stats["rejected"]
    / gate_stats["rounds"]
)


# Sort clients
gate_stats = (
    gate_stats
    .reset_index()
)

gate_stats["client_number"] = (
    gate_stats["client_id"]
    .apply(client_number)
)

gate_stats = (
    gate_stats
    .sort_values("client_number")
    .drop(columns="client_number")
    .set_index("client_id")
)


print(
    "\n===== CLEAN GATE STATISTICS ====="
)

print(
    gate_stats.round(4)
)


# ============================================================
# Overall gate behavior
# ============================================================

total_decisions = int(
    gate_stats["rounds"].sum()
)

total_accepted = int(
    gate_stats["accepted"].sum()
)

total_rejected = int(
    gate_stats["rejected"].sum()
)

overall_acceptance = (
    100.0
    * total_accepted
    / total_decisions
)

overall_rejection = (
    100.0
    * total_rejected
    / total_decisions
)


print(
    "\n===== OVERALL GATE BEHAVIOR ====="
)

print(
    f"Total decisions : "
    f"{total_decisions}"
)

print(
    f"Accepted        : "
    f"{total_accepted} "
    f"({overall_acceptance:.2f}%)"
)

print(
    f"Rejected        : "
    f"{total_rejected} "
    f"({overall_rejection:.2f}%)"
)


gate_summary_path = (
    CLEAN_DIR
    / "clean_gate_validation_summary.csv"
)

gate_stats.to_csv(
    gate_summary_path
)


# ============================================================
# 5. GATE MARGIN PLOT
# ============================================================

plt.figure(
    figsize=(11, 6)
)

for client_id, df_client in (
    gate_on_only
    .groupby("client_id")
):

    df_client = (
        df_client
        .sort_values("round")
    )

    plt.plot(
        df_client["round"],
        df_client["gate_margin"],
        label=client_id,
    )


plt.axhline(
    y=0.0,
    linestyle="--",
    linewidth=1,
    label="Gate threshold",
)

plt.xlabel(
    "Communication Round"
)

plt.ylabel(
    "Gate Margin"
)

plt.title(
    "Clean Gate Margin Across Clients"
)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
)

plt.tight_layout()


margin_plot_path = (
    CLEAN_DIR
    / "clean_gate_margin_all_clients.pdf"
)

plt.savefig(
    margin_plot_path,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 6. GAMMA_GLOBAL ANALYSIS - GATE ON
# ============================================================

gamma_on = (
    curves[
        curves["gate_condition"]
        == "Gate ON"
    ]
    .copy()
)


gamma_on = (
    gamma_on
    .sort_values(
        [
            "client_id",
            "round",
        ]
    )
)


gamma_on_summary = (
    gamma_on
    .groupby("client_id")
    .agg(
        first_logged_gamma=(
            "gamma_global",
            "first"
        ),

        final_gamma=(
            "gamma_global",
            "last"
        ),

        mean_gamma=(
            "gamma_global",
            "mean"
        ),

        min_gamma=(
            "gamma_global",
            "min"
        ),

        max_gamma=(
            "gamma_global",
            "max"
        ),

        mean_gate_margin=(
            "gate_margin",
            "mean"
        ),

        accepted=(
            "switch_on",
            "sum"
        ),

        rounds=(
            "round",
            "nunique"
        ),
    )
)


gamma_on_summary[
    "change_first_to_final"
] = (
    gamma_on_summary[
        "final_gamma"
    ]
    -
    gamma_on_summary[
        "first_logged_gamma"
    ]
)


gamma_on_summary[
    "acceptance_rate"
] = (
    100.0
    * gamma_on_summary["accepted"]
    / gamma_on_summary["rounds"]
)


gamma_on_summary[
    "reached_lower_bound"
] = (
    gamma_on_summary["min_gamma"]
    <= 0.100001
)


gamma_on_summary[
    "reached_upper_bound"
] = (
    gamma_on_summary["max_gamma"]
    >= 0.899999
)


gamma_on_summary = (
    gamma_on_summary
    .reset_index()
)

gamma_on_summary[
    "client_number"
] = (
    gamma_on_summary[
        "client_id"
    ]
    .apply(client_number)
)

gamma_on_summary = (
    gamma_on_summary
    .sort_values(
        "client_number"
    )
    .drop(
        columns="client_number"
    )
    .set_index(
        "client_id"
    )
)


print(
    "\n===== GAMMA_GLOBAL - GATE ON ====="
)

print(
    gamma_on_summary.round(4)
)


# ============================================================
# Save Gate ON gamma summary
# ============================================================

gamma_on_summary_path = (
    CLEAN_DIR
    / "clean_gate_on_gamma_summary.csv"
)

gamma_on_summary.to_csv(
    gamma_on_summary_path
)


# ============================================================
# Plot Gate ON gamma trajectories
# ============================================================

plt.figure(
    figsize=(11, 6)
)

for client_id, df_client in (
    gamma_on.groupby("client_id")
):

    df_client = (
        df_client
        .sort_values("round")
    )

    plt.plot(
        df_client["round"],
        df_client["gamma_global"],
        label=client_id,
    )


plt.axhline(
    y=0.50,
    linestyle="--",
    linewidth=1,
    label="Initial gamma = 0.50",
)

plt.axhline(
    y=0.10,
    linestyle=":",
    linewidth=1,
    label="Lower bound = 0.10",
)

plt.axhline(
    y=0.90,
    linestyle=":",
    linewidth=1,
    label="Upper bound = 0.90",
)

plt.xlabel(
    "Communication Round"
)

plt.ylabel(
    r"Global Mixing Coefficient ($\gamma_g$)"
)

plt.title(
    "Adaptive Global Mixing Coefficient - Clean Gate ON"
)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
)

plt.tight_layout()


gamma_on_plot_path = (
    CLEAN_DIR
    / "clean_gate_on_gamma_global.pdf"
)

plt.savefig(
    gamma_on_plot_path,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 7. GAMMA_GLOBAL ANALYSIS - GATE OFF
# ============================================================

gamma_off = (
    curves[
        curves["gate_condition"]
        == "Gate OFF"
    ]
    .copy()
)


gamma_off = (
    gamma_off
    .sort_values(
        [
            "client_id",
            "round",
        ]
    )
)


gamma_off_summary = (
    gamma_off
    .groupby("client_id")
    .agg(
        first_logged_gamma=(
            "gamma_global",
            "first"
        ),

        final_gamma=(
            "gamma_global",
            "last"
        ),

        mean_gamma=(
            "gamma_global",
            "mean"
        ),

        min_gamma=(
            "gamma_global",
            "min"
        ),

        max_gamma=(
            "gamma_global",
            "max"
        ),
    )
)


gamma_off_summary[
    "change_first_to_final"
] = (
    gamma_off_summary[
        "final_gamma"
    ]
    -
    gamma_off_summary[
        "first_logged_gamma"
    ]
)


gamma_off_summary = (
    gamma_off_summary
    .reset_index()
)

gamma_off_summary[
    "client_number"
] = (
    gamma_off_summary[
        "client_id"
    ]
    .apply(client_number)
)

gamma_off_summary = (
    gamma_off_summary
    .sort_values(
        "client_number"
    )
    .drop(
        columns="client_number"
    )
    .set_index(
        "client_id"
    )
)


print(
    "\n===== GAMMA_GLOBAL - GATE OFF ====="
)

print(
    gamma_off_summary.round(4)
)


gamma_off_summary_path = (
    CLEAN_DIR
    / "clean_gate_off_gamma_summary.csv"
)

gamma_off_summary.to_csv(
    gamma_off_summary_path
)


# ============================================================
# Plot Gate OFF gamma trajectories
# ============================================================

plt.figure(
    figsize=(11, 6)
)

for client_id, df_client in (
    gamma_off.groupby("client_id")
):

    df_client = (
        df_client
        .sort_values("round")
    )

    plt.plot(
        df_client["round"],
        df_client["gamma_global"],
        label=client_id,
    )


plt.axhline(
    y=0.50,
    linestyle="--",
    linewidth=1,
    label="Initial gamma = 0.50",
)

plt.xlabel(
    "Communication Round"
)

plt.ylabel(
    r"Global Mixing Coefficient ($\gamma_g$)"
)

plt.title(
    "Global Mixing Coefficient - Clean Gate OFF"
)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
)

plt.tight_layout()


gamma_off_plot_path = (
    CLEAN_DIR
    / "clean_gate_off_gamma_global.pdf"
)

plt.savefig(
    gamma_off_plot_path,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 8. GAMMA + FINAL PERFORMANCE TABLE
# ============================================================

gamma_performance = (
    gamma_on_summary
    .reset_index()
    .merge(
        final_pivot
        .reset_index()[
            [
                "client",
                "Gate ON",
                "Gate OFF",
                "Difference_ON_minus_OFF",
            ]
        ],
        left_on="client_id",
        right_on="client",
        how="left",
    )
)


gamma_performance = (
    gamma_performance
    .drop(
        columns=["client"],
        errors="ignore"
    )
)


gamma_performance[
    "client_number"
] = (
    gamma_performance[
        "client_id"
    ]
    .apply(client_number)
)


gamma_performance = (
    gamma_performance
    .sort_values(
        "client_number"
    )
    .drop(
        columns="client_number"
    )
)


print(
    "\n===== GAMMA VS FINAL PERFORMANCE ====="
)

columns_to_print = [
    "client_id",
    "first_logged_gamma",
    "final_gamma",
    "mean_gamma",
    "min_gamma",
    "max_gamma",
    "acceptance_rate",
    "Gate ON",
    "Gate OFF",
    "Difference_ON_minus_OFF",
]


print(
    gamma_performance[
        columns_to_print
    ].round(4).to_string(
        index=False
    )
)


gamma_performance_path = (
    CLEAN_DIR
    / "clean_gamma_vs_final_performance.csv"
)

gamma_performance.to_csv(
    gamma_performance_path,
    index=False
)


# ============================================================
# 9. IMPORTANT DIAGNOSTIC
# ============================================================

print(
    "\n===== GAMMA DIAGNOSTIC ====="
)


lower_bound_clients = (
    gamma_on_summary[
        gamma_on_summary[
            "reached_lower_bound"
        ]
    ]
    .index
    .tolist()
)


upper_bound_clients = (
    gamma_on_summary[
        gamma_on_summary[
            "reached_upper_bound"
        ]
    ]
    .index
    .tolist()
)


print(
    "Clients reaching gamma=0.10:",
    lower_bound_clients
    if lower_bound_clients
    else "None"
)


print(
    "Clients reaching gamma=0.90:",
    upper_bound_clients
    if upper_bound_clients
    else "None"
)


print(
    "\nClients with final gamma below 0.50:"
)

below_initial = (
    gamma_on_summary[
        gamma_on_summary[
            "final_gamma"
        ] < 0.50
    ][
        [
            "first_logged_gamma",
            "final_gamma",
            "mean_gamma",
            "min_gamma",
            "acceptance_rate",
        ]
    ]
)

print(
    below_initial.round(4)
)


print(
    "\nClients with final gamma above 0.50:"
)

above_initial = (
    gamma_on_summary[
        gamma_on_summary[
            "final_gamma"
        ] > 0.50
    ][
        [
            "first_logged_gamma",
            "final_gamma",
            "mean_gamma",
            "max_gamma",
            "acceptance_rate",
        ]
    ]
)

print(
    above_initial.round(4)
)


# ============================================================
# 10. Verify Gate OFF gamma is static
# ============================================================

print(
    "\n===== GATE OFF STATIC-GAMMA CHECK ====="
)


gate_off_static = True


for client_id, df_client in (
    gamma_off.groupby("client_id")
):

    unique_gamma = np.sort(
        df_client[
            "gamma_global"
        ]
        .dropna()
        .unique()
    )

    print(
        f"{client_id}: "
        f"unique gamma values = "
        f"{unique_gamma}"
    )

    if len(unique_gamma) > 1:

        gate_off_static = False


if gate_off_static:

    print(
        "\nGate OFF gamma is STATIC "
        "throughout the run."
    )

else:

    print(
        "\nGate OFF gamma is NOT static."
    )


# ============================================================
# Saved files
# ============================================================

print(
    "\n===== SAVED ====="
)

saved_files = [
    final_table_path,
    final_plot_path,
    curve_plot_path,
    margin_plot_path,
    gate_summary_path,
    gamma_on_summary_path,
    gamma_on_plot_path,
    gamma_off_summary_path,
    gamma_off_plot_path,
    gamma_performance_path,
]

for file in saved_files:

    print(file)