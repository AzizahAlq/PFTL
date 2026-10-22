import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t


# ============================================================
# EXPERIMENT 3
# PFTL Convergence and Stability Analysis
# ============================================================


# ============================================================
# 1. PATHS
# ============================================================

ROOT = (
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "PFTL_Multi_Models"
)

BASE = os.path.join(
    ROOT,
    "pftl_logs"
)

OUT = os.path.join(
    ROOT,
    "convergence_analysis_exp3"
)

# ------------------------------------------------------------
# Recreate output folder automatically if deleted
# ------------------------------------------------------------

os.makedirs(
    OUT,
    exist_ok=True
)

print("\n======================================")
print("PATH CHECK")
print("======================================")

print("\nInput folder:")
print(BASE)

print("\nOutput folder:")
print(OUT)

print(
    "\nInput folder exists:",
    os.path.isdir(BASE)
)

print(
    "Output folder exists:",
    os.path.isdir(OUT)
)

if not os.path.isdir(BASE):
    raise FileNotFoundError(
        f"PFTL log folder does not exist:\n{BASE}"
    )

if not os.path.isdir(OUT):
    raise RuntimeError(
        f"Could not create output folder:\n{OUT}"
    )


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

CLIENTS = {
    "C1": "client1_mlp",
    "C2": "client2_cnn",
    "C3": "client3_lstm",
    "C4": "client4_transformer",
    "C5": "client5_mlp",
    "C6": "client6_cnn",
    "C7": "client7_lstm",
    "C8": "client8_transformer",
    "C9": "client9_mlp",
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

EXPECTED = (
    len(CLIENTS)
    * len(SEEDS)
    * N_ROUNDS
)


# ============================================================
# 3. ARCHITECTURE NAME HELPER
# ============================================================

def architecture_name(folder):

    architecture = folder.split(
        "_",
        1
    )[1]

    mapping = {
        "mlp": "MLP",
        "cnn": "1D-CNN",
        "lstm": "LSTM",
        "transformer": "Transformer",
    }

    return mapping.get(
        architecture,
        architecture
    )


# ============================================================
# 4. LOAD PFTL LOGS
# ============================================================

all_data = []

print("\n======================================")
print("LOADING PFTL DATA")
print("======================================")

for client, folder in CLIENTS.items():

    client_num = int(
        client[1:]
    )

    path = os.path.join(
        BASE,
        folder,
        f"client{client_num}_metrics_log.csv"
    )

    print(
        f"\nChecking {client}:"
    )

    print(path)

    if not os.path.isfile(path):

        raise FileNotFoundError(
            f"\nMissing metrics file for {client}:\n"
            f"{path}"
        )

    df = pd.read_csv(path)

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = [
        "seed",
        "round",
        "stage",
        "macro_f1",
        "val_loss",
        "switch_on",
        "gamma_global",
        "delta_macro_f1_mixed_minus_local",
    ]

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{client} is missing columns: "
            f"{missing}"
        )

    # --------------------------------------------------------
    # Keep intended seeds
    # --------------------------------------------------------

    df = df[
        df["seed"].isin(SEEDS)
    ].copy()

    # --------------------------------------------------------
    # Keep rounds 1-50
    # --------------------------------------------------------

    df = df[
        df["round"].between(
            1,
            N_ROUNDS
        )
    ].copy()

    # --------------------------------------------------------
    # Keep GLOBAL stage
    # --------------------------------------------------------

    df = df[
        df["stage"] == "GLOBAL"
    ].copy()

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    df["client"] = client

    df["architecture"] = (
        architecture_name(folder)
    )

    all_data.append(
        df[
            [
                "seed",
                "round",
                "client",
                "architecture",
                "macro_f1",
                "val_loss",
                "switch_on",
                "gamma_global",
                "delta_macro_f1_mixed_minus_local",
            ]
        ]
    )

    print(
        f"{client} | "
        f"{architecture_name(folder)} | "
        f"{len(df)} GLOBAL observations"
    )


# ============================================================
# 5. COMBINE CLIENT DATA
# ============================================================

data = pd.concat(
    all_data,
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
# 6. DATA COMPLETENESS CHECK
# ============================================================

print("\n======================================")
print("DATA COMPLETENESS")
print("======================================")

print(
    "Expected observations:",
    EXPECTED
)

print(
    "Observed observations:",
    len(data)
)

print(
    "Seeds:",
    sorted(
        data["seed"].unique()
    )
)

print(
    "Rounds:",
    data["round"].min(),
    "-",
    data["round"].max()
)

print(
    "\nObservations by client:"
)

print(
    data
    .groupby("client")
    .size()
)


# ============================================================
# Check each client × seed
# ============================================================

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

incomplete = coverage[
    coverage["n_rounds"]
    != N_ROUNDS
]

if (
    len(data) != EXPECTED
    or not incomplete.empty
):

    print(
        "\nWARNING:"
        " Incomplete experiment data detected."
    )

    if not incomplete.empty:

        print(
            incomplete.to_string(
                index=False
            )
        )

    raise RuntimeError(
        "Experiment 3 data are incomplete. "
        "Analysis stopped."
    )

print(
    "\nDATA CHECK PASSED"
)

print(
    "9 clients × 10 seeds × "
    "50 rounds = 4500 observations."
)


# ============================================================
# 7. SEED-LEVEL ROUND PERFORMANCE
# ============================================================
#
# IMPORTANT:
#
# First average across the 9 clients WITHIN each seed.
#
# Therefore:
#
#     one seed = one independent observation
#
# Each round has 10 seed-level observations.
#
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
        "macro_f1"
    ]
    .mean()
)

seed_round = seed_round.rename(
    columns={
        "macro_f1":
        "mean_client_macro_f1"
    }
)


# ============================================================
# 8. ROUND-WISE MEAN AND 95% CI
# ============================================================

summary = (
    seed_round
    .groupby(
        "round"
    )[
        "mean_client_macro_f1"
    ]
    .agg(
        mean="mean",
        std="std",
        count="count"
    )
    .reset_index()
)


# ------------------------------------------------------------
# Standard error
# ------------------------------------------------------------

summary["se"] = (
    summary["std"]
    / np.sqrt(
        summary["count"]
    )
)


# ------------------------------------------------------------
# t critical value
# ------------------------------------------------------------

summary["t_critical"] = (
    summary["count"]
    .apply(
        lambda n:
        t.ppf(
            0.975,
            n - 1
        )
    )
)


# ------------------------------------------------------------
# 95% CI
# ------------------------------------------------------------

summary["ci_half"] = (
    summary["t_critical"]
    * summary["se"]
)

summary["ci_lower"] = (
    summary["mean"]
    - summary["ci_half"]
)

summary["ci_upper"] = (
    summary["mean"]
    + summary["ci_half"]
)


# ============================================================
# 9. LATE-ROUND STABILITY ANALYSIS
# ============================================================
#
# Compare:
#
# rounds 41-45
# versus
# rounds 46-50
#
# Paired by seed.
#
# This is calculated numerically.
#
# It is NOT shaded in the plot.
#
# ============================================================

previous_seed = (
    seed_round[
        seed_round["round"]
        .between(
            41,
            45
        )
    ]
    .groupby(
        "seed"
    )[
        "mean_client_macro_f1"
    ]
    .mean()
)

late_seed = (
    seed_round[
        seed_round["round"]
        .between(
            46,
            50
        )
    ]
    .groupby(
        "seed"
    )[
        "mean_client_macro_f1"
    ]
    .mean()
)


stability = pd.DataFrame(
    {
        "rounds_41_45":
        previous_seed,

        "rounds_46_50":
        late_seed,
    }
)


stability["delta"] = (
    stability["rounds_46_50"]
    - stability["rounds_41_45"]
)


mean_previous = (
    stability[
        "rounds_41_45"
    ]
    .mean()
)


mean_late = (
    stability[
        "rounds_46_50"
    ]
    .mean()
)


mean_delta = (
    stability[
        "delta"
    ]
    .mean()
)


sd_delta = (
    stability[
        "delta"
    ]
    .std(
        ddof=1
    )
)


n_stability = len(
    stability
)


se_delta = (
    sd_delta
    / np.sqrt(
        n_stability
    )
)


tcrit_delta = t.ppf(
    0.975,
    n_stability - 1
)


ci_low_delta = (
    mean_delta
    - tcrit_delta
    * se_delta
)


ci_high_delta = (
    mean_delta
    + tcrit_delta
    * se_delta
)


# ============================================================
# 10. FINAL-ROUND STATISTICS
# ============================================================

final_round_values = (
    seed_round[
        seed_round["round"]
        == N_ROUNDS
    ][
        "mean_client_macro_f1"
    ]
)


final_mean = (
    final_round_values
    .mean()
)


final_sd = (
    final_round_values
    .std(
        ddof=1
    )
)


final_n = len(
    final_round_values
)


final_se = (
    final_sd
    / np.sqrt(
        final_n
    )
)


final_tcrit = t.ppf(
    0.975,
    final_n - 1
)


final_ci_low = (
    final_mean
    - final_tcrit
    * final_se
)


final_ci_high = (
    final_mean
    + final_tcrit
    * final_se
)


# ============================================================
# 11. GATE ACCEPTANCE ANALYSIS
# ============================================================

gate_round = (
    data
    .groupby(
        "round"
    )[
        "switch_on"
    ]
    .agg(
        mean="mean",
        count="count"
    )
    .reset_index()
)


gate_round[
    "acceptance_rate_percent"
] = (
    gate_round["mean"]
    * 100
)


overall_gate_acceptance = (
    data[
        "switch_on"
    ]
    .mean()
    * 100
)


# ------------------------------------------------------------
# Gate acceptance by client
# ------------------------------------------------------------

gate_client = (
    data
    .groupby(
        [
            "client",
            "architecture"
        ]
    )[
        "switch_on"
    ]
    .mean()
    .reset_index()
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
# 12. PRINT RESULTS
# ============================================================

print("\n======================================")
print("LATE-ROUND STABILITY")
print("======================================")

print(
    f"Rounds 41-45 mean: "
    f"{mean_previous:.6f}"
)

print(
    f"Rounds 46-50 mean: "
    f"{mean_late:.6f}"
)

print(
    f"Late-round change: "
    f"{mean_delta:+.6f}"
)

print(
    "95% CI of late-round change: "
    f"[{ci_low_delta:+.6f}, "
    f"{ci_high_delta:+.6f}]"
)


if (
    ci_low_delta
    <= 0
    <= ci_high_delta
):

    print(
        "Interpretation: "
        "95% CI includes zero."
    )

    print(
        "No evidence of systematic "
        "late-round increase or decrease."
    )

else:

    print(
        "Interpretation: "
        "95% CI does not include zero."
    )


# ============================================================
# Final round
# ============================================================

print("\n======================================")
print("FINAL ROUND")
print("======================================")

print(
    f"Mean Macro-F1: "
    f"{final_mean:.6f}"
)

print(
    f"SD: "
    f"{final_sd:.6f}"
)

print(
    "95% CI: "
    f"[{final_ci_low:.6f}, "
    f"{final_ci_high:.6f}]"
)


# ============================================================
# Gate
# ============================================================

print("\n======================================")
print("GATE BEHAVIOR")
print("======================================")

print(
    "Overall gate acceptance rate: "
    f"{overall_gate_acceptance:.2f}%"
)

print(
    "\nGate acceptance by client:"
)

print(
    gate_client[
        [
            "client",
            "architecture",
            "acceptance_rate_percent",
        ]
    ]
    .to_string(
        index=False,
        float_format=lambda x:
        f"{x:.2f}"
    )
)


# ============================================================
# 13. SAVE NUMERICAL RESULTS
# ============================================================

data_path = os.path.join(
    OUT,
    "exp3_all_global_round_data.csv"
)

coverage_path = os.path.join(
    OUT,
    "exp3_data_coverage.csv"
)

seed_round_path = os.path.join(
    OUT,
    "exp3_seed_round_macro_f1.csv"
)

summary_csv_path = os.path.join(
    OUT,
    "exp3_convergence_summary.csv"
)

stability_path = os.path.join(
    OUT,
    "exp3_late_round_stability.csv"
)

gate_round_path = os.path.join(
    OUT,
    "exp3_gate_acceptance_by_round.csv"
)

gate_client_path = os.path.join(
    OUT,
    "exp3_gate_acceptance_by_client.csv"
)


data.to_csv(
    data_path,
    index=False
)

coverage.to_csv(
    coverage_path,
    index=False
)

seed_round.to_csv(
    seed_round_path,
    index=False
)

summary.to_csv(
    summary_csv_path,
    index=False
)

stability.to_csv(
    stability_path,
    index=True
)

gate_round.to_csv(
    gate_round_path,
    index=False
)

gate_client.to_csv(
    gate_client_path,
    index=False
)


# ============================================================
# 14. SAVE TEXT SUMMARY
# ============================================================

summary_txt = os.path.join(
    OUT,
    "exp3_convergence_results.txt"
)


with open(
    summary_txt,
    "w"
) as f:

    f.write(
        "Experiment 3: "
        "PFTL Convergence and Stability\n"
    )

    f.write(
        "=" * 60
        + "\n\n"
    )

    f.write(
        f"Clients: "
        f"{len(CLIENTS)}\n"
    )

    f.write(
        f"Seeds: "
        f"{len(SEEDS)}\n"
    )

    f.write(
        f"Rounds: "
        f"{N_ROUNDS}\n"
    )

    f.write(
        f"GLOBAL observations: "
        f"{len(data)}\n\n"
    )

    f.write(
        "Late-round stability\n"
    )

    f.write(
        f"Rounds 41-45 mean: "
        f"{mean_previous:.6f}\n"
    )

    f.write(
        f"Rounds 46-50 mean: "
        f"{mean_late:.6f}\n"
    )

    f.write(
        f"Late-round change: "
        f"{mean_delta:+.6f}\n"
    )

    f.write(
        "95% CI: "
        f"[{ci_low_delta:+.6f}, "
        f"{ci_high_delta:+.6f}]\n\n"
    )

    f.write(
        "Final round\n"
    )

    f.write(
        f"Mean Macro-F1: "
        f"{final_mean:.6f}\n"
    )

    f.write(
        f"SD: "
        f"{final_sd:.6f}\n"
    )

    f.write(
        "95% CI: "
        f"[{final_ci_low:.6f}, "
        f"{final_ci_high:.6f}]\n\n"
    )

    f.write(
        "Gate behavior\n"
    )

    f.write(
        "Overall acceptance rate: "
        f"{overall_gate_acceptance:.2f}%\n"
    )


# ============================================================
# 15. MAIN MANUSCRIPT FIGURE
# ============================================================
#
# Keep:
#
#   Mean Macro-F1 line
#   95% CI shading
#
# Remove:
#
#   Late-round stability-region rectangle
#
# There is NO axvspan() in this code.
#
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        7.2,
        4.6
    )
)


# ------------------------------------------------------------
# Mean Macro-F1 line
# ------------------------------------------------------------

line, = ax.plot(
    summary["round"],
    summary["mean"],
    linewidth=2.2,
    label="Mean Macro-F1"
)


# ------------------------------------------------------------
# Use same color for CI
# ------------------------------------------------------------

line_color = (
    line.get_color()
)


# ------------------------------------------------------------
# 95% confidence interval
# ------------------------------------------------------------

ax.fill_between(
    summary["round"],
    summary["ci_lower"],
    summary["ci_upper"],
    color=line_color,
    alpha=0.20,
    label="95% CI"
)


# ------------------------------------------------------------
# Axis labels
# ------------------------------------------------------------

ax.set_xlabel(
    "Communication Round",
    fontsize=11
)

ax.set_ylabel(
    "Macro-F1",
    fontsize=11
)


# ------------------------------------------------------------
# X-axis
# ------------------------------------------------------------

ax.set_xlim(
    1,
    N_ROUNDS
)

ax.set_xticks(
    [
        1,
        10,
        20,
        30,
        40,
        50
    ]
)


# ------------------------------------------------------------
# Y-axis
# ------------------------------------------------------------

y_min = max(
    0,
    summary[
        "ci_lower"
    ].min()
    - 0.02
)

y_max = min(
    1,
    summary[
        "ci_upper"
    ].max()
    + 0.02
)

ax.set_ylim(
    y_min,
    y_max
)


# ------------------------------------------------------------
# Tick formatting
# ------------------------------------------------------------

ax.tick_params(
    axis="both",
    labelsize=10
)


# ------------------------------------------------------------
# Grid
# ------------------------------------------------------------

ax.grid(
    alpha=0.25,
    linestyle="--",
    linewidth=0.6
)


# ------------------------------------------------------------
# Legend
# ------------------------------------------------------------

ax.legend(
    frameon=False,
    fontsize=9,
    loc="upper left"
)


# ------------------------------------------------------------
# No title
# ------------------------------------------------------------

plt.tight_layout()


# ============================================================
# 16. SAVE FIGURE
# ============================================================

pdf_path = os.path.join(
    OUT,
    "exp3_pftl_convergence.pdf"
)

png_path = os.path.join(
    OUT,
    "exp3_pftl_convergence.png"
)


plt.savefig(
    pdf_path,
    bbox_inches="tight"
)

plt.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 17. VERIFY FILES
# ============================================================

print("\n======================================")
print("OUTPUT FILE CHECK")
print("======================================")

files_to_check = [
    pdf_path,
    png_path,
    summary_txt,
    summary_csv_path,
    stability_path,
]

for file_path in files_to_check:

    print(
        os.path.basename(file_path),
        "->",
        os.path.isfile(file_path)
    )


# ============================================================
# 18. FINISH
# ============================================================

print("\n======================================")
print("ANALYSIS COMPLETE")
print("======================================")

print("\nOutput folder:")
print(OUT)

print("\nManuscript figure:")
print(png_path)
print(pdf_path)

print("\nNumerical summary:")
print(summary_txt)

print(
    "\nFigure contains:"
)

print(
    "  ✓ Mean Macro-F1"
)

print(
    "  ✓ 95% CI"
)

print(
    "  ✓ NO late-round stability rectangle"
)