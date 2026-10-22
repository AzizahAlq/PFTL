import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t

# ============================================================
# Experiment 3
# PFTL vs FedProto Convergence and Stability Analysis
#
# 9 clients
# 10 matched seeds
# 50 communication rounds
#
# IMPORTANT:
# FedProto logs may contain appended/repeated runs.
# For each (client, seed, round), the latest timestamped
# record is retained.
# ============================================================

ROOT = (
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "PFTL_Multi_Models"
)

PFTL_BASE = os.path.join(
    ROOT,
    "pftl_logs"
)

FEDPROTO_BASE = os.path.join(
    ROOT,
    "fedproto_logs"
)

OUT = os.path.join(
    ROOT,
    "convergence_comparison_exp3"
)

os.makedirs(
    OUT,
    exist_ok=True
)

# ============================================================
# Experiment configuration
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

EXPECTED_PER_CLIENT = (
    len(SEEDS) * N_ROUNDS
)

EXPECTED_TOTAL = (
    len(CLIENTS)
    * len(SEEDS)
    * N_ROUNDS
)


# ============================================================
# Helper: architecture name
# ============================================================

def architecture_name(folder):

    raw = folder.split("_", 1)[1]

    mapping = {
        "mlp": "MLP",
        "cnn": "1D-CNN",
        "lstm": "LSTM",
        "transformer": "Transformer",
    }

    return mapping.get(
        raw,
        raw
    )


# ============================================================
# Helper: check duplicate seed-round entries
# ============================================================

def duplicate_report(
    df,
    method,
    client
):

    duplicate_mask = df.duplicated(
        subset=[
            "seed",
            "round"
        ],
        keep=False
    )

    duplicate_rows = (
        duplicate_mask.sum()
    )

    duplicate_groups = (
        df.loc[
            duplicate_mask
        ]
        .groupby(
            [
                "seed",
                "round"
            ]
        )
        .size()
    )

    duplicate_groups = (
        duplicate_groups[
            duplicate_groups > 1
        ]
    )

    return (
        duplicate_rows,
        len(duplicate_groups)
    )


# ============================================================
# 1. Load PFTL
# ============================================================

print("\n")
print("=" * 70)
print("LOADING PFTL")
print("=" * 70)

pftl_all = []

for client, folder in CLIENTS.items():

    client_num = int(
        client[1:]
    )

    path = os.path.join(
        PFTL_BASE,
        folder,
        f"client{client_num}_metrics_log.csv"
    )

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"\nMissing PFTL file:\n{path}"
        )

    df = pd.read_csv(path)

    required = [
        "seed",
        "round",
        "stage",
        "macro_f1",
        "timestamp",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"\n{client} PFTL missing columns:"
            f"\n{missing}"
        )

    # --------------------------------------------------------
    # Restrict to intended experiment
    # --------------------------------------------------------

    df = df[
        df["seed"].isin(SEEDS)
    ].copy()

    df = df[
        df["round"].between(
            1,
            N_ROUNDS
        )
    ].copy()

    # GLOBAL = post-collaboration evaluation
    df = df[
        df["stage"] == "GLOBAL"
    ].copy()

    # --------------------------------------------------------
    # Parse timestamp
    # --------------------------------------------------------

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # Check PFTL duplicates too
    # --------------------------------------------------------

    dup_rows, dup_groups = (
        duplicate_report(
            df,
            "PFTL",
            client
        )
    )

    raw_n = len(df)

    # If any duplicate exists, keep latest timestamp
    df = (
        df
        .sort_values(
            [
                "seed",
                "round",
                "timestamp"
            ]
        )
        .drop_duplicates(
            subset=[
                "seed",
                "round"
            ],
            keep="last"
        )
        .copy()
    )

    clean_n = len(df)

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    df["client"] = client

    df["architecture"] = (
        architecture_name(folder)
    )

    df["method"] = "PFTL"

    df = df.rename(
        columns={
            "macro_f1":
            "round_macro_f1"
        }
    )

    pftl_all.append(
        df[
            [
                "seed",
                "round",
                "client",
                "architecture",
                "method",
                "round_macro_f1",
            ]
        ]
    )

    print(
        f"{client:>2} | "
        f"{architecture_name(folder):<11} | "
        f"raw={raw_n:>4} | "
        f"dup_rows={dup_rows:>4} | "
        f"dup_groups={dup_groups:>3} | "
        f"clean={clean_n:>4}"
    )


pftl = pd.concat(
    pftl_all,
    ignore_index=True
)


# ============================================================
# 2. Load FedProto
# ============================================================
#
# Use metrics_log rather than fedproto_curve because metrics_log
# contains timestamps.
#
# This allows us to distinguish appended reruns and keep the
# latest result for each (seed, round).
# ============================================================

print("\n")
print("=" * 70)
print("LOADING FEDPROTO")
print("=" * 70)

fedproto_all = []

fedproto_duplicate_summary = []

for client, folder in CLIENTS.items():

    client_num = int(
        client[1:]
    )

    path = os.path.join(
        FEDPROTO_BASE,
        folder,
        f"client{client_num}_fedproto_metrics_log.csv"
    )

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"\nMissing FedProto file:\n{path}"
        )

    df = pd.read_csv(path)

    required = [
        "seed",
        "round",
        "validation_macro_f1",
        "timestamp",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"\n{client} FedProto missing columns:"
            f"\n{missing}"
        )

    # --------------------------------------------------------
    # Restrict to intended seeds and rounds
    # --------------------------------------------------------

    df = df[
        df["seed"].isin(SEEDS)
    ].copy()

    df = df[
        df["round"].between(
            1,
            N_ROUNDS
        )
    ].copy()

    # --------------------------------------------------------
    # Parse timestamps
    # --------------------------------------------------------

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    if df["timestamp"].isna().any():

        print(
            f"WARNING: {client} contains "
            f"{df['timestamp'].isna().sum()} "
            "unparseable timestamps."
        )

    raw_n = len(df)

    # --------------------------------------------------------
    # Detect duplicates BEFORE cleaning
    # --------------------------------------------------------

    dup_rows, dup_groups = (
        duplicate_report(
            df,
            "FedProto",
            client
        )
    )

    fedproto_duplicate_summary.append(
        {
            "client": client,
            "architecture":
                architecture_name(folder),
            "raw_rows": raw_n,
            "duplicate_rows": dup_rows,
            "duplicate_seed_round_groups":
                dup_groups,
        }
    )

    # --------------------------------------------------------
    # Keep latest record for each seed-round
    # --------------------------------------------------------
    #
    # Example:
    # if seed 101, round 20 was run twice,
    # the row with the newest timestamp is retained.
    # --------------------------------------------------------

    df = (
        df
        .sort_values(
            [
                "seed",
                "round",
                "timestamp"
            ]
        )
        .drop_duplicates(
            subset=[
                "seed",
                "round"
            ],
            keep="last"
        )
        .copy()
    )

    clean_n = len(df)

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    df["client"] = client

    df["architecture"] = (
        architecture_name(folder)
    )

    df["method"] = "FedProto"

    df = df.rename(
        columns={
            "validation_macro_f1":
            "round_macro_f1"
        }
    )

    fedproto_all.append(
        df[
            [
                "seed",
                "round",
                "client",
                "architecture",
                "method",
                "round_macro_f1",
            ]
        ]
    )

    print(
        f"{client:>2} | "
        f"{architecture_name(folder):<11} | "
        f"raw={raw_n:>4} | "
        f"dup_rows={dup_rows:>4} | "
        f"dup_groups={dup_groups:>3} | "
        f"clean={clean_n:>4}"
    )


fedproto = pd.concat(
    fedproto_all,
    ignore_index=True
)


# ============================================================
# 3. Save FedProto duplicate report
# ============================================================

fedproto_duplicate_summary = (
    pd.DataFrame(
        fedproto_duplicate_summary
    )
)

fedproto_duplicate_summary.to_csv(
    os.path.join(
        OUT,
        "fedproto_duplicate_cleanup_summary.csv"
    ),
    index=False
)


# ============================================================
# 4. Coverage/completeness function
# ============================================================

def check_coverage(
    df,
    method
):

    coverage = (
        df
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

    bad = coverage[
        coverage["n_rounds"]
        != N_ROUNDS
    ]

    print("\n" + method)
    print("-" * 50)

    print(
        f"Expected total: "
        f"{EXPECTED_TOTAL}"
    )

    print(
        f"Observed total: "
        f"{len(df)}"
    )

    print(
        f"Unique clients: "
        f"{df['client'].nunique()}"
    )

    print(
        f"Unique seeds: "
        f"{df['seed'].nunique()}"
    )

    print(
        f"Unique rounds: "
        f"{df['round'].nunique()}"
    )

    if (
        len(df) == EXPECTED_TOTAL
        and bad.empty
    ):

        print(
            "STATUS: COMPLETE"
        )

        print(
            "All 9 clients × 10 seeds × "
            "50 rounds are present."
        )

    else:

        print(
            "STATUS: INCOMPLETE"
        )

        if not bad.empty:

            print(
                "\nIncomplete client-seed runs:"
            )

            print(
                bad.to_string(
                    index=False
                )
            )

    return coverage, bad


# ============================================================
# 5. Check cleaned data
# ============================================================

print("\n")
print("=" * 70)
print("CLEANED DATA CHECK")
print("=" * 70)

pftl_coverage, pftl_bad = (
    check_coverage(
        pftl,
        "PFTL"
    )
)

fedproto_coverage, fedproto_bad = (
    check_coverage(
        fedproto,
        "FedProto"
    )
)


# ============================================================
# 6. Strict validation
# ============================================================
#
# Stop the analysis if either method is incomplete.
# We do not want to create a misleading comparison figure.
# ============================================================

if (
    len(pftl) != EXPECTED_TOTAL
    or not pftl_bad.empty
):

    raise RuntimeError(
        "\nPFTL data are incomplete after cleaning. "
        "Analysis stopped."
    )


if (
    len(fedproto) != EXPECTED_TOTAL
    or not fedproto_bad.empty
):

    print("\n")
    print("=" * 70)
    print("FEDPROTO DATA ARE NOT COMPLETE")
    print("=" * 70)

    print(
        "\nThe script will stop here rather than "
        "produce an unfair convergence comparison."
    )

    print(
        "\nCheck the incomplete client-seed runs above."
    )

    raise RuntimeError(
        "FedProto does not contain exactly "
        "9 clients × 10 seeds × 50 rounds "
        "after duplicate removal."
    )


print("\n")
print("=" * 70)
print("DATA VALIDATION PASSED")
print("=" * 70)

print(
    "PFTL:     4500 / 4500"
)

print(
    "FedProto: 4500 / 4500"
)


# ============================================================
# 7. Combine methods
# ============================================================

all_data = pd.concat(
    [
        pftl,
        fedproto
    ],
    ignore_index=True
)

all_data = (
    all_data
    .sort_values(
        [
            "method",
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
# 8. Seed-level aggregation
# ============================================================
#
# Statistical unit = seed
#
# Step 1:
# Average the nine clients within each seed and round.
#
# Step 2:
# Calculate mean and CI across the 10 seed-level values.
#
# This avoids pseudo-replication.
# ============================================================

seed_round = (
    all_data
    .groupby(
        [
            "method",
            "seed",
            "round"
        ],
        as_index=False
    )[
        "round_macro_f1"
    ]
    .mean()
)

seed_round = seed_round.rename(
    columns={
        "round_macro_f1":
        "mean_client_macro_f1"
    }
)


# ============================================================
# 9. Mean + 95% CI by round
# ============================================================

summary = (
    seed_round
    .groupby(
        [
            "method",
            "round"
        ]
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

summary["se"] = (
    summary["std"]
    / np.sqrt(
        summary["count"]
    )
)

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
# 10. Late-round stability
# ============================================================
#
# Compare:
# rounds 41-45
# vs.
# rounds 46-50
#
# Difference is computed within each seed first.
# ============================================================

def stability_analysis(
    seed_round_df,
    method
):

    temp = seed_round_df[
        seed_round_df["method"]
        == method
    ].copy()

    previous = (
        temp[
            temp["round"]
            .between(
                41,
                45
            )
        ]
        .groupby("seed")[
            "mean_client_macro_f1"
        ]
        .mean()
    )

    final = (
        temp[
            temp["round"]
            .between(
                46,
                50
            )
        ]
        .groupby("seed")[
            "mean_client_macro_f1"
        ]
        .mean()
    )

    details = pd.concat(
        [
            previous.rename(
                "rounds_41_45"
            ),
            final.rename(
                "rounds_46_50"
            )
        ],
        axis=1
    ).dropna()

    details["delta"] = (
        details["rounds_46_50"]
        - details["rounds_41_45"]
    )

    n = len(details)

    previous_mean = (
        details[
            "rounds_41_45"
        ].mean()
    )

    final_mean = (
        details[
            "rounds_46_50"
        ].mean()
    )

    delta_mean = (
        details["delta"]
        .mean()
    )

    delta_sd = (
        details["delta"]
        .std(ddof=1)
    )

    delta_se = (
        delta_sd
        / np.sqrt(n)
    )

    tcrit = t.ppf(
        0.975,
        n - 1
    )

    ci_low = (
        delta_mean
        - tcrit * delta_se
    )

    ci_high = (
        delta_mean
        + tcrit * delta_se
    )

    return {
        "method":
            method,

        "n":
            n,

        "previous_mean":
            previous_mean,

        "final_mean":
            final_mean,

        "delta_mean":
            delta_mean,

        "delta_sd":
            delta_sd,

        "ci_low":
            ci_low,

        "ci_high":
            ci_high,

        "details":
            details,
    }


pftl_stability = (
    stability_analysis(
        seed_round,
        "PFTL"
    )
)

fedproto_stability = (
    stability_analysis(
        seed_round,
        "FedProto"
    )
)


# ============================================================
# 11. Final-round analysis
# ============================================================

def final_round_analysis(
    seed_round_df,
    method
):

    values = (
        seed_round_df[
            (
                seed_round_df["method"]
                == method
            )
            &
            (
                seed_round_df["round"]
                == N_ROUNDS
            )
        ]
        .set_index("seed")[
            "mean_client_macro_f1"
        ]
        .sort_index()
    )

    n = len(values)

    mean = values.mean()

    sd = values.std(
        ddof=1
    )

    se = (
        sd
        / np.sqrt(n)
    )

    tcrit = t.ppf(
        0.975,
        n - 1
    )

    ci_low = (
        mean
        - tcrit * se
    )

    ci_high = (
        mean
        + tcrit * se
    )

    return {
        "method": method,
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "values": values,
    }


pftl_final = (
    final_round_analysis(
        seed_round,
        "PFTL"
    )
)

fedproto_final = (
    final_round_analysis(
        seed_round,
        "FedProto"
    )
)


# ============================================================
# 12. Paired round-50 difference
# ============================================================

paired_final = pd.concat(
    [
        pftl_final[
            "values"
        ].rename("PFTL"),

        fedproto_final[
            "values"
        ].rename("FedProto")
    ],
    axis=1
).dropna()

paired_final[
    "PFTL_minus_FedProto"
] = (
    paired_final["PFTL"]
    - paired_final["FedProto"]
)

difference = (
    paired_final[
        "PFTL_minus_FedProto"
    ]
)

diff_n = len(difference)

diff_mean = (
    difference.mean()
)

diff_sd = (
    difference.std(
        ddof=1
    )
)

diff_se = (
    diff_sd
    / np.sqrt(diff_n)
)

diff_tcrit = t.ppf(
    0.975,
    diff_n - 1
)

diff_ci_low = (
    diff_mean
    - diff_tcrit * diff_se
)

diff_ci_high = (
    diff_mean
    + diff_tcrit * diff_se
)


# ============================================================
# 13. Print results
# ============================================================

print("\n")
print("=" * 70)
print("LATE-ROUND STABILITY")
print("=" * 70)

for result in [
    pftl_stability,
    fedproto_stability
]:

    print(
        f"\n{result['method']}"
    )

    print(
        "Rounds 41-45 mean: "
        f"{result['previous_mean']:.6f}"
    )

    print(
        "Rounds 46-50 mean: "
        f"{result['final_mean']:.6f}"
    )

    print(
        "Late-round change: "
        f"{result['delta_mean']:+.6f}"
    )

    print(
        "95% CI: "
        f"[{result['ci_low']:+.6f}, "
        f"{result['ci_high']:+.6f}]"
    )

    if (
        result["ci_low"]
        <= 0
        <= result["ci_high"]
    ):

        print(
            "CI includes zero: "
            "no evidence of systematic "
            "late-round change."
        )

    else:

        print(
            "CI excludes zero: "
            "systematic late-round change "
            "is still present."
        )


print("\n")
print("=" * 70)
print("ROUND 50")
print("=" * 70)

for result in [
    pftl_final,
    fedproto_final
]:

    print(
        f"\n{result['method']}"
    )

    print(
        "Mean Macro-F1: "
        f"{result['mean']:.6f}"
    )

    print(
        "SD: "
        f"{result['sd']:.6f}"
    )

    print(
        "95% CI: "
        f"[{result['ci_low']:.6f}, "
        f"{result['ci_high']:.6f}]"
    )


print("\n")
print("=" * 70)
print("ROUND-50 PAIRED DIFFERENCE")
print("=" * 70)

print(
    "PFTL - FedProto: "
    f"{diff_mean:+.6f}"
)

print(
    "95% CI: "
    f"[{diff_ci_low:+.6f}, "
    f"{diff_ci_high:+.6f}]"
)


# ============================================================
# 14. Save data
# ============================================================

pftl_coverage.to_csv(
    os.path.join(
        OUT,
        "pftl_coverage.csv"
    ),
    index=False
)

fedproto_coverage.to_csv(
    os.path.join(
        OUT,
        "fedproto_coverage_after_cleanup.csv"
    ),
    index=False
)

all_data.to_csv(
    os.path.join(
        OUT,
        "exp3_clean_pftl_fedproto_round_data.csv"
    ),
    index=False
)

seed_round.to_csv(
    os.path.join(
        OUT,
        "exp3_seed_round_macro_f1.csv"
    ),
    index=False
)

summary.to_csv(
    os.path.join(
        OUT,
        "exp3_convergence_summary.csv"
    ),
    index=False
)

pftl_stability[
    "details"
].to_csv(
    os.path.join(
        OUT,
        "exp3_pftl_late_stability.csv"
    )
)

fedproto_stability[
    "details"
].to_csv(
    os.path.join(
        OUT,
        "exp3_fedproto_late_stability.csv"
    )
)

paired_final.to_csv(
    os.path.join(
        OUT,
        "exp3_round50_paired_difference.csv"
    )
)


# ============================================================
# 15. Main manuscript figure
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        7.4,
        4.8
    )
)


# ------------------------------------------------------------
# PFTL
# ------------------------------------------------------------

p = (
    summary[
        summary["method"]
        == "PFTL"
    ]
    .sort_values("round")
)

pftl_line, = ax.plot(
    p["round"],
    p["mean"],
    linewidth=2.2,
    linestyle="-",
    label="PFTL"
)

pftl_color = (
    pftl_line.get_color()
)

ax.fill_between(
    p["round"],
    p["ci_lower"],
    p["ci_upper"],
    color=pftl_color,
    alpha=0.14
)


# ------------------------------------------------------------
# FedProto
# ------------------------------------------------------------

f = (
    summary[
        summary["method"]
        == "FedProto"
    ]
    .sort_values("round")
)

fedproto_line, = ax.plot(
    f["round"],
    f["mean"],
    linewidth=2.2,
    linestyle="--",
    label="FedProto"
)

fedproto_color = (
    fedproto_line.get_color()
)

ax.fill_between(
    f["round"],
    f["ci_lower"],
    f["ci_upper"],
    color=fedproto_color,
    alpha=0.14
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

ax.set_xlim(
    1,
    N_ROUNDS
)


# ------------------------------------------------------------
# Y-axis range
# ------------------------------------------------------------

all_lower = min(
    p["ci_lower"].min(),
    f["ci_lower"].min()
)

all_upper = max(
    p["ci_upper"].max(),
    f["ci_upper"].max()
)

y_min = max(
    0,
    all_lower - 0.02
)

y_max = min(
    1,
    all_upper + 0.02
)

ax.set_ylim(
    y_min,
    y_max
)


# ------------------------------------------------------------
# Styling
# ------------------------------------------------------------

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
    fontsize=10,
    loc="best"
)

# No title:
# manuscript caption will explain the figure.

plt.tight_layout()


# ============================================================
# 16. Save figure
# ============================================================

pdf_path = os.path.join(
    OUT,
    "exp3_pftl_vs_fedproto_convergence_clean.pdf"
)

png_path = os.path.join(
    OUT,
    "exp3_pftl_vs_fedproto_convergence_clean.png"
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
# 17. Save compact report
# ============================================================

report_path = os.path.join(
    OUT,
    "exp3_convergence_results_clean.txt"
)

with open(
    report_path,
    "w"
) as file:

    file.write(
        "Experiment 3\n"
    )

    file.write(
        "PFTL vs FedProto "
        "Convergence and Stability\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        "DATA\n"
    )

    file.write(
        f"PFTL observations: "
        f"{len(pftl)}\n"
    )

    file.write(
        f"FedProto observations: "
        f"{len(fedproto)}\n"
    )

    file.write(
        f"Clients: "
        f"{len(CLIENTS)}\n"
    )

    file.write(
        f"Seeds: "
        f"{len(SEEDS)}\n"
    )

    file.write(
        f"Rounds: "
        f"{N_ROUNDS}\n\n"
    )

    file.write(
        "PFTL LATE-ROUND STABILITY\n"
    )

    file.write(
        f"Rounds 41-45: "
        f"{pftl_stability['previous_mean']:.6f}\n"
    )

    file.write(
        f"Rounds 46-50: "
        f"{pftl_stability['final_mean']:.6f}\n"
    )

    file.write(
        f"Delta: "
        f"{pftl_stability['delta_mean']:+.6f}\n"
    )

    file.write(
        "95% CI: "
        f"[{pftl_stability['ci_low']:+.6f}, "
        f"{pftl_stability['ci_high']:+.6f}]\n\n"
    )

    file.write(
        "FEDPROTO LATE-ROUND STABILITY\n"
    )

    file.write(
        f"Rounds 41-45: "
        f"{fedproto_stability['previous_mean']:.6f}\n"
    )

    file.write(
        f"Rounds 46-50: "
        f"{fedproto_stability['final_mean']:.6f}\n"
    )

    file.write(
        f"Delta: "
        f"{fedproto_stability['delta_mean']:+.6f}\n"
    )

    file.write(
        "95% CI: "
        f"[{fedproto_stability['ci_low']:+.6f}, "
        f"{fedproto_stability['ci_high']:+.6f}]\n\n"
    )

    file.write(
        "ROUND 50\n"
    )

    file.write(
        f"PFTL: "
        f"{pftl_final['mean']:.6f} "
        f"+/- {pftl_final['sd']:.6f}\n"
    )

    file.write(
        "PFTL 95% CI: "
        f"[{pftl_final['ci_low']:.6f}, "
        f"{pftl_final['ci_high']:.6f}]\n"
    )

    file.write(
        f"FedProto: "
        f"{fedproto_final['mean']:.6f} "
        f"+/- {fedproto_final['sd']:.6f}\n"
    )

    file.write(
        "FedProto 95% CI: "
        f"[{fedproto_final['ci_low']:.6f}, "
        f"{fedproto_final['ci_high']:.6f}]\n\n"
    )

    file.write(
        "ROUND-50 PAIRED DIFFERENCE\n"
    )

    file.write(
        f"PFTL - FedProto: "
        f"{diff_mean:+.6f}\n"
    )

    file.write(
        "95% CI: "
        f"[{diff_ci_low:+.6f}, "
        f"{diff_ci_high:+.6f}]\n"
    )


# ============================================================
# 18. Final output
# ============================================================

print("\n")
print("=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

print(
    "\nOutput directory:"
)

print(OUT)

print(
    "\nMain manuscript PDF:"
)

print(pdf_path)

print(
    "\nPNG:"
)

print(png_path)

print(
    "\nNumerical report:"
)

print(report_path)

print(
    "\nFedProto duplicate-cleaning report:"
)

print(
    os.path.join(
        OUT,
        "fedproto_duplicate_cleanup_summary.csv"
    )
)