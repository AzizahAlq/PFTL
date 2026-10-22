#!/usr/bin/env python3.10

# ============================================================
# Experiment 5 - Complete Robustness Analysis
#
# Conditions:
#
#   Clean:
#       Gate ON
#       Gate OFF
#
#   Attack 1/9:
#       Gate ON
#       Gate OFF
#
#   Attack 2/9:
#       Gate ON
#       Gate OFF
#
#   Attack 3/9:
#       Gate ON
#       Gate OFF
#
# Attack fractions:
#
#   1/9 = 11.11%
#   2/9 = 22.22%
#   3/9 = 33.33%
#
# Main analyses:
#
#   1. Overall condition summary
#   2. Client-by-client results
#   3. Malicious vs benign clients
#   4. Clean vs attack for benign clients
#   5. Attack Gate ON vs Gate OFF for benign clients
#   6. Performance degradation with attack intensity
#   7. Gate protection advantage
#   8. Per-seed summaries
#
# IMPORTANT:
#
# Client-level comparisons within one seed are descriptive.
# They must NOT be treated as independent experimental seeds.
#
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/Exp5"
)

LOG_ROOT = (
    BASE_DIR
    / "pftl_logs"
)

OUTPUT_DIR = (
    BASE_DIR
    / "comparison_results"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Experiment conditions
# ============================================================

CONDITIONS = {

    # --------------------------------------------------------
    # Clean
    # --------------------------------------------------------

    "clean_gate_on": {
        "attack_condition": "clean",
        "gate": "gate_on",
        "attack_level": 0,
        "attack_fraction_expected": 0.0,
    },

    "clean_gate_off": {
        "attack_condition": "clean",
        "gate": "gate_off",
        "attack_level": 0,
        "attack_fraction_expected": 0.0,
    },

    # --------------------------------------------------------
    # 1 / 9 malicious
    # --------------------------------------------------------

    "attack_1of9_gate_on": {
        "attack_condition": "attack_1of9",
        "gate": "gate_on",
        "attack_level": 1,
        "attack_fraction_expected": 1 / 9,
    },

    "attack_1of9_gate_off": {
        "attack_condition": "attack_1of9",
        "gate": "gate_off",
        "attack_level": 1,
        "attack_fraction_expected": 1 / 9,
    },

    # --------------------------------------------------------
    # 2 / 9 malicious
    # --------------------------------------------------------

    "attack_2of9_gate_on": {
        "attack_condition": "attack_2of9",
        "gate": "gate_on",
        "attack_level": 2,
        "attack_fraction_expected": 2 / 9,
    },

    "attack_2of9_gate_off": {
        "attack_condition": "attack_2of9",
        "gate": "gate_off",
        "attack_level": 2,
        "attack_fraction_expected": 2 / 9,
    },

    # --------------------------------------------------------
    # 3 / 9 malicious
    # --------------------------------------------------------

    "attack_3of9_gate_on": {
        "attack_condition": "attack_3of9",
        "gate": "gate_on",
        "attack_level": 3,
        "attack_fraction_expected": 3 / 9,
    },

    "attack_3of9_gate_off": {
        "attack_condition": "attack_3of9",
        "gate": "gate_off",
        "attack_level": 3,
        "attack_fraction_expected": 3 / 9,
    },
}


# ============================================================
# Primary robustness metrics
# ============================================================

ROBUSTNESS_METRICS = [
    "test_accuracy",
    "test_macro_f1",
]


# ============================================================
# Utility
# ============================================================

def client_number(client_name):

    try:

        return int(
            str(client_name)
            .lower()
            .replace("client", "")
        )

    except Exception:

        return 999999


# ============================================================
# Load one condition
# ============================================================

def load_condition(
    condition_name,
    cfg,
):

    attack_condition = (
        cfg["attack_condition"]
    )

    gate = (
        cfg["gate"]
    )

    condition_dir = (
        LOG_ROOT
        / attack_condition
        / gate
    )

    print("\n" + "=" * 90)

    print(
        f"Loading: {condition_name}"
    )

    print(
        f"Path: {condition_dir}"
    )

    print("=" * 90)

    # --------------------------------------------------------
    # Allow unfinished conditions
    # --------------------------------------------------------

    if not condition_dir.exists():

        print(
            "NOT FOUND - skipping for now."
        )

        return pd.DataFrame()

    rows = []

    seed_dirs = sorted(
        condition_dir.glob(
            "seed_*"
        )
    )

    if not seed_dirs:

        print(
            "No seeds found - skipping."
        )

        return pd.DataFrame()

    # --------------------------------------------------------
    # Seeds
    # --------------------------------------------------------

    for seed_dir in seed_dirs:

        try:

            seed = int(
                seed_dir.name.replace(
                    "seed_",
                    ""
                )
            )

        except ValueError:

            continue

        # ----------------------------------------------------
        # Client directories
        # ----------------------------------------------------

        client_dirs = [

            p
            for p in seed_dir.iterdir()

            if (
                p.is_dir()
                and p.name.startswith(
                    "client"
                )
            )
        ]

        client_dirs = sorted(
            client_dirs,
            key=lambda p:
                client_number(
                    p.name.split("_")[0]
                ),
        )

        # ----------------------------------------------------
        # Clients
        # ----------------------------------------------------

        for client_dir in client_dirs:

            parts = (
                client_dir.name
                .split("_", 1)
            )

            client_id = (
                parts[0]
            )

            architecture = (
                parts[1]
                if len(parts) > 1
                else "unknown"
            )

            metric_files = list(
                client_dir.glob(
                    "*_pftl_final_metrics.csv"
                )
            )

            if not metric_files:

                print(
                    "Missing metrics: "
                    f"{seed_dir.name}/"
                    f"{client_dir.name}"
                )

                continue

            metric_file = (
                metric_files[0]
            )

            try:

                df = pd.read_csv(
                    metric_file
                )

            except Exception as e:

                print(
                    f"Error reading "
                    f"{metric_file}: {e}"
                )

                continue

            if df.empty:

                continue

            # Last row = final result
            result = (
                df.iloc[-1]
                .to_dict()
            )

            # ------------------------------------------------
            # Add experiment metadata
            # ------------------------------------------------

            result[
                "condition"
            ] = condition_name

            result[
                "attack_condition"
            ] = attack_condition

            result[
                "gate"
            ] = gate

            result[
                "attack_level"
            ] = cfg[
                "attack_level"
            ]

            result[
                "attack_fraction_expected"
            ] = cfg[
                "attack_fraction_expected"
            ]

            result[
                "seed"
            ] = seed

            result[
                "client"
            ] = client_id

            result[
                "architecture"
            ] = architecture

            result[
                "source_file"
            ] = str(
                metric_file
            )

            rows.append(
                result
            )

    result_df = pd.DataFrame(
        rows
    )

    print(
        f"Loaded {len(result_df)} "
        "client-level results."
    )

    return result_df


# ============================================================
# Load all available conditions
# ============================================================

all_results = []

for condition_name, cfg in CONDITIONS.items():

    df = load_condition(
        condition_name,
        cfg,
    )

    if not df.empty:

        all_results.append(
            df
        )


if not all_results:

    raise RuntimeError(
        "No experiment results found."
    )


combined = pd.concat(
    all_results,
    ignore_index=True,
)


# ============================================================
# Convert numeric columns
# ============================================================

NUMERIC_COLUMNS = [

    "is_malicious",

    "attack_fraction",

    "label_flip_rate",

    "flipped_training_samples",

    "total_training_samples",

    "gate_enabled",

    "rounds",

    "epochs_per_round",

    "batch_size",

    "learning_rate",

    "private_adapter_dim",

    "shared_dim",

    "num_classes",

    "total_parameters",

    "total_pftl_time_sec",

    "total_local_training_time_sec",

    "total_round_time_sec",

    "total_bytes_sent",

    "test_accuracy",

    "test_macro_precision",

    "test_macro_recall",

    "test_macro_f1",

    "test_weighted_precision",

    "test_weighted_recall",

    "test_weighted_f1",
]


for column in NUMERIC_COLUMNS:

    if column in combined.columns:

        combined[column] = (
            pd.to_numeric(
                combined[column],
                errors="coerce",
            )
        )


# ============================================================
# Determine client role
# ============================================================

def determine_role(row):

    if (
        row["attack_condition"]
        == "clean"
    ):

        return "clean"

    try:

        malicious = int(
            float(
                row.get(
                    "is_malicious",
                    0,
                )
            )
        )

    except Exception:

        malicious = 0

    if malicious == 1:

        return "malicious"

    return "benign"


combined[
    "client_role"
] = combined.apply(
    determine_role,
    axis=1,
)


# ============================================================
# Save raw combined data
# ============================================================

combined_file = (
    OUTPUT_DIR
    / "all_conditions_combined.csv"
)


combined.to_csv(
    combined_file,
    index=False,
)


# ============================================================
# Verify attack configuration
# ============================================================

print("\n" + "=" * 90)
print("ATTACK CONFIGURATION CHECK")
print("=" * 90)


configuration_rows = []


for condition in combined[
    "condition"
].unique():

    condition_df = combined[
        combined["condition"]
        == condition
    ]

    attack_level = int(
        condition_df[
            "attack_level"
        ].iloc[0]
    )

    malicious_count = int(
        (
            condition_df[
                "client_role"
            ]
            == "malicious"
        ).sum()
    )

    # Number may include multiple seeds,
    # so calculate per seed separately below.

    for seed, seed_df in (
        condition_df.groupby(
            "seed"
        )
    ):

        malicious_clients = (
            seed_df.loc[
                seed_df[
                    "client_role"
                ]
                == "malicious",
                "client"
            ]
            .tolist()
        )

        malicious_clients = sorted(
            malicious_clients,
            key=client_number,
        )

        configuration_rows.append({

            "condition":
                condition,

            "seed":
                seed,

            "expected_malicious_clients":
                attack_level,

            "detected_malicious_clients":
                len(
                    malicious_clients
                ),

            "malicious_clients":
                ",".join(
                    malicious_clients
                ),

            "n_clients":
                len(
                    seed_df
                ),
        })


configuration_df = pd.DataFrame(
    configuration_rows
)


print(
    configuration_df
    .to_string(
        index=False
    )
)


configuration_df.to_csv(

    OUTPUT_DIR
    / "attack_configuration_check.csv",

    index=False,
)


# ============================================================
# Overall condition summary
# ============================================================

print("\n" + "=" * 90)
print("OVERALL CONDITION SUMMARY")
print("=" * 90)


overall_rows = []


for condition, condition_df in (
    combined.groupby(
        "condition"
    )
):

    for metric in ROBUSTNESS_METRICS:

        values = (
            condition_df[
                metric
            ]
            .dropna()
        )

        if values.empty:

            continue

        overall_rows.append({

            "condition":
                condition,

            "metric":
                metric,

            "n":
                len(values),

            "mean":
                values.mean(),

            "std":
                (
                    values.std(ddof=1)
                    if len(values) > 1
                    else np.nan
                ),

            "median":
                values.median(),

            "min":
                values.min(),

            "max":
                values.max(),
        })


overall_df = pd.DataFrame(
    overall_rows
)


print(
    overall_df
    .round(6)
    .to_string(
        index=False
    )
)


overall_df.to_csv(

    OUTPUT_DIR
    / "overall_condition_summary.csv",

    index=False,
)


# ============================================================
# Client-by-client table
# ============================================================

print("\n" + "=" * 90)
print("CLIENT-BY-CLIENT RESULTS")
print("=" * 90)


CONDITION_ORDER = [

    "clean_gate_on",
    "clean_gate_off",

    "attack_1of9_gate_on",
    "attack_1of9_gate_off",

    "attack_2of9_gate_on",
    "attack_2of9_gate_off",

    "attack_3of9_gate_on",
    "attack_3of9_gate_off",
]


for metric in ROBUSTNESS_METRICS:

    table = combined.pivot_table(

        index=[
            "client",
            "architecture",
        ],

        columns=
            "condition",

        values=
            metric,

        aggfunc=
            "mean",
    )


    table = (
        table
        .reset_index()
    )


    table[
        "_client_number"
    ] = table[
        "client"
    ].apply(
        client_number
    )


    table = (
        table
        .sort_values(
            "_client_number"
        )
        .drop(
            columns=[
                "_client_number"
            ]
        )
    )


    existing = [

        c
        for c in CONDITION_ORDER

        if c in table.columns
    ]


    table = table[

        [
            "client",
            "architecture",
        ]
        +
        existing
    ]


    print(
        f"\n{metric.upper()}"
    )

    print(
        "-" * 90
    )


    print(
        table
        .round(6)
        .to_string(
            index=False
        )
    )


    table.to_csv(

        OUTPUT_DIR
        / f"per_client_{metric}.csv",

        index=False,
    )


# ============================================================
# Malicious vs benign summary
# ============================================================

print("\n" + "=" * 90)
print("MALICIOUS VS BENIGN CLIENTS")
print("=" * 90)


role_rows = []


attack_data = combined[
    combined[
        "attack_level"
    ] > 0
]


for (
    condition,
    role,
), group in attack_data.groupby(
    [
        "condition",
        "client_role",
    ]
):

    for metric in ROBUSTNESS_METRICS:

        values = (
            group[
                metric
            ]
            .dropna()
        )

        if values.empty:

            continue

        role_rows.append({

            "condition":
                condition,

            "role":
                role,

            "metric":
                metric,

            "n":
                len(values),

            "mean":
                values.mean(),

            "std":
                (
                    values.std(ddof=1)
                    if len(values) > 1
                    else np.nan
                ),

            "min":
                values.min(),

            "max":
                values.max(),
        })


role_df = pd.DataFrame(
    role_rows
)


print(
    role_df
    .round(6)
    .to_string(
        index=False
    )
)


role_df.to_csv(

    OUTPUT_DIR
    / "malicious_vs_benign_summary.csv",

    index=False,
)


# ============================================================
# Direct Gate Robustness Analysis
#
# For every attack level:
#
#   Attack Gate ON
#       vs
#   Attack Gate OFF
#
# BENIGN CLIENTS ONLY
#
# ============================================================

print("\n" + "=" * 90)
print("DIRECT GATE ROBUSTNESS")
print("GATE ON VS GATE OFF - BENIGN CLIENTS ONLY")
print("=" * 90)


gate_summary_rows = []


ATTACK_LEVELS = [
    1,
    2,
    3,
]


for attack_level in ATTACK_LEVELS:

    attack_name = (
        f"attack_{attack_level}of9"
    )

    gate_on_condition = (
        f"{attack_name}_gate_on"
    )

    gate_off_condition = (
        f"{attack_name}_gate_off"
    )


    # --------------------------------------------------------
    # Gate ON benign
    # --------------------------------------------------------

    gate_on = combined[

        (
            combined[
                "condition"
            ]
            == gate_on_condition
        )

        &

        (
            combined[
                "client_role"
            ]
            == "benign"
        )

    ].copy()


    # --------------------------------------------------------
    # Gate OFF benign
    # --------------------------------------------------------

    gate_off = combined[

        (
            combined[
                "condition"
            ]
            == gate_off_condition
        )

        &

        (
            combined[
                "client_role"
            ]
            == "benign"
        )

    ].copy()


    if (
        gate_on.empty
        or gate_off.empty
    ):

        print(
            f"\n{attack_name}: "
            "Gate ON/OFF pair incomplete - skipping."
        )

        continue


    print("\n" + "=" * 70)

    print(
        f"{attack_name.upper()}"
    )

    print("=" * 70)


    for metric in ROBUSTNESS_METRICS:

        merged = pd.merge(

            gate_on[
                [
                    "seed",
                    "client",
                    "architecture",
                    metric,
                ]
            ],

            gate_off[
                [
                    "seed",
                    "client",
                    "architecture",
                    metric,
                ]
            ],

            on=[
                "seed",
                "client",
                "architecture",
            ],

            suffixes=(
                "_gate_on",
                "_gate_off",
            ),
        )


        if merged.empty:

            continue


        on_col = (
            f"{metric}_gate_on"
        )

        off_col = (
            f"{metric}_gate_off"
        )


        # Positive = Gate ON better
        merged[
            "gate_on_advantage"
        ] = (

            merged[
                on_col
            ]

            -

            merged[
                off_col
            ]
        )


        merged[
            "relative_gate_on_advantage_percent"
        ] = np.where(

            merged[
                off_col
            ] != 0,

            (
                merged[
                    "gate_on_advantage"
                ]

                /

                merged[
                    off_col
                ]

                * 100
            ),

            np.nan,
        )


        # ----------------------------------------------------
        # Sort clients
        # ----------------------------------------------------

        merged[
            "_client_number"
        ] = merged[
            "client"
        ].apply(
            client_number
        )


        merged = (
            merged
            .sort_values(
                [
                    "seed",
                    "_client_number",
                ]
            )
            .drop(
                columns=[
                    "_client_number"
                ]
            )
        )


        print(
            f"\n{metric.upper()}"
        )

        print(
            "-" * 70
        )


        print(
            merged[
                [
                    "seed",
                    "client",
                    "architecture",
                    on_col,
                    off_col,
                    "gate_on_advantage",
                    "relative_gate_on_advantage_percent",
                ]
            ]
            .round(6)
            .to_string(
                index=False
            )
        )


        # ----------------------------------------------------
        # Aggregate
        # ----------------------------------------------------

        mean_on = (
            merged[
                on_col
            ].mean()
        )

        mean_off = (
            merged[
                off_col
            ].mean()
        )

        advantage = (
            mean_on
            -
            mean_off
        )


        if mean_off != 0:

            relative_advantage = (
                advantage
                /
                mean_off
                *
                100
            )

        else:

            relative_advantage = np.nan


        on_better = int(
            (
                merged[
                    "gate_on_advantage"
                ] > 0
            ).sum()
        )


        off_better = int(
            (
                merged[
                    "gate_on_advantage"
                ] < 0
            ).sum()
        )


        equal = int(
            (
                merged[
                    "gate_on_advantage"
                ] == 0
            ).sum()
        )


        print()

        print(
            f"Mean Gate ON  = "
            f"{mean_on:.6f}"
        )

        print(
            f"Mean Gate OFF = "
            f"{mean_off:.6f}"
        )

        print(
            f"Gate advantage = "
            f"{advantage:+.6f}"
        )

        print(
            f"Relative advantage = "
            f"{relative_advantage:+.2f}%"
        )

        print(
            f"Gate ON better = "
            f"{on_better}"
        )

        print(
            f"Gate OFF better = "
            f"{off_better}"
        )


        # ----------------------------------------------------
        # Save detailed comparison
        # ----------------------------------------------------

        merged.to_csv(

            OUTPUT_DIR
            /
            (
                f"{attack_name}_"
                f"gate_on_vs_off_"
                f"benign_{metric}.csv"
            ),

            index=False,
        )


        gate_summary_rows.append({

            "attack_condition":
                attack_name,

            "malicious_clients":
                attack_level,

            "attack_fraction":
                attack_level / 9,

            "attack_percent":
                attack_level / 9 * 100,

            "metric":
                metric,

            "n_benign_pairs":
                len(merged),

            "gate_on_mean":
                mean_on,

            "gate_off_mean":
                mean_off,

            "gate_on_advantage":
                advantage,

            "relative_gate_on_advantage_percent":
                relative_advantage,

            "gate_on_better_pairs":
                on_better,

            "gate_off_better_pairs":
                off_better,

            "equal_pairs":
                equal,
        })


gate_summary_df = pd.DataFrame(
    gate_summary_rows
)


gate_summary_df.to_csv(

    OUTPUT_DIR
    / "gate_robustness_all_attack_levels.csv",

    index=False,
)


# ============================================================
# Gate robustness story
# ============================================================

print("\n" + "=" * 90)
print("GATE ROBUSTNESS SUMMARY ACROSS ATTACK LEVELS")
print("=" * 90)


if not gate_summary_df.empty:

    print(
        gate_summary_df
        .round(6)
        .to_string(
            index=False
        )
    )


# ============================================================
# Clean vs attack
#
# Compare same benign clients against their clean baseline.
#
# Example:
#
# attack_2of9:
#   if client1 + client2 malicious,
#   compare clients3-9 against clients3-9 in clean.
#
# ============================================================

print("\n" + "=" * 90)
print("CLEAN VS ATTACK - BENIGN CLIENTS ONLY")
print("=" * 90)


clean_attack_rows = []


for attack_level in ATTACK_LEVELS:

    attack_name = (
        f"attack_{attack_level}of9"
    )

    for gate in [
        "gate_on",
        "gate_off",
    ]:

        attack_condition = (
            f"{attack_name}_{gate}"
        )

        clean_condition = (
            f"clean_{gate}"
        )


        attack_df = combined[

            (
                combined[
                    "condition"
                ]
                == attack_condition
            )

            &

            (
                combined[
                    "client_role"
                ]
                == "benign"
            )

        ].copy()


        if attack_df.empty:

            continue


        # ----------------------------------------------------
        # Detect malicious clients PER SEED
        #
        # We merge benign clients directly, which naturally
        # excludes malicious clients from attack.
        # ----------------------------------------------------

        clean_df = combined[

            combined[
                "condition"
            ]
            == clean_condition

        ].copy()


        if clean_df.empty:

            continue


        for metric in ROBUSTNESS_METRICS:

            merged = pd.merge(

                clean_df[
                    [
                        "seed",
                        "client",
                        "architecture",
                        metric,
                    ]
                ],

                attack_df[
                    [
                        "seed",
                        "client",
                        "architecture",
                        metric,
                    ]
                ],

                on=[
                    "seed",
                    "client",
                    "architecture",
                ],

                suffixes=(
                    "_clean",
                    "_attack",
                ),
            )


            if merged.empty:

                continue


            clean_col = (
                f"{metric}_clean"
            )

            attack_col = (
                f"{metric}_attack"
            )


            merged[
                "attack_minus_clean"
            ] = (

                merged[
                    attack_col
                ]

                -

                merged[
                    clean_col
                ]
            )


            mean_clean = (
                merged[
                    clean_col
                ].mean()
            )

            mean_attack = (
                merged[
                    attack_col
                ].mean()
            )


            change = (
                mean_attack
                -
                mean_clean
            )


            if mean_clean != 0:

                relative_change = (
                    change
                    /
                    mean_clean
                    *
                    100
                )

            else:

                relative_change = np.nan


            harmed = int(
                (
                    merged[
                        "attack_minus_clean"
                    ] < 0
                ).sum()
            )


            improved = int(
                (
                    merged[
                        "attack_minus_clean"
                    ] > 0
                ).sum()
            )


            clean_attack_rows.append({

                "attack_condition":
                    attack_name,

                "gate":
                    gate,

                "malicious_clients":
                    attack_level,

                "attack_percent":
                    attack_level / 9 * 100,

                "metric":
                    metric,

                "n_benign_pairs":
                    len(merged),

                "clean_mean":
                    mean_clean,

                "attack_mean":
                    mean_attack,

                "attack_minus_clean":
                    change,

                "relative_change_percent":
                    relative_change,

                "improved_pairs":
                    improved,

                "harmed_pairs":
                    harmed,
            })


clean_attack_df = pd.DataFrame(
    clean_attack_rows
)


clean_attack_df.to_csv(

    OUTPUT_DIR
    / "clean_vs_attack_benign_all_levels.csv",

    index=False,
)


print(
    clean_attack_df
    .round(6)
    .to_string(
        index=False
    )
)


# ============================================================
# Seed-level summaries
#
# IMPORTANT FOR FINAL STATISTICS
#
# Instead of treating clients as independent repetitions,
# calculate a federation-level benign mean for each seed.
# ============================================================

print("\n" + "=" * 90)
print("SEED-LEVEL BENIGN FEDERATION SUMMARY")
print("=" * 90)


seed_summary_rows = []


for (
    condition,
    seed,
), group in combined.groupby(
    [
        "condition",
        "seed",
    ]
):

    attack_level = int(
        group[
            "attack_level"
        ].iloc[0]
    )

    gate = (
        group[
            "gate"
        ].iloc[0]
    )


    if attack_level == 0:

        evaluation_group = (
            group.copy()
        )

    else:

        evaluation_group = group[

            group[
                "client_role"
            ]
            == "benign"

        ].copy()


    for metric in ROBUSTNESS_METRICS:

        values = (
            evaluation_group[
                metric
            ]
            .dropna()
        )

        if values.empty:

            continue


        seed_summary_rows.append({

            "condition":
                condition,

            "seed":
                seed,

            "attack_level":
                attack_level,

            "attack_percent":
                attack_level / 9 * 100,

            "gate":
                gate,

            "metric":
                metric,

            "n_evaluated_clients":
                len(values),

            "federation_mean":
                values.mean(),

            "federation_std":
                (
                    values.std(ddof=1)
                    if len(values) > 1
                    else np.nan
                ),
        })


seed_summary_df = pd.DataFrame(
    seed_summary_rows
)


seed_summary_df.to_csv(

    OUTPUT_DIR
    / "seed_level_benign_federation_summary.csv",

    index=False,
)


print(
    seed_summary_df
    .round(6)
    .to_string(
        index=False
    )
)


# ============================================================
# Compact paper-ready robustness table
# ============================================================

paper_rows = []


for attack_level in ATTACK_LEVELS:

    attack_name = (
        f"attack_{attack_level}of9"
    )

    for metric in ROBUSTNESS_METRICS:

        subset = gate_summary_df[

            (
                gate_summary_df[
                    "attack_condition"
                ]
                == attack_name
            )

            &

            (
                gate_summary_df[
                    "metric"
                ]
                == metric
            )

        ]


        if subset.empty:

            continue


        row = subset.iloc[0]


        paper_rows.append({

            "attack":
                attack_name,

            "malicious_fraction":
                f"{attack_level}/9",

            "malicious_percent":
                attack_level / 9 * 100,

            "metric":
                metric,

            "gate_on":
                row[
                    "gate_on_mean"
                ],

            "gate_off":
                row[
                    "gate_off_mean"
                ],

            "gate_advantage":
                row[
                    "gate_on_advantage"
                ],

            "gate_advantage_percent":
                row[
                    "relative_gate_on_advantage_percent"
                ],
        })


paper_df = pd.DataFrame(
    paper_rows
)


paper_df.to_csv(

    OUTPUT_DIR
    / "paper_ready_gate_robustness.csv",

    index=False,
)


print("\n" + "=" * 90)
print("PAPER-READY GATE ROBUSTNESS TABLE")
print("=" * 90)


if not paper_df.empty:

    print(
        paper_df
        .round(6)
        .to_string(
            index=False
        )
    )


# ============================================================
# Files
# ============================================================

print("\n" + "=" * 90)
print("FILES CREATED")
print("=" * 90)


print(
    f"""
1. All raw conditions:
   {OUTPUT_DIR / "all_conditions_combined.csv"}

2. Attack configuration check:
   {OUTPUT_DIR / "attack_configuration_check.csv"}

3. Overall condition summary:
   {OUTPUT_DIR / "overall_condition_summary.csv"}

4. Malicious vs benign:
   {OUTPUT_DIR / "malicious_vs_benign_summary.csv"}

5. Gate robustness across attack levels:
   {OUTPUT_DIR / "gate_robustness_all_attack_levels.csv"}

6. Clean vs attack for benign clients:
   {OUTPUT_DIR / "clean_vs_attack_benign_all_levels.csv"}

7. Seed-level federation results:
   {OUTPUT_DIR / "seed_level_benign_federation_summary.csv"}

8. Paper-ready robustness table:
   {OUTPUT_DIR / "paper_ready_gate_robustness.csv"}
"""
)


print("=" * 90)

print(
    "Analysis complete."
)

print("=" * 90)