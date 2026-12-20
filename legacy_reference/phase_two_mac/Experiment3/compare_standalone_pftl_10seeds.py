#!/usr/bin/env python3

"""
Experiment 3 analysis:
Standalone vs PFTL across 9 clients and 10 paired seeds.

Adds:
    - Final-test negative-transfer analysis
    - Validation-gate effectiveness analysis
    - Harmful-candidate rejection
    - Beneficial-candidate acceptance
    - Final gamma analysis
    - 95% confidence intervals across seeds

IMPORTANT DEFINITIONS
---------------------

Final transfer effect:

    delta_test =
        PFTL final TEST Macro-F1
        - Standalone final TEST Macro-F1

Negative transfer:
    delta_test < 0


Round-level gate candidate effect:

    delta_candidate =
        Mixed-candidate VALIDATION Macro-F1
        - Local VALIDATION Macro-F1

Harmful candidate:
    delta_candidate < 0

Beneficial candidate:
    delta_candidate > 0

These two quantities must NOT be interpreted as the same thing.

Statistical unit:
    Seed.

For federation-level statistics:
    first average clients within each seed,
    then calculate statistics across the 10 seeds.
"""


# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy import stats
except ImportError:
    stats = None


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "PFTL_Multi_Models"
)


STANDALONE_ROOT = (
    BASE_DIR
    / "standalone_logs"
)


# Current PFTL experiment location
PFTL_ROOT = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "FedProtoVsPFTL/"
    "pftl_logs"
)


OUT_DIR = (
    BASE_DIR
    / "analysis_10seeds"
)


FIG_DIR = (
    OUT_DIR
    / "figures"
)


OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FIG_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CLIENTS
# ============================================================

CLIENTS = {

    "client1": "MLP",

    "client2": "CNN",

    "client3": "LSTM",

    "client4": "Transformer",

    "client5": "MLP",

    "client6": "CNN",

    "client7": "LSTM",

    "client8": "Transformer",

    "client9": "MLP",
}


# ============================================================
# EXACT 10 PAIRED SEEDS
# ============================================================

EXPECTED_SEEDS = [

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


EXPECTED_ROWS = (
    len(CLIENTS)
    * len(EXPECTED_SEEDS)
)


STRICT_10_SEEDS = True


# ============================================================
# HELPERS
# ============================================================

def client_number(client):

    match = re.search(
        r"(\d+)",
        str(client)
    )

    if match:
        return int(
            match.group(1)
        )

    return 999


def first_existing_col(
    df,
    names
):

    lookup = {

        str(column)
        .strip()
        .lower():
            column

        for column
        in df.columns
    }

    for name in names:

        key = (
            str(name)
            .strip()
            .lower()
        )

        if key in lookup:
            return lookup[key]

    return None


def numeric_series(
    df,
    names,
    default=np.nan
):

    column = first_existing_col(
        df,
        names
    )

    if column is None:

        return pd.Series(
            [default] * len(df),
            index=df.index
        )

    return pd.to_numeric(
        df[column],
        errors="coerce"
    )


def ci95(values):

    x = (
        pd.Series(values)
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .dropna()
        .astype(float)
        .to_numpy()
    )

    n = len(x)

    if n == 0:

        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan
        )

    mean = float(
        np.mean(x)
    )

    if n == 1:

        return (
            mean,
            0.0,
            mean,
            mean
        )

    sd = float(
        np.std(
            x,
            ddof=1
        )
    )

    if stats is not None:

        half = float(

            stats.t.ppf(
                0.975,
                n - 1
            )

            * sd

            / np.sqrt(n)
        )

    else:

        half = float(

            1.96

            * sd

            / np.sqrt(n)
        )

    return (

        mean,

        sd,

        mean - half,

        mean + half,
    )


def safe_rate(
    numerator,
    denominator
):

    if denominator == 0:
        return np.nan

    return (
        numerator
        / denominator
    )


def savefig(name):

    plt.tight_layout()

    plt.savefig(
        FIG_DIR / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# STANDALONE FOLDER
# ============================================================

def standalone_folder(
    client,
    architecture
):

    return (

        STANDALONE_ROOT

        / f"{client}_{architecture.lower()}"
    )


# ============================================================
# PFTL FOLDER
# ============================================================

def pftl_folder(client):

    number = client_number(
        client
    )

    return (

        PFTL_ROOT

        / f"client{number}_ton_iot_aligned_20k"
    )


# ============================================================
# READ STANDALONE FINAL RESULTS
#
# This follows the logic of your original working script.
# ============================================================

def read_standalone_client(
    client,
    architecture
):

    folder = standalone_folder(
        client,
        architecture
    )

    if not folder.exists():

        warnings.warn(
            f"Missing Standalone folder: {folder}"
        )

        return pd.DataFrame()


    files = sorted(
        folder.glob(
            "*.csv"
        )
    )


    final_files = [

        file

        for file
        in files

        if (
            "final"
            in file.name.lower()

            and

            "metric"
            in file.name.lower()
        )
    ]


    rows = []


    for file in final_files:

        try:

            df = pd.read_csv(
                file
            )

        except Exception as exc:

            warnings.warn(
                f"Cannot read {file}: {exc}"
            )

            continue


        if df.empty:
            continue


        # --------------------------------------------
        # Try to get seed from filename
        # --------------------------------------------

        seed_from_name = None


        match = re.search(
            r"seed[_-]?(\d+)",
            file.name.lower()
        )


        if match:

            seed_from_name = int(
                match.group(1)
            )


        # --------------------------------------------
        # Read rows
        # --------------------------------------------

        for i in range(
            len(df)
        ):

            row = (
                df.iloc[[i]]
                .copy()
            )


            seed_column = first_existing_col(
                row,
                ["seed"]
            )


            if seed_column is not None:

                value = pd.to_numeric(
                    row.iloc[0][seed_column],
                    errors="coerce"
                )


                if pd.notna(value):

                    seed = int(
                        value
                    )

                else:

                    seed = (
                        seed_from_name
                    )

            else:

                seed = (
                    seed_from_name
                )


            if seed is None:

                warnings.warn(
                    f"No seed found in {file}"
                )

                continue


            if seed not in EXPECTED_SEEDS:
                continue


            macro_f1 = numeric_series(
                row,
                [
                    "test_macro_f1",
                    "macro_f1"
                ]
            ).iloc[0]


            accuracy = numeric_series(
                row,
                [
                    "test_accuracy",
                    "accuracy"
                ]
            ).iloc[0]


            weighted_f1 = numeric_series(
                row,
                [
                    "test_weighted_f1",
                    "weighted_f1"
                ]
            ).iloc[0]


            rows.append({

                "client_id":
                    client,

                "architecture":
                    architecture,

                "method":
                    "Standalone",

                "seed":
                    seed,

                "test_accuracy":
                    accuracy,

                "test_macro_f1":
                    macro_f1,

                "test_weighted_f1":
                    weighted_f1,

                "source_file":
                    str(file),
            })


    result = pd.DataFrame(
        rows
    )


    if result.empty:
        return result


    # --------------------------------------------
    # Same duplicate behavior as original analysis
    # --------------------------------------------

    duplicates = (

        result.loc[
            result[
                "seed"
            ].duplicated(
                keep=False
            ),
            "seed"
        ]

        .dropna()

        .astype(int)

        .unique()

        .tolist()
    )


    if duplicates:

        print(

            f"WARNING Standalone {client}: "

            f"duplicate seeds "

            f"{sorted(duplicates)}"
        )


        result = (

            result

            .drop_duplicates(
                subset=[
                    "seed"
                ],
                keep="last"
            )

            .copy()
        )


    return result


# ============================================================
# READ PFTL FINAL RESULTS
#
# IMPORTANT:
# If duplicate final-test rows exist, choose the row with
# the latest timestamp.
# ============================================================

def read_pftl_final_client(
    client,
    architecture
):

    folder = pftl_folder(
        client
    )


    if not folder.exists():

        warnings.warn(
            f"Missing PFTL folder: {folder}"
        )

        return pd.DataFrame()


    number = client_number(
        client
    )


    preferred_file = (

        folder

        / f"client{number}_final_test_results.csv"
    )


    if preferred_file.exists():

        candidates = [
            preferred_file
        ]

    else:

        candidates = sorted(
            folder.glob(
                "*final*test*.csv"
            )
        )


    rows = []


    for file in candidates:

        try:

            df = pd.read_csv(
                file
            )

        except Exception as exc:

            warnings.warn(
                f"Cannot read {file}: {exc}"
            )

            continue


        if df.empty:
            continue


        seed_col = first_existing_col(
            df,
            ["seed"]
        )


        if seed_col is None:

            warnings.warn(
                f"No seed column: {file}"
            )

            continue


        timestamp_col = first_existing_col(
            df,
            ["timestamp"]
        )


        df[seed_col] = pd.to_numeric(
            df[seed_col],
            errors="coerce"
        )


        df = df[
            df[seed_col]
            .isin(
                EXPECTED_SEEDS
            )
        ].copy()


        df = df.dropna(
            subset=[
                seed_col
            ]
        )


        df[seed_col] = (
            df[seed_col]
            .astype(int)
        )


        # ====================================================
        # DUPLICATE REPORT
        # ====================================================

        duplicate_mask = (

            df[seed_col]
            .duplicated(
                keep=False
            )
        )


        if duplicate_mask.any():

            duplicate_seeds = sorted(

                df.loc[
                    duplicate_mask,
                    seed_col
                ]

                .dropna()

                .astype(int)

                .unique()

                .tolist()
            )


            print(
                "\n"
                + "=" * 70
            )

            print(
                f"WARNING {client}: "
                f"duplicate PFTL seeds "
                f"{duplicate_seeds}"
            )


            display_columns = [

                seed_col,

                first_existing_col(
                    df,
                    ["accuracy"]
                ),

                first_existing_col(
                    df,
                    ["macro_f1"]
                ),

                timestamp_col,
            ]


            display_columns = [

                column

                for column
                in display_columns

                if column is not None
            ]


            print(

                df.loc[
                    duplicate_mask,
                    display_columns
                ]

                .sort_values(
                    seed_col
                )

                .to_string(
                    index=False
                )
            )


            # ================================================
            # Correct selection:
            # latest timestamp for each seed
            # ================================================

            if timestamp_col is not None:

                df[
                    "_parsed_timestamp"
                ] = pd.to_datetime(
                    df[
                        timestamp_col
                    ],
                    errors="coerce"
                )


                df = (

                    df

                    .sort_values(
                        [
                            seed_col,
                            "_parsed_timestamp"
                        ]
                    )

                    .drop_duplicates(
                        subset=[
                            seed_col
                        ],
                        keep="last"
                    )

                    .drop(
                        columns=[
                            "_parsed_timestamp"
                        ]
                    )

                    .copy()
                )


                print(
                    "Selected latest timestamp "
                    "for each duplicated seed."
                )


            else:

                warnings.warn(

                    f"{client}: duplicate seeds but "

                    "no timestamp column. "

                    "Keeping last stored row."
                )


                df = (

                    df

                    .drop_duplicates(
                        subset=[
                            seed_col
                        ],
                        keep="last"
                    )

                    .copy()
                )


        # ====================================================
        # BUILD FINAL ROWS
        # ====================================================

        for _, row0 in df.iterrows():

            seed = int(
                row0[
                    seed_col
                ]
            )


            row = pd.DataFrame(
                [row0]
            )


            rows.append({

                "client_id":
                    client,

                "architecture":
                    architecture,

                "method":
                    "PFTL",

                "seed":
                    seed,

                "test_accuracy":
                    numeric_series(
                        row,
                        [
                            "test_accuracy",
                            "accuracy"
                        ]
                    ).iloc[0],

                "test_macro_f1":
                    numeric_series(
                        row,
                        [
                            "test_macro_f1",
                            "macro_f1"
                        ]
                    ).iloc[0],

                "test_weighted_f1":
                    numeric_series(
                        row,
                        [
                            "test_weighted_f1",
                            "weighted_f1"
                        ]
                    ).iloc[0],

                "source_file":
                    str(file),
            })


    result = pd.DataFrame(
        rows
    )


    if not result.empty:

        result = (

            result

            .drop_duplicates(
                subset=[
                    "seed"
                ],
                keep="last"
            )

            .copy()
        )


    return result


# ============================================================
# LOAD FINAL RESULTS
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "LOADING FINAL RESULTS"
)

print(
    "=" * 78
)


standalone_parts = []

pftl_parts = []


for (
    client,
    architecture
) in CLIENTS.items():


    standalone_client = (
        read_standalone_client(
            client,
            architecture
        )
    )


    pftl_client = (
        read_pftl_final_client(
            client,
            architecture
        )
    )


    standalone_parts.append(
        standalone_client
    )


    pftl_parts.append(
        pftl_client
    )


    print(
        f"{client:8s} "
        f"{architecture:12s} | "
        f"Standalone="
        f"{len(standalone_client):2d}/10 | "
        f"PFTL="
        f"{len(pftl_client):2d}/10"
    )


standalone = pd.concat(

    [
        x
        for x
        in standalone_parts

        if not x.empty
    ],

    ignore_index=True
)


pftl = pd.concat(

    [
        x
        for x
        in pftl_parts

        if not x.empty
    ],

    ignore_index=True
)


# ============================================================
# SEED COVERAGE CHECK
# ============================================================

coverage_rows = []


for (
    client,
    architecture
) in CLIENTS.items():


    for (
        method,
        dataframe
    ) in [

        (
            "Standalone",
            standalone
        ),

        (
            "PFTL",
            pftl
        ),
    ]:


        found = sorted(

            dataframe.loc[
                dataframe[
                    "client_id"
                ] == client,
                "seed"
            ]

            .dropna()

            .astype(int)

            .unique()

            .tolist()
        )


        missing = sorted(

            set(
                EXPECTED_SEEDS
            )

            - set(
                found
            )
        )


        coverage_rows.append({

            "client_id":
                client,

            "architecture":
                architecture,

            "method":
                method,

            "n_seeds_found":
                len(found),

            "seeds_found":
                ",".join(
                    map(
                        str,
                        found
                    )
                ),

            "missing_expected_seeds":
                ",".join(
                    map(
                        str,
                        missing
                    )
                ),
        })


coverage = pd.DataFrame(
    coverage_rows
)


coverage.to_csv(
    OUT_DIR
    / "seed_coverage.csv",
    index=False
)


if STRICT_10_SEEDS:

    bad = coverage[
        coverage[
            "missing_expected_seeds"
        ] != ""
    ]


    if not bad.empty:

        raise RuntimeError(

            "Missing expected seeds:\n"

            + bad.to_string(
                index=False
            )
        )


# ============================================================
# PAIR FINAL RESULTS
# ============================================================

standalone_pair = standalone[
    [
        "client_id",
        "architecture",
        "seed",
        "test_macro_f1"
    ]
].copy()


pftl_pair = pftl[
    [
        "client_id",
        "architecture",
        "seed",
        "test_macro_f1"
    ]
].copy()


paired = standalone_pair.merge(

    pftl_pair,

    on=[
        "client_id",
        "architecture",
        "seed"
    ],

    how="inner",

    suffixes=(
        "_standalone",
        "_pftl"
    ),

    validate="one_to_one"
)


paired[
    "delta_test_macro_f1"
] = (

    paired[
        "test_macro_f1_pftl"
    ]

    -

    paired[
        "test_macro_f1_standalone"
    ]
)


paired[
    "transfer_outcome"
] = np.select(

    [

        paired[
            "delta_test_macro_f1"
        ] > 0,

        paired[
            "delta_test_macro_f1"
        ] < 0,
    ],

    [

        "positive_transfer",

        "negative_transfer",
    ],

    default="tie"
)


paired[
    "client_num"
] = (

    paired[
        "client_id"
    ]

    .map(
        client_number
    )
)


paired = (

    paired

    .sort_values(
        [
            "seed",
            "client_num"
        ]
    )

    .drop(
        columns=[
            "client_num"
        ]
    )
)


paired.to_csv(
    OUT_DIR
    / "paired_comparison.csv",
    index=False
)


# ============================================================
# VERIFY 90 PAIRED RESULTS
# ============================================================

if len(
    standalone
) != EXPECTED_ROWS:

    raise RuntimeError(

        f"Expected {EXPECTED_ROWS} "

        f"Standalone rows, found "

        f"{len(standalone)}."
    )


if len(
    pftl
) != EXPECTED_ROWS:

    raise RuntimeError(

        f"Expected {EXPECTED_ROWS} "

        f"PFTL rows, found "

        f"{len(pftl)}."
    )


if len(
    paired
) != EXPECTED_ROWS:

    raise RuntimeError(

        f"Expected {EXPECTED_ROWS} "

        f"paired rows, found "

        f"{len(paired)}."
    )


# ============================================================
# FEDERATION-LEVEL FINAL RESULTS
#
# First average clients inside each seed.
# ============================================================

overall_seed = (

    paired

    .groupby(
        "seed",
        as_index=False
    )

    .agg(

        standalone=(
            "test_macro_f1_standalone",
            "mean"
        ),

        pftl=(
            "test_macro_f1_pftl",
            "mean"
        ),
    )
)


overall_seed[
    "delta"
] = (

    overall_seed[
        "pftl"
    ]

    -

    overall_seed[
        "standalone"
    ]
)


overall_seed.to_csv(
    OUT_DIR
    / "overall_seed_summary.csv",
    index=False
)


# ============================================================
# CLIENT FINAL-TEST SUMMARY
# ============================================================

client_summary_rows = []


for (
    client,
    architecture
) in CLIENTS.items():


    data = paired[
        paired[
            "client_id"
        ] == client
    ]


    s_mean, s_sd, s_lo, s_hi = ci95(

        data[
            "test_macro_f1_standalone"
        ]
    )


    p_mean, p_sd, p_lo, p_hi = ci95(

        data[
            "test_macro_f1_pftl"
        ]
    )


    d_mean, d_sd, d_lo, d_hi = ci95(

        data[
            "delta_test_macro_f1"
        ]
    )


    client_summary_rows.append({

        "client_id":
            client,

        "architecture":
            architecture,

        "n_seeds":
            data[
                "seed"
            ].nunique(),

        "standalone_mean":
            s_mean,

        "standalone_sd":
            s_sd,

        "standalone_ci_low":
            s_lo,

        "standalone_ci_high":
            s_hi,

        "pftl_mean":
            p_mean,

        "pftl_sd":
            p_sd,

        "pftl_ci_low":
            p_lo,

        "pftl_ci_high":
            p_hi,

        "delta_mean":
            d_mean,

        "delta_sd":
            d_sd,

        "delta_ci_low":
            d_lo,

        "delta_ci_high":
            d_hi,

        "positive_transfer_count":
            int(
                (
                    data[
                        "delta_test_macro_f1"
                    ] > 0
                ).sum()
            ),

        "negative_transfer_count":
            int(
                (
                    data[
                        "delta_test_macro_f1"
                    ] < 0
                ).sum()
            ),

        "tie_count":
            int(
                (
                    data[
                        "delta_test_macro_f1"
                    ] == 0
                ).sum()
            ),
    })


client_summary = pd.DataFrame(
    client_summary_rows
)


client_summary.to_csv(
    OUT_DIR
    / "client_summary.csv",
    index=False
)


# ============================================================
# FINAL-TEST STATISTICAL TEST
#
# Unit = seed.
# ============================================================

stat_rows = []


delta_seed = (
    overall_seed[
        "delta"
    ]
)


t_p = np.nan

w_p = np.nan

shapiro_p = np.nan


if stats is not None:


    try:

        t_p = float(

            stats.ttest_rel(

                overall_seed[
                    "pftl"
                ],

                overall_seed[
                    "standalone"
                ]
            ).pvalue
        )

    except Exception:
        pass


    try:

        if not np.allclose(
            delta_seed.to_numpy(),
            0
        ):

            w_p = float(

                stats.wilcoxon(
                    delta_seed
                ).pvalue
            )

    except Exception:
        pass


    try:

        shapiro_p = float(

            stats.shapiro(
                delta_seed
            ).pvalue
        )

    except Exception:
        pass


delta_mean = float(
    delta_seed.mean()
)


delta_sd = float(
    delta_seed.std(
        ddof=1
    )
)


dz = (

    delta_mean
    / delta_sd

    if delta_sd != 0

    else np.nan
)


d_mean, d_sd, d_lo, d_hi = ci95(
    delta_seed
)


stat_rows.append({

    "comparison":
        "PFTL_vs_Standalone",

    "n_paired_seeds":
        len(
            overall_seed
        ),

    "mean_delta":
        d_mean,

    "sd_delta":
        d_sd,

    "ci95_low":
        d_lo,

    "ci95_high":
        d_hi,

    "paired_t_p":
        t_p,

    "wilcoxon_p":
        w_p,

    "shapiro_p":
        shapiro_p,

    "cohens_dz":
        dz,
})


pd.DataFrame(
    stat_rows
).to_csv(

    OUT_DIR
    / "statistical_tests.csv",

    index=False
)


# ============================================================
# READ PFTL ROUND-LEVEL GATE DATA
#
# This follows the same local-vs-global curve logic used by
# your original script.
# ============================================================

def read_gate_client(
    client,
    architecture
):

    folder = pftl_folder(
        client
    )


    number = client_number(
        client
    )


    # ========================================================
    # Find curve file
    # ========================================================

    candidates = [

        folder
        / f"client{number}_local_vs_global_curve.csv",

        folder
        / "local_vs_global_curve.csv",

        folder
        / f"{client}_local_vs_global_curve.csv",
    ]


    curve_file = None


    for candidate in candidates:

        if candidate.exists():

            curve_file = candidate

            break


    # ========================================================
    # Search automatically if needed
    # ========================================================

    if curve_file is None:

        for candidate in sorted(
            folder.glob(
                "*.csv"
            )
        ):

            try:

                sample = pd.read_csv(
                    candidate,
                    nrows=10
                )

            except Exception:

                continue


            switch_col = first_existing_col(

                sample,

                [
                    "switch_on",
                    "gate_accept",
                    "gate_accepted",
                    "accepted"
                ]
            )


            local_col = first_existing_col(

                sample,

                [
                    "local_macro_f1",
                    "local_f1"
                ]
            )


            mixed_col = first_existing_col(

                sample,

                [
                    "global_macro_f1",
                    "mixed_macro_f1",
                    "candidate_macro_f1"
                ]
            )


            if (
                switch_col is not None

                and

                local_col is not None

                and

                mixed_col is not None
            ):

                curve_file = candidate

                break


    if curve_file is None:

        warnings.warn(

            f"No round-level gate file "

            f"found for {client}"
        )

        return pd.DataFrame()


    print(
        f"{client:8s} gate file: "
        f"{curve_file.name}"
    )


    curve = pd.read_csv(
        curve_file
    )


    seed_col = first_existing_col(
        curve,
        ["seed"]
    )


    round_col = first_existing_col(
        curve,
        ["round"]
    )


    local_col = first_existing_col(

        curve,

        [
            "local_macro_f1",
            "local_f1"
        ]
    )


    mixed_col = first_existing_col(

        curve,

        [
            "global_macro_f1",
            "mixed_macro_f1",
            "candidate_macro_f1"
        ]
    )


    switch_col = first_existing_col(

        curve,

        [
            "switch_on",
            "gate_accept",
            "gate_accepted",
            "accepted"
        ]
    )


    gamma_col = first_existing_col(

        curve,

        [
            "gamma_global",
            "gamma"
        ]
    )


    required = {

        "seed":
            seed_col,

        "round":
            round_col,

        "local":
            local_col,

        "mixed":
            mixed_col,

        "switch":
            switch_col,
    }


    missing = [

        name

        for (
            name,
            column
        ) in required.items()

        if column is None
    ]


    if missing:

        warnings.warn(

            f"{client}: gate file missing "

            f"required columns {missing}. "

            f"Available columns: "

            f"{curve.columns.tolist()}"
        )

        return pd.DataFrame()


    # ========================================================
    # Numeric conversion
    # ========================================================

    curve[
        seed_col
    ] = pd.to_numeric(

        curve[
            seed_col
        ],

        errors="coerce"
    )


    curve[
        round_col
    ] = pd.to_numeric(

        curve[
            round_col
        ],

        errors="coerce"
    )


    curve[
        local_col
    ] = pd.to_numeric(

        curve[
            local_col
        ],

        errors="coerce"
    )


    curve[
        mixed_col
    ] = pd.to_numeric(

        curve[
            mixed_col
        ],

        errors="coerce"
    )


    curve[
        switch_col
    ] = pd.to_numeric(

        curve[
            switch_col
        ],

        errors="coerce"
    )


    if gamma_col is not None:

        curve[
            gamma_col
        ] = pd.to_numeric(

            curve[
                gamma_col
            ],

            errors="coerce"
        )


    # ========================================================
    # Keep exact 10 seeds
    # ========================================================

    curve = curve[

        curve[
            seed_col
        ].isin(
            EXPECTED_SEEDS
        )

    ].copy()


    # ========================================================
    # Standardized dataframe
    # ========================================================

    output = pd.DataFrame({

        "client_id":
            client,

        "architecture":
            architecture,

        "seed":
            curve[
                seed_col
            ],

        "round":
            curve[
                round_col
            ],

        "local_macro_f1":
            curve[
                local_col
            ],

        "mixed_macro_f1":
            curve[
                mixed_col
            ],

        "switch_on":
            curve[
                switch_col
            ],
    })


    if gamma_col is not None:

        output[
            "gamma_global"
        ] = curve[
            gamma_col
        ].to_numpy()

    else:

        output[
            "gamma_global"
        ] = np.nan


    output[
        "delta_candidate_macro_f1"
    ] = (

        output[
            "mixed_macro_f1"
        ]

        -

        output[
            "local_macro_f1"
        ]
    )


    output = output.dropna(
        subset=[
            "seed",
            "round"
        ]
    )


    output[
        "seed"
    ] = (

        output[
            "seed"
        ]

        .astype(int)
    )


    output[
        "round"
    ] = (

        output[
            "round"
        ]

        .astype(int)
    )


    return output


# ============================================================
# LOAD ALL GATE DATA
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "LOADING ROUND-LEVEL GATE DATA"
)

print(
    "=" * 78
)


gate_parts = []


for (
    client,
    architecture
) in CLIENTS.items():


    gate_client = read_gate_client(
        client,
        architecture
    )


    if not gate_client.empty:

        gate_parts.append(
            gate_client
        )


if not gate_parts:

    raise RuntimeError(

        "No round-level PFTL gate data "

        "were successfully loaded."
    )


gate_master = pd.concat(
    gate_parts,
    ignore_index=True
)


gate_master.to_csv(

    OUT_DIR
    / "pftl_gate_round_master.csv",

    index=False
)


print(
    f"\nGate rows loaded: "
    f"{len(gate_master)}"
)


print(
    f"Gate clients: "
    f"{gate_master['client_id'].nunique()}/9"
)


print(
    f"Gate seeds: "
    f"{gate_master['seed'].nunique()}/10"
)


# ============================================================
# CHECK ROUND DUPLICATES
#
# A client should have one candidate evaluation per seed-round.
# ============================================================

round_duplicates = (

    gate_master

    .duplicated(
        subset=[
            "client_id",
            "seed",
            "round"
        ],
        keep=False
    )
)


if round_duplicates.any():

    duplicate_gate_rows = (

        gate_master.loc[
            round_duplicates
        ]

        .sort_values(
            [
                "client_id",
                "seed",
                "round"
            ]
        )
    )


    duplicate_gate_rows.to_csv(

        OUT_DIR
        / "gate_duplicate_rounds.csv",

        index=False
    )


    print(

        "\nWARNING: duplicate gate rows found."

        "\nSaved to gate_duplicate_rounds.csv"
    )


    # Keep last stored occurrence.
    # We do NOT silently count duplicates twice.

    gate_master = (

        gate_master

        .drop_duplicates(
            subset=[
                "client_id",
                "seed",
                "round"
            ],
            keep="last"
        )

        .copy()
    )


# ============================================================
# CLIENT-SEED GATE ANALYSIS
# ============================================================

gate_rows = []


for (
    client,
    architecture,
    seed
), group in gate_master.groupby(

    [
        "client_id",
        "architecture",
        "seed"
    ]
):


    group = (

        group

        .sort_values(
            "round"
        )

        .reset_index(
            drop=True
        )
    )


    valid = group[

        group[
            "delta_candidate_macro_f1"
        ].notna()

        &

        group[
            "switch_on"
        ].notna()

    ].copy()


    # ========================================================
    # Candidate quality
    # ========================================================

    harmful = (

        valid[
            "delta_candidate_macro_f1"
        ] < 0
    )


    beneficial = (

        valid[
            "delta_candidate_macro_f1"
        ] > 0
    )


    neutral = (

        valid[
            "delta_candidate_macro_f1"
        ] == 0
    )


    # ========================================================
    # Gate decision
    # ========================================================

    accepted = (

        valid[
            "switch_on"
        ] > 0.5
    )


    rejected = (
        ~accepted
    )


    # ========================================================
    # Counts
    # ========================================================

    total_rounds = int(
        len(valid)
    )


    accepted_rounds = int(
        accepted.sum()
    )


    rejected_rounds = int(
        rejected.sum()
    )


    harmful_rounds = int(
        harmful.sum()
    )


    harmful_rejected = int(

        (
            harmful
            & rejected
        ).sum()
    )


    harmful_accepted = int(

        (
            harmful
            & accepted
        ).sum()
    )


    beneficial_rounds = int(
        beneficial.sum()
    )


    beneficial_accepted = int(

        (
            beneficial
            & accepted
        ).sum()
    )


    beneficial_rejected = int(

        (
            beneficial
            & rejected
        ).sum()
    )


    neutral_rounds = int(
        neutral.sum()
    )


    # ========================================================
    # Mean candidate deltas
    # ========================================================

    mean_candidate_delta = (

        valid[
            "delta_candidate_macro_f1"
        ]

        .mean()

        if len(valid)

        else np.nan
    )


    accepted_delta = (

        valid.loc[
            accepted,
            "delta_candidate_macro_f1"
        ]
    )


    rejected_delta = (

        valid.loc[
            rejected,
            "delta_candidate_macro_f1"
        ]
    )


    mean_accepted_delta = (

        accepted_delta.mean()

        if len(
            accepted_delta
        )

        else np.nan
    )


    mean_rejected_delta = (

        rejected_delta.mean()

        if len(
            rejected_delta
        )

        else np.nan
    )


    # ========================================================
    # Final gamma
    # ========================================================

    gamma_values = (

        group[
            "gamma_global"
        ]

        .dropna()
    )


    final_gamma = (

        float(
            gamma_values.iloc[-1]
        )

        if len(
            gamma_values
        )

        else np.nan
    )


    # ========================================================
    # Store
    # ========================================================

    gate_rows.append({

        "client_id":
            client,

        "architecture":
            architecture,

        "seed":
            int(seed),

        "rounds_logged":
            total_rounds,

        "gate_accepted_rounds":
            accepted_rounds,

        "gate_rejected_rounds":
            rejected_rounds,

        "gate_acceptance_rate":
            safe_rate(
                accepted_rounds,
                total_rounds
            ),

        "gate_rejection_rate":
            safe_rate(
                rejected_rounds,
                total_rounds
            ),

        "harmful_candidate_rounds":
            harmful_rounds,

        "harmful_rejected_rounds":
            harmful_rejected,

        "harmful_accepted_rounds":
            harmful_accepted,

        "harmful_rejection_rate":
            safe_rate(
                harmful_rejected,
                harmful_rounds
            ),

        "harmful_acceptance_rate":
            safe_rate(
                harmful_accepted,
                harmful_rounds
            ),

        "beneficial_candidate_rounds":
            beneficial_rounds,

        "beneficial_accepted_rounds":
            beneficial_accepted,

        "beneficial_rejected_rounds":
            beneficial_rejected,

        "beneficial_acceptance_rate":
            safe_rate(
                beneficial_accepted,
                beneficial_rounds
            ),

        "beneficial_rejection_rate":
            safe_rate(
                beneficial_rejected,
                beneficial_rounds
            ),

        "neutral_candidate_rounds":
            neutral_rounds,

        "mean_candidate_delta_f1":
            mean_candidate_delta,

        "mean_delta_f1_accepted":
            mean_accepted_delta,

        "mean_delta_f1_rejected":
            mean_rejected_delta,

        "final_gamma_global":
            final_gamma,
    })


gate_summary = pd.DataFrame(
    gate_rows
)


gate_summary.to_csv(

    OUT_DIR
    / "pftl_gate_summary.csv",

    index=False
)


# ============================================================
# GATE COVERAGE CHECK
# ============================================================

gate_coverage = (

    gate_summary

    .groupby(
        "client_id"
    )[
        "seed"
    ]

    .nunique()

    .reindex(
        CLIENTS.keys(),
        fill_value=0
    )
)


print(
    "\nGate seed coverage:"
)


print(
    gate_coverage.to_string()
)


# ============================================================
# SEED-LEVEL GATE EFFECTIVENESS
#
# IMPORTANT:
# Sum the 9 clients inside each seed first.
# Then calculate rates.
# CI is across 10 seed-level rates.
# ============================================================

gate_seed = (

    gate_summary

    .groupby(
        "seed",
        as_index=False
    )

    .agg(

        total_rounds=(
            "rounds_logged",
            "sum"
        ),

        accepted_rounds=(
            "gate_accepted_rounds",
            "sum"
        ),

        rejected_rounds=(
            "gate_rejected_rounds",
            "sum"
        ),

        harmful_rounds=(
            "harmful_candidate_rounds",
            "sum"
        ),

        harmful_rejected=(
            "harmful_rejected_rounds",
            "sum"
        ),

        harmful_accepted=(
            "harmful_accepted_rounds",
            "sum"
        ),

        beneficial_rounds=(
            "beneficial_candidate_rounds",
            "sum"
        ),

        beneficial_accepted=(
            "beneficial_accepted_rounds",
            "sum"
        ),

        beneficial_rejected=(
            "beneficial_rejected_rounds",
            "sum"
        ),

        neutral_rounds=(
            "neutral_candidate_rounds",
            "sum"
        ),
    )
)


gate_seed[
    "gate_acceptance_rate"
] = (

    gate_seed[
        "accepted_rounds"
    ]

    /

    gate_seed[
        "total_rounds"
    ]
)


gate_seed[
    "gate_rejection_rate"
] = (

    gate_seed[
        "rejected_rounds"
    ]

    /

    gate_seed[
        "total_rounds"
    ]
)


gate_seed[
    "harmful_rejection_rate"
] = (

    gate_seed[
        "harmful_rejected"
    ]

    /

    gate_seed[
        "harmful_rounds"
    ].replace(
        0,
        np.nan
    )
)


gate_seed[
    "harmful_acceptance_rate"
] = (

    gate_seed[
        "harmful_accepted"
    ]

    /

    gate_seed[
        "harmful_rounds"
    ].replace(
        0,
        np.nan
    )
)


gate_seed[
    "beneficial_acceptance_rate"
] = (

    gate_seed[
        "beneficial_accepted"
    ]

    /

    gate_seed[
        "beneficial_rounds"
    ].replace(
        0,
        np.nan
    )
)


gate_seed[
    "beneficial_rejection_rate"
] = (

    gate_seed[
        "beneficial_rejected"
    ]

    /

    gate_seed[
        "beneficial_rounds"
    ].replace(
        0,
        np.nan
    )
)


gate_seed.to_csv(

    OUT_DIR
    / "gate_effectiveness_by_seed.csv",

    index=False
)


# ============================================================
# OVERALL GATE STATISTICS
# ============================================================

gate_metrics = [

    "gate_acceptance_rate",

    "gate_rejection_rate",

    "harmful_rejection_rate",

    "harmful_acceptance_rate",

    "beneficial_acceptance_rate",

    "beneficial_rejection_rate",
]


gate_statistics_rows = []


for metric in gate_metrics:

    mean, sd, lo, hi = ci95(

        gate_seed[
            metric
        ]
    )


    gate_statistics_rows.append({

        "metric":
            metric,

        "n_seeds":
            int(

                gate_seed[
                    metric
                ]

                .notna()

                .sum()
            ),

        "mean":
            mean,

        "sd":
            sd,

        "ci95_low":
            lo,

        "ci95_high":
            hi,
    })


gate_statistics = pd.DataFrame(
    gate_statistics_rows
)


gate_statistics.to_csv(

    OUT_DIR
    / "gate_effectiveness_statistics.csv",

    index=False
)


# ============================================================
# PER-CLIENT GATE STATISTICS
# ============================================================

client_gate_rows = []


for (
    client,
    architecture
) in CLIENTS.items():


    data = gate_summary[

        gate_summary[
            "client_id"
        ] == client

    ]


    acc_mean, acc_sd, acc_lo, acc_hi = ci95(

        data[
            "gate_acceptance_rate"
        ]
    )


    harm_mean, harm_sd, harm_lo, harm_hi = ci95(

        data[
            "harmful_rejection_rate"
        ]
    )


    ben_mean, ben_sd, ben_lo, ben_hi = ci95(

        data[
            "beneficial_acceptance_rate"
        ]
    )


    gamma_mean, gamma_sd, gamma_lo, gamma_hi = ci95(

        data[
            "final_gamma_global"
        ]
    )


    client_gate_rows.append({

        "client_id":
            client,

        "architecture":
            architecture,

        "n_seeds":
            data[
                "seed"
            ].nunique(),

        "gate_acceptance_mean":
            acc_mean,

        "gate_acceptance_sd":
            acc_sd,

        "gate_acceptance_ci_low":
            acc_lo,

        "gate_acceptance_ci_high":
            acc_hi,

        "harmful_rejection_mean":
            harm_mean,

        "harmful_rejection_sd":
            harm_sd,

        "harmful_rejection_ci_low":
            harm_lo,

        "harmful_rejection_ci_high":
            harm_hi,

        "beneficial_acceptance_mean":
            ben_mean,

        "beneficial_acceptance_sd":
            ben_sd,

        "beneficial_acceptance_ci_low":
            ben_lo,

        "beneficial_acceptance_ci_high":
            ben_hi,

        "final_gamma_mean":
            gamma_mean,

        "final_gamma_sd":
            gamma_sd,

        "final_gamma_ci_low":
            gamma_lo,

        "final_gamma_ci_high":
            gamma_hi,
    })


client_gate_summary = pd.DataFrame(
    client_gate_rows
)


client_gate_summary.to_csv(

    OUT_DIR
    / "gate_effectiveness_by_client.csv",

    index=False
)


# ============================================================
# FIGURE 1
# STANDALONE VS PFTL FINAL TEST
# ============================================================

x = np.arange(
    len(CLIENTS)
)


width = 0.36


plt.figure(
    figsize=(
        12,
        6
    )
)


for j, method in enumerate(
    [
        "Standalone",
        "PFTL"
    ]
):


    if method == "Standalone":

        y = (
            client_summary[
                "standalone_mean"
            ].to_numpy()
        )

        lo = (
            client_summary[
                "standalone_ci_low"
            ].to_numpy()
        )

        hi = (
            client_summary[
                "standalone_ci_high"
            ].to_numpy()
        )

    else:

        y = (
            client_summary[
                "pftl_mean"
            ].to_numpy()
        )

        lo = (
            client_summary[
                "pftl_ci_low"
            ].to_numpy()
        )

        hi = (
            client_summary[
                "pftl_ci_high"
            ].to_numpy()
        )


    yerr = np.vstack(
        [
            y - lo,
            hi - y
        ]
    )


    plt.bar(

        x
        + (
            j - 0.5
        )
        * width,

        y,

        width=width,

        label=method
    )


    plt.errorbar(

        x
        + (
            j - 0.5
        )
        * width,

        y,

        yerr=yerr,

        fmt="none",

        capsize=3
    )


plt.xticks(

    x,

    [
        f"C{i}"
        for i
        in range(
            1,
            10
        )
    ]
)


plt.xlabel(
    "Client"
)


plt.ylabel(
    "Test Macro-F1"
)


plt.title(
    "Standalone vs PFTL test Macro-F1 across seeds"
)


plt.legend()


savefig(
    "01_macro_f1_by_client_95ci.png"
)


# ============================================================
# FIGURE 2
# DELTA FINAL TEST F1
# ============================================================

y = (
    client_summary[
        "delta_mean"
    ].to_numpy()
)


lo = (
    client_summary[
        "delta_ci_low"
    ].to_numpy()
)


hi = (
    client_summary[
        "delta_ci_high"
    ].to_numpy()
)


yerr = np.vstack(
    [
        y - lo,
        hi - y
    ]
)


plt.figure(
    figsize=(
        11,
        6
    )
)


plt.bar(
    x,
    y
)


plt.errorbar(

    x,
    y,

    yerr=yerr,

    fmt="none",

    capsize=3
)


plt.axhline(
    0,
    linewidth=1
)


plt.xticks(

    x,

    [
        f"C{i}"
        for i
        in range(
            1,
            10
        )
    ]
)


plt.xlabel(
    "Client"
)


plt.ylabel(
    "Delta Macro-F1 (PFTL - Standalone)"
)


plt.title(
    "Paired PFTL transfer effect across seeds"
)


savefig(
    "02_delta_macro_f1_by_client_95ci.png"
)


# ============================================================
# FIGURE 3
# GATE ACCEPTANCE
# ============================================================

y = (

    client_gate_summary[
        "gate_acceptance_mean"
    ]

    .to_numpy()

    * 100
)


lo = (

    client_gate_summary[
        "gate_acceptance_ci_low"
    ]

    .to_numpy()

    * 100
)


hi = (

    client_gate_summary[
        "gate_acceptance_ci_high"
    ]

    .to_numpy()

    * 100
)


yerr = np.vstack(
    [
        y - lo,
        hi - y
    ]
)


plt.figure(
    figsize=(
        11,
        6
    )
)


plt.bar(
    x,
    y
)


plt.errorbar(

    x,
    y,

    yerr=yerr,

    fmt="none",

    capsize=3
)


plt.xticks(

    x,

    [
        f"C{i}"
        for i
        in range(
            1,
            10
        )
    ]
)


plt.xlabel(
    "Client"
)


plt.ylabel(
    "Gate acceptance (%)"
)


plt.title(
    "PFTL validation-gate acceptance across seeds"
)


savefig(
    "05_gate_acceptance_by_client_95ci.png"
)


# ============================================================
# FIGURE 4
# FINAL GAMMA
# ============================================================

y = (

    client_gate_summary[
        "final_gamma_mean"
    ]

    .to_numpy()
)


lo = (

    client_gate_summary[
        "final_gamma_ci_low"
    ]

    .to_numpy()
)


hi = (

    client_gate_summary[
        "final_gamma_ci_high"
    ]

    .to_numpy()
)


yerr = np.vstack(
    [
        y - lo,
        hi - y
    ]
)


plt.figure(
    figsize=(
        11,
        6
    )
)


plt.bar(
    x,
    y
)


plt.errorbar(

    x,
    y,

    yerr=yerr,

    fmt="none",

    capsize=3
)


plt.xticks(

    x,

    [
        f"C{i}"
        for i
        in range(
            1,
            10
        )
    ]
)


plt.xlabel(
    "Client"
)


plt.ylabel(
    "Final global gamma"
)


plt.title(
    "Final PFTL global mixing weight across seeds"
)


savefig(
    "06_final_gamma_by_client_95ci.png"
)


# ============================================================
# FIGURE 5
# HARMFUL-CANDIDATE REJECTION
# ============================================================

y = (

    client_gate_summary[
        "harmful_rejection_mean"
    ]

    .to_numpy()

    * 100
)


lo = (

    client_gate_summary[
        "harmful_rejection_ci_low"
    ]

    .to_numpy()

    * 100
)


hi = (

    client_gate_summary[
        "harmful_rejection_ci_high"
    ]

    .to_numpy()

    * 100
)


yerr = np.vstack(
    [
        y - lo,
        hi - y
    ]
)


plt.figure(
    figsize=(
        11,
        6
    )
)


plt.bar(
    x,
    y
)


plt.errorbar(

    x,
    y,

    yerr=yerr,

    fmt="none",

    capsize=3
)


plt.xticks(

    x,

    [
        f"C{i}"
        for i
        in range(
            1,
            10
        )
    ]
)


plt.xlabel(
    "Client"
)


plt.ylabel(
    "Harmful candidate rejection (%)"
)


plt.title(
    "PFTL rejection of harmful collaborative candidates"
)


savefig(
    "07_harmful_rejection_by_client_95ci.png"
)


# ============================================================
# FIGURE 6
# BENEFICIAL-CANDIDATE ACCEPTANCE
# ============================================================

y = (

    client_gate_summary[
        "beneficial_acceptance_mean"
    ]

    .to_numpy()

    * 100
)


lo = (

    client_gate_summary[
        "beneficial_acceptance_ci_low"
    ]

    .to_numpy()

    * 100
)


hi = (

    client_gate_summary[
        "beneficial_acceptance_ci_high"
    ]

    .to_numpy()

    * 100
)


yerr = np.vstack(
    [
        y - lo,
        hi - y
    ]
)


plt.figure(
    figsize=(
        11,
        6
    )
)


plt.bar(
    x,
    y
)


plt.errorbar(

    x,
    y,

    yerr=yerr,

    fmt="none",

    capsize=3
)


plt.xticks(

    x,

    [
        f"C{i}"
        for i
        in range(
            1,
            10
        )
    ]
)


plt.xlabel(
    "Client"
)


plt.ylabel(
    "Beneficial candidate acceptance (%)"
)


plt.title(
    "PFTL acceptance of beneficial collaborative candidates"
)


savefig(
    "08_beneficial_acceptance_by_client_95ci.png"
)


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "FINAL-TEST NEGATIVE-TRANSFER ANALYSIS"
)

print(
    "=" * 78
)


for column in [

    "standalone",

    "pftl",

    "delta",
]:

    mean, sd, lo, hi = ci95(

        overall_seed[
            column
        ]
    )


    print(

        f"{column:12s}: "

        f"mean={mean:.6f}, "

        f"SD={sd:.6f}, "

        f"95% CI=["
        f"{lo:.6f}, "
        f"{hi:.6f}]"
    )


wins = int(

    (
        paired[
            "delta_test_macro_f1"
        ] > 0
    ).sum()
)


losses = int(

    (
        paired[
            "delta_test_macro_f1"
        ] < 0
    ).sum()
)


ties = int(

    (
        paired[
            "delta_test_macro_f1"
        ] == 0
    ).sum()
)


print(
    "\nClient-seed outcomes:"
)


print(

    f"  Positive transfer : "

    f"{wins}/{len(paired)} "

    f"({100 * wins / len(paired):.2f}%)"
)


print(

    f"  Negative transfer : "

    f"{losses}/{len(paired)} "

    f"({100 * losses / len(paired):.2f}%)"
)


print(

    f"  Ties              : "

    f"{ties}/{len(paired)}"
)


print(
    "\nStatistical tests:"
)


print(

    f"  Paired t-test p   = "
    f"{t_p:.6f}"
)


print(

    f"  Wilcoxon p        = "
    f"{w_p:.6f}"
)


print(

    f"  Shapiro delta p   = "
    f"{shapiro_p:.6f}"
)


print(

    f"  Cohen's dz        = "
    f"{dz:.6f}"
)


# ============================================================
# GATE CONSOLE SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "VALIDATION-GATE EFFECTIVENESS"
)

print(
    "=" * 78
)


print(

    f"Seeds analyzed:              "

    f"{gate_seed['seed'].nunique()}/10"
)


print(

    f"Total client-rounds:         "

    f"{int(gate_seed['total_rounds'].sum())}"
)


print(

    f"Total accepted rounds:       "

    f"{int(gate_seed['accepted_rounds'].sum())}"
)


print(

    f"Total rejected rounds:       "

    f"{int(gate_seed['rejected_rounds'].sum())}"
)


print(

    f"Total harmful candidates:    "

    f"{int(gate_seed['harmful_rounds'].sum())}"
)


print(

    f"Total harmful rejected:      "

    f"{int(gate_seed['harmful_rejected'].sum())}"
)


print(

    f"Total harmful accepted:      "

    f"{int(gate_seed['harmful_accepted'].sum())}"
)


print(

    f"Total beneficial candidates: "

    f"{int(gate_seed['beneficial_rounds'].sum())}"
)


print(

    f"Total beneficial accepted:   "

    f"{int(gate_seed['beneficial_accepted'].sum())}"
)


print(

    f"Total beneficial rejected:   "

    f"{int(gate_seed['beneficial_rejected'].sum())}"
)


print()


for metric in gate_metrics:


    mean, sd, lo, hi = ci95(

        gate_seed[
            metric
        ]
    )


    print(

        f"{metric:30s}: "

        f"{mean * 100:.2f}% "

        f"(SD={sd * 100:.2f}%, "

        f"95% CI=["

        f"{lo * 100:.2f}%, "

        f"{hi * 100:.2f}%])"
    )


# ============================================================
# PER-CLIENT GATE SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "PER-CLIENT GATE SUMMARY"
)

print(
    "=" * 78
)


for _, row in (
    client_gate_summary
    .iterrows()
):


    print(

        f"{row['client_id']:8s} "

        f"{row['architecture']:12s} | "

        f"accept="

        f"{row['gate_acceptance_mean'] * 100:6.2f}% | "

        f"harmful reject="

        f"{row['harmful_rejection_mean'] * 100:6.2f}% | "

        f"beneficial accept="

        f"{row['beneficial_acceptance_mean'] * 100:6.2f}% | "

        f"final gamma="

        f"{row['final_gamma_mean']:.4f}"
    )


# ============================================================
# COVERAGE
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "SEED COVERAGE"
)

print(
    "=" * 78
)


print(
    coverage.to_string(
        index=False
    )
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    "ANALYSIS COMPLETE"
)

print(
    "=" * 78
)


print(
    f"Output directory: {OUT_DIR}"
)


print(
    f"Standalone final rows: "
    f"{len(standalone)}/{EXPECTED_ROWS}"
)


print(
    f"PFTL final rows:       "
    f"{len(pftl)}/{EXPECTED_ROWS}"
)


print(
    f"Paired rows:           "
    f"{len(paired)}/{EXPECTED_ROWS}"
)


print(
    "\nImportant CSV outputs:"
)


for filename in [

    "paired_comparison.csv",

    "client_summary.csv",

    "overall_seed_summary.csv",

    "statistical_tests.csv",

    "pftl_gate_round_master.csv",

    "pftl_gate_summary.csv",

    "gate_effectiveness_by_seed.csv",

    "gate_effectiveness_statistics.csv",

    "gate_effectiveness_by_client.csv",

    "seed_coverage.csv",
]:

    print(
        f"  {filename}"
    )


print(
    "\nImportant figures:"
)


for filename in [

    "01_macro_f1_by_client_95ci.png",

    "02_delta_macro_f1_by_client_95ci.png",

    "05_gate_acceptance_by_client_95ci.png",

    "06_final_gamma_by_client_95ci.png",

    "07_harmful_rejection_by_client_95ci.png",

    "08_beneficial_acceptance_by_client_95ci.png",
]:

    print(
        f"  figures/{filename}"
    )


print(
    "=" * 78
)