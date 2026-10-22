import os
import pandas as pd
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

BASE = "/Users/azizahalq/Desktop/PFTL_Binary"

EXPECTED_CLIENTS = 6
EXPECTED_METHODS = 6
EXPECTED_SEEDS = 30

EXPECTED_TOTAL = (
    EXPECTED_CLIENTS
    * EXPECTED_METHODS
    * EXPECTED_SEEDS
)

# These are the metrics required for the Phase One
# statistical analysis.
REQUIRED_STATS_METRICS = [
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

ALL_METRICS = [
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Weighted_F1",
    "Accuracy"
]


# ============================================================
# METHOD DIRECTORIES
# ============================================================

METHODS = {
    "Standalone": os.path.join(
        BASE,
        "logs/standalone"
    ),

    "FedAvg": os.path.join(
        BASE,
        "FedAvg_codes/logs/fedavg_full_model"
    ),

    "FedClassAvg": os.path.join(
        BASE,
        "FedClassAvg_codes/logs/fedclassavg_clf_only"
    ),

    "FedPer": os.path.join(
        BASE,
        "Fedper_codes/logs/fedper_share_all_except_clf"
    ),

    "FedRep": os.path.join(
        BASE,
        "FedRep_codes/logs/fedrep_repr_shared_head_private"
    ),

    "PFTL": os.path.join(
        BASE,
        "pftl_codes/logs/pftl"
    ),
}


# ============================================================
# METHOD ORDER
# ============================================================

METHOD_ORDER = {
    "Standalone": 0,
    "FedAvg": 1,
    "FedClassAvg": 2,
    "FedPer": 3,
    "FedRep": 4,
    "PFTL": 5
}


# ============================================================
# GET FILE PATH
# ============================================================

def get_file(method, client):

    if method == "Standalone":

        filename = (
            f"client{client}_"
            f"30seeds_final_test_metrics.csv"
        )

    elif method == "FedAvg":

        filename = (
            f"client{client}_"
            f"FedAvg_30seeds_final.csv"
        )

    elif method == "FedClassAvg":

        filename = (
            f"client{client}_"
            f"FedClassAvg_30seeds_final.csv"
        )

    elif method == "FedPer":

        filename = (
            f"client{client}_"
            f"FedPer_30seeds_final.csv"
        )

    elif method == "FedRep":

        filename = (
            f"client{client}_"
            f"FedRep_30seeds_final.csv"
        )

    elif method == "PFTL":

        filename = (
            f"client{client}_"
            f"PFTL_30seeds_final.csv"
        )

    else:

        raise ValueError(
            f"Unknown method: {method}"
        )

    return os.path.join(
        METHODS[method],
        filename
    )


# ============================================================
# NORMALIZE COLUMN NAME
# ============================================================

def normalize_name(name):

    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(".", "_")
    )


# ============================================================
# FIND COLUMN
# ============================================================

def find_column(df, candidates):

    # --------------------------------------------------------
    # First try exact column names
    # --------------------------------------------------------

    for candidate in candidates:

        if candidate in df.columns:

            return candidate

    # --------------------------------------------------------
    # Then try normalized names
    # --------------------------------------------------------

    normalized_columns = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:

        normalized_candidate = (
            normalize_name(candidate)
        )

        if (
            normalized_candidate
            in normalized_columns
        ):

            return normalized_columns[
                normalized_candidate
            ]

    return None


# ============================================================
# POSSIBLE COLUMN NAMES
# ============================================================

SEED_CANDIDATES = [
    "seed",
    "Seed",
    "SEED",
    "random_seed",
    "Random_Seed",
    "random_state"
]

MACRO_PRECISION_CANDIDATES = [
    "Macro_Precision",
    "macro_precision",
    "precision_macro",
    "prec_macro",
    "macro_prec",
    "MacroPrecision",
    "macroPrecision",
    "test_macro_precision",
    "test_precision_macro",
    "test_macro_prec",
    "macro_precision_score",
    "precision"
]

MACRO_RECALL_CANDIDATES = [
    "Macro_Recall",
    "macro_recall",
    "recall_macro",
    "rec_macro",
    "macro_rec",
    "MacroRecall",
    "macroRecall",
    "test_macro_recall",
    "test_recall_macro",
    "test_macro_rec",
    "macro_recall_score",
    "recall"
]

MACRO_F1_CANDIDATES = [
    "Macro_F1",
    "macro_f1",
    "f1_macro",
    "macro_f1_score",
    "MacroF1",
    "macroF1",
    "test_macro_f1",
    "test_f1_macro",
    "f1"
]

WEIGHTED_F1_CANDIDATES = [
    "Weighted_F1",
    "weighted_f1",
    "f1_weighted",
    "weighted_f1_score",
    "WeightedF1",
    "weightedF1",
    "test_weighted_f1",
    "test_f1_weighted"
]

ACCURACY_CANDIDATES = [
    "Accuracy",
    "accuracy",
    "acc",
    "test_accuracy",
    "test_acc"
]


# ============================================================
# READ ONE RESULT FILE
# ============================================================

def read_result_file(
    method,
    client,
    path
):

    print("\n" + "=" * 80)
    print(
        f"{method} | CLIENT {client}"
    )
    print("=" * 80)

    print("\nFile:")
    print(path)

    # --------------------------------------------------------
    # CHECK FILE
    # --------------------------------------------------------

    if not os.path.exists(path):

        print(
            "\nERROR: FILE NOT FOUND"
        )

        return None

    # --------------------------------------------------------
    # READ CSV
    # --------------------------------------------------------

    try:

        source = pd.read_csv(path)

    except Exception as e:

        print(
            "\nERROR READING CSV:"
        )

        print(e)

        return None

    print(
        f"\nRows: {len(source)}"
    )

    print(
        "\nOriginal columns:"
    )

    for column in source.columns:

        print(
            f"  - {repr(column)}"
        )

    # --------------------------------------------------------
    # FIND SEED
    # --------------------------------------------------------

    seed_col = find_column(
        source,
        SEED_CANDIDATES
    )

    if seed_col is None:

        print(
            "\nERROR: SEED COLUMN "
            "NOT FOUND"
        )

        return None

    # --------------------------------------------------------
    # FIND METRICS
    # --------------------------------------------------------

    precision_col = find_column(
        source,
        MACRO_PRECISION_CANDIDATES
    )

    recall_col = find_column(
        source,
        MACRO_RECALL_CANDIDATES
    )

    macro_f1_col = find_column(
        source,
        MACRO_F1_CANDIDATES
    )

    weighted_f1_col = find_column(
        source,
        WEIGHTED_F1_CANDIDATES
    )

    accuracy_col = find_column(
        source,
        ACCURACY_CANDIDATES
    )

    # --------------------------------------------------------
    # REPORT MAPPING
    # --------------------------------------------------------

    print(
        "\nDetected column mapping:"
    )

    print(
        f"  Seed            <- "
        f"{seed_col}"
    )

    print(
        f"  Macro_Precision <- "
        f"{precision_col}"
    )

    print(
        f"  Macro_Recall    <- "
        f"{recall_col}"
    )

    print(
        f"  Macro_F1        <- "
        f"{macro_f1_col}"
    )

    print(
        f"  Weighted_F1     <- "
        f"{weighted_f1_col}"
    )

    print(
        f"  Accuracy        <- "
        f"{accuracy_col}"
    )

    # --------------------------------------------------------
    # CREATE CLEAN FILE
    # --------------------------------------------------------

    clean = pd.DataFrame()

    clean["Method"] = (
        [method] * len(source)
    )

    clean["Client"] = (
        [f"C{client}"] * len(source)
    )

    clean["Seed"] = pd.to_numeric(
        source[seed_col],
        errors="coerce"
    )

    # --------------------------------------------------------
    # MACRO PRECISION
    # --------------------------------------------------------

    if precision_col is not None:

        clean["Macro_Precision"] = (
            pd.to_numeric(
                source[precision_col],
                errors="coerce"
            )
        )

    else:

        clean["Macro_Precision"] = (
            np.nan
        )

        print(
            "\nWARNING: Macro_Precision "
            "was not found."
        )

    # --------------------------------------------------------
    # MACRO RECALL
    # --------------------------------------------------------

    if recall_col is not None:

        clean["Macro_Recall"] = (
            pd.to_numeric(
                source[recall_col],
                errors="coerce"
            )
        )

    else:

        clean["Macro_Recall"] = (
            np.nan
        )

        print(
            "\nWARNING: Macro_Recall "
            "was not found."
        )

    # --------------------------------------------------------
    # MACRO F1
    # --------------------------------------------------------

    if macro_f1_col is not None:

        clean["Macro_F1"] = (
            pd.to_numeric(
                source[macro_f1_col],
                errors="coerce"
            )
        )

    else:

        clean["Macro_F1"] = (
            np.nan
        )

        print(
            "\nWARNING: Macro_F1 "
            "was not found."
        )

    # --------------------------------------------------------
    # WEIGHTED F1
    # --------------------------------------------------------

    if weighted_f1_col is not None:

        clean["Weighted_F1"] = (
            pd.to_numeric(
                source[
                    weighted_f1_col
                ],
                errors="coerce"
            )
        )

    else:

        clean["Weighted_F1"] = (
            np.nan
        )

        print(
            "\nWARNING: Weighted_F1 "
            "was not found."
        )

    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    if accuracy_col is not None:

        clean["Accuracy"] = (
            pd.to_numeric(
                source[accuracy_col],
                errors="coerce"
            )
        )

    else:

        clean["Accuracy"] = (
            np.nan
        )

        print(
            "\nWARNING: Accuracy "
            "was not found."
        )

    # --------------------------------------------------------
    # FILE VALIDATION
    # --------------------------------------------------------

    print(
        "\nClean rows:",
        len(clean)
    )

    print(
        "Unique seeds:",
        clean["Seed"].nunique()
    )

    print(
        "Missing seeds:",
        clean["Seed"].isna().sum()
    )

    print(
        "\nMissing metric values:"
    )

    for metric in ALL_METRICS:

        print(
            f"  {metric:20s}: "
            f"{clean[metric].isna().sum()}"
        )

    # --------------------------------------------------------
    # PRINT FIRST FEW CLEAN ROWS
    # --------------------------------------------------------

    print(
        "\nFirst 3 standardized rows:"
    )

    print(
        clean.head(3).to_string(
            index=False
        )
    )

    return clean


# ============================================================
# READ ALL RESULTS
# ============================================================

all_results = []

missing_files = []

for method in METHOD_ORDER:

    for client in range(
        1,
        EXPECTED_CLIENTS + 1
    ):

        path = get_file(
            method,
            client
        )

        result = read_result_file(
            method,
            client,
            path
        )

        if result is None:

            missing_files.append(
                {
                    "Method": method,
                    "Client": f"C{client}",
                    "Path": path
                }
            )

        else:

            all_results.append(
                result
            )


# ============================================================
# CHECK WHETHER ANY FILES FAILED
# ============================================================

if missing_files:

    print("\n" + "=" * 80)
    print("FILES THAT COULD NOT BE READ")
    print("=" * 80)

    for item in missing_files:

        print(
            f"\n{item['Method']} "
            f"{item['Client']}"
        )

        print(
            item["Path"]
        )


# ============================================================
# COMBINE RESULTS
# ============================================================

if not all_results:

    raise ValueError(
        "No result files were successfully read."
    )

combined = pd.concat(
    all_results,
    ignore_index=True
)


# ============================================================
# SORT
# ============================================================

combined["_Method_Order"] = (
    combined["Method"].map(
        METHOD_ORDER
    )
)

combined["_Client_Order"] = (
    combined["Client"]
    .str.replace(
        "C",
        "",
        regex=False
    )
    .astype(int)
)

combined = combined.sort_values(
    [
        "_Client_Order",
        "_Method_Order",
        "Seed"
    ]
)

combined = combined.drop(
    columns=[
        "_Method_Order",
        "_Client_Order"
    ]
)

combined = combined.reset_index(
    drop=True
)


# ============================================================
# OVERALL VALIDATION
# ============================================================

print("\n\n" + "=" * 80)
print("OVERALL DATASET VALIDATION")
print("=" * 80)

print(
    f"\nExpected total rows: "
    f"{EXPECTED_TOTAL}"
)

print(
    f"Actual total rows:   "
    f"{len(combined)}"
)


# ============================================================
# ROW COUNTS
# ============================================================

print(
    "\nRows per Method / Client:"
)

row_counts = (
    combined
    .groupby(
        [
            "Method",
            "Client"
        ]
    )
    .size()
    .unstack(
        fill_value=0
    )
)

row_counts = row_counts.reindex(
    METHOD_ORDER.keys()
)

print(row_counts)


# ============================================================
# UNIQUE SEED COUNTS
# ============================================================

print(
    "\nUnique seeds per Method / Client:"
)

seed_counts = (
    combined
    .groupby(
        [
            "Method",
            "Client"
        ]
    )["Seed"]
    .nunique()
    .unstack(
        fill_value=0
    )
)

seed_counts = seed_counts.reindex(
    METHOD_ORDER.keys()
)

print(seed_counts)


# ============================================================
# DUPLICATE CHECK
# ============================================================

duplicates = combined.duplicated(
    subset=[
        "Method",
        "Client",
        "Seed"
    ],
    keep=False
)

duplicate_count = (
    duplicates.sum()
)

print(
    f"\nDuplicate "
    f"Method/Client/Seed rows: "
    f"{duplicate_count}"
)

if duplicate_count > 0:

    print(
        combined.loc[
            duplicates,
            [
                "Method",
                "Client",
                "Seed"
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# MATCHED-SEED CHECK
# ============================================================

print("\n" + "=" * 80)
print("MATCHED-SEED CHECK")
print("=" * 80)

matched_seed_ok = True

for client in range(
    1,
    EXPECTED_CLIENTS + 1
):

    client_name = f"C{client}"

    reference_seeds = set(
        combined[
            (combined["Method"] == "Standalone")
            &
            (combined["Client"] == client_name)
        ]["Seed"]
    )

    for method in METHOD_ORDER:

        method_seeds = set(
            combined[
                (combined["Method"] == method)
                &
                (combined["Client"] == client_name)
            ]["Seed"]
        )

        if method_seeds != reference_seeds:

            matched_seed_ok = False

            missing_seeds = (
                reference_seeds
                -
                method_seeds
            )

            extra_seeds = (
                method_seeds
                -
                reference_seeds
            )

            print(
                f"\nMismatch: "
                f"{method} | {client_name}"
            )

            print(
                "Missing:",
                sorted(missing_seeds)
            )

            print(
                "Extra:",
                sorted(extra_seeds)
            )

if matched_seed_ok:

    print(
        "\nPASS: All six methods use "
        "the same matched seeds."
    )

else:

    print(
        "\nFAIL: Seed mismatch found."
    )


# ============================================================
# MISSING VALUES
# ============================================================

print("\n" + "=" * 80)
print("MISSING METRIC VALUES")
print("=" * 80)

for metric in ALL_METRICS:

    missing_count = (
        combined[metric]
        .isna()
        .sum()
    )

    print(
        f"{metric:20s}: "
        f"{missing_count}"
    )


# ============================================================
# MISSING VALUES BY METHOD / CLIENT
# ============================================================

print("\n" + "=" * 80)
print("MISSING VALUES BY METHOD / CLIENT")
print("=" * 80)

for metric in ALL_METRICS:

    missing_table = (
        combined
        .assign(
            Missing=
            combined[metric].isna()
        )
        .groupby(
            [
                "Method",
                "Client"
            ]
        )["Missing"]
        .sum()
        .unstack(
            fill_value=0
        )
    )

    missing_table = (
        missing_table.reindex(
            METHOD_ORDER.keys()
        )
    )

    if (
        missing_table
        .to_numpy()
        .sum()
        > 0
    ):

        print(
            f"\n{metric}:"
        )

        print(
            missing_table
        )


# ============================================================
# SPECIAL FEDREP CHECK
# ============================================================

print("\n" + "=" * 80)
print("FEDREP CHECK")
print("=" * 80)

fedrep = combined[
    combined["Method"]
    ==
    "FedRep"
].copy()

print(
    f"\nFedRep total rows: "
    f"{len(fedrep)}"
)

print(
    "\nFedRep rows per client:"
)

print(
    fedrep
    .groupby("Client")
    .size()
)

print(
    "\nFedRep missing values:"
)

for metric in ALL_METRICS:

    print(
        f"{metric:20s}: "
        f"{fedrep[metric].isna().sum()}"
    )


# ============================================================
# REQUIRED STATISTICAL METRICS CHECK
# ============================================================

required_missing = {}

for metric in REQUIRED_STATS_METRICS:

    n_missing = (
        combined[metric]
        .isna()
        .sum()
    )

    required_missing[
        metric
    ] = n_missing


# ============================================================
# FINAL CHECKS
# ============================================================

row_check = (
    len(combined)
    ==
    EXPECTED_TOTAL
)

method_check = (
    combined["Method"].nunique()
    ==
    EXPECTED_METHODS
)

client_check = (
    combined["Client"].nunique()
    ==
    EXPECTED_CLIENTS
)

seed_count_check = (
    len(seed_counts) == EXPECTED_METHODS
    and
    seed_counts.shape[1] == EXPECTED_CLIENTS
    and
    (seed_counts == EXPECTED_SEEDS)
    .all()
    .all()
)

duplicate_check = (
    duplicate_count == 0
)

required_metric_check = all(
    count == 0
    for count
    in required_missing.values()
)


# ============================================================
# SAVE OUTPUT
# ============================================================

OUTPUT = os.path.join(
    BASE,
    "all_methods_analysis.csv"
)

combined.to_csv(
    OUTPUT,
    index=False
)


# ============================================================
# SAVE A SECOND BACKUP COPY
# ============================================================

BACKUP_OUTPUT = os.path.join(
    BASE,
    "all_methods_analysis_6methods_backup.csv"
)

combined.to_csv(
    BACKUP_OUTPUT,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("FINAL VALIDATION")
print("=" * 80)

print(
    "\nRow count:",
    "PASS"
    if row_check
    else "FAIL"
)

print(
    "Six methods:",
    "PASS"
    if method_check
    else "FAIL"
)

print(
    "Six clients:",
    "PASS"
    if client_check
    else "FAIL"
)

print(
    "30 seeds/client/method:",
    "PASS"
    if seed_count_check
    else "FAIL"
)

print(
    "No duplicates:",
    "PASS"
    if duplicate_check
    else "FAIL"
)

print(
    "Matched seeds:",
    "PASS"
    if matched_seed_ok
    else "FAIL"
)

print(
    "Macro_Precision complete:",
    "PASS"
    if required_missing[
        "Macro_Precision"
    ] == 0
    else "FAIL"
)

print(
    "Macro_Recall complete:",
    "PASS"
    if required_missing[
        "Macro_Recall"
    ] == 0
    else "FAIL"
)

print(
    "Macro_F1 complete:",
    "PASS"
    if required_missing[
        "Macro_F1"
    ] == 0
    else "FAIL"
)


# ============================================================
# READY / NOT READY
# ============================================================

all_checks_pass = (
    row_check
    and
    method_check
    and
    client_check
    and
    seed_count_check
    and
    duplicate_check
    and
    matched_seed_ok
    and
    required_metric_check
)

if all_checks_pass:

    print("\n" + "=" * 80)

    print(
        "FINAL RESULT: DATASET IS READY "
        "FOR STATISTICAL ANALYSIS"
    )

    print("=" * 80)

    print(
        "\n6 methods x "
        "6 clients x "
        "30 paired seeds "
        "= 1080 rows"
    )

    print(
        "\nMain output:"
    )

    print(
        OUTPUT
    )

    print(
        "\nBackup:"
    )

    print(
        BACKUP_OUTPUT
    )

else:

    print("\n" + "=" * 80)

    print(
        "FINAL RESULT: DATASET IS NOT "
        "READY FOR STATISTICAL ANALYSIS"
    )

    print("=" * 80)

    print(
        "\nCheck the warnings above."
    )

    print(
        "\nThe output was still saved so "
        "you can inspect the problematic rows:"
    )

    print(
        OUTPUT
    )