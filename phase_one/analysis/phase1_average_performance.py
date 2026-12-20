import os
import pandas as pd
import numpy as np

# ============================================================
# FILES
# ============================================================

BASE = "/Users/azizahalq/Desktop/PFTL/phase_one/analysis"

FILE = os.path.join(
    BASE,
    "all_methods_analysis.csv"
)

OUTPUT = os.path.join(
    BASE,
    "phase1_average_performance.csv"
)

# ============================================================
# READ DATA
# ============================================================

if not os.path.exists(FILE):
    raise FileNotFoundError(
        f"Input file not found:\n{FILE}"
    )

df = pd.read_csv(FILE)

print("=" * 90)
print("INPUT DATA")
print("=" * 90)

print(f"\nFile: {FILE}")
print(f"Total rows: {len(df)}")

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# STANDARDIZE METHOD / CLIENT
# ============================================================

if "method" not in df.columns:
    if "Method_Read" in df.columns:
        df["method"] = df["Method_Read"]
    else:
        raise ValueError("Method column not found.")

if "client" not in df.columns:
    if "Client_Read" in df.columns:
        df["client"] = df["Client_Read"]
    else:
        raise ValueError("Client column not found.")


# ============================================================
# STANDARDIZE MACRO PRECISION
# ============================================================

if "Macro_Precision" not in df.columns:

    possible = [
        "macro_precision",
        "precision_macro",
        "prec_macro"
    ]

    for col in possible:
        if col in df.columns:
            df["Macro_Precision"] = df[col]
            break


# ============================================================
# STANDARDIZE MACRO RECALL
# ============================================================

if "Macro_Recall" not in df.columns:

    possible = [
        "macro_recall",
        "recall_macro",
        "rec_macro"
    ]

    for col in possible:
        if col in df.columns:
            df["Macro_Recall"] = df[col]
            break


# ============================================================
# STANDARDIZE MACRO F1
# ============================================================

if "Macro_F1" not in df.columns:

    possible = [
        "macro_f1",
        "f1_macro"
    ]

    for col in possible:
        if col in df.columns:
            df["Macro_F1"] = df[col]
            break


# ============================================================
# STANDARDIZE WEIGHTED F1
# ============================================================

if "Weighted_F1" not in df.columns:

    possible = [
        "weighted_f1",
        "f1_weighted",
        "weighted_f1_score"
    ]

    for col in possible:
        if col in df.columns:
            df["Weighted_F1"] = df[col]
            break


# ============================================================
# METHODS / CLIENTS
# ============================================================

methods = [
    "Standalone",
    "FedAvg",
    "FedClassAvg",
    "FedPer",
    "PFTL",
    "FedBN",
    "FedProx"
]

clients = [
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6"
]

metrics = [
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Weighted_F1"
]


# ============================================================
# CONVERT METRICS TO NUMERIC
# ============================================================

for metric in metrics:

    if metric in df.columns:

        df[metric] = pd.to_numeric(
            df[metric],
            errors="coerce"
        )


# ============================================================
# CHECK AVAILABLE METRICS
# ============================================================

available_metrics = [
    metric
    for metric in metrics
    if metric in df.columns
]

missing_metrics = [
    metric
    for metric in metrics
    if metric not in df.columns
]

print("\nAvailable metrics:")
print(available_metrics)

if missing_metrics:

    print("\nWARNING - missing metrics:")
    print(missing_metrics)


# ============================================================
# CHECK NUMBER OF SEEDS
# ============================================================

print("\n" + "=" * 90)
print("SEED COUNTS")
print("=" * 90)

seed_counts = (
    df
    .groupby(["method", "client"])["seed"]
    .nunique()
    .unstack(fill_value=0)
)

# Make sure all expected methods/clients appear
seed_counts = seed_counts.reindex(
    index=methods,
    columns=clients,
    fill_value=0
)

print(seed_counts)


# ============================================================
# CHECK DUPLICATE SEEDS
# ============================================================

duplicates = df.duplicated(
    subset=[
        "method",
        "client",
        "seed"
    ],
    keep=False
)

if duplicates.any():

    print("\nWARNING: Duplicate seed rows found!")

    print(
        df.loc[
            duplicates,
            ["method", "client", "seed"]
        ]
        .sort_values(
            ["method", "client", "seed"]
        )
        .to_string(index=False)
    )

else:

    print("\nNo duplicate method/client/seed rows.")


# ============================================================
# CALCULATE MEANS
# ============================================================

rows = []

for client in clients:

    for method in methods:

        temp = df[
            (df["client"] == client) &
            (df["method"] == method)
        ].copy()

        row = {
            "Client": client,
            "Method": method,
            "N": len(temp)
        }

        for metric in available_metrics:

            value = temp[metric].mean()

            if pd.notna(value):

                # Convert 0-1 metric to percentage
                if value <= 1:
                    value = value * 100

                row[metric] = value

            else:

                row[metric] = np.nan

        rows.append(row)


# ============================================================
# CREATE SUMMARY TABLE
# ============================================================

summary = pd.DataFrame(rows)

summary = summary.rename(
    columns={
        "Macro_Precision": "Macro-P",
        "Macro_Recall": "Macro-R",
        "Macro_F1": "Macro-F1",
        "Weighted_F1": "Weighted-F1"
    }
)


# ============================================================
# PRINT RESULTS
# ============================================================

pd.set_option(
    "display.max_rows",
    None
)

pd.set_option(
    "display.max_columns",
    None
)

pd.set_option(
    "display.width",
    200
)

print("\n" + "=" * 90)
print("PHASE ONE - AVERAGE PERFORMANCE")
print("=" * 90)

print(
    summary
    .round(3)
    .to_string(index=False)
)


# ============================================================
# SAVE SUMMARY CSV
# ============================================================

summary.to_csv(
    OUTPUT,
    index=False
)

print("\n" + "=" * 90)
print("SAVED")
print("=" * 90)

print(OUTPUT)


# ============================================================
# SHOW BEST METHOD FOR EACH CLIENT / METRIC
# ============================================================

print("\n" + "=" * 90)
print("BEST METHOD FOR EACH CLIENT")
print("=" * 90)

result_metrics = [
    metric
    for metric in [
        "Macro-P",
        "Macro-R",
        "Macro-F1",
        "Weighted-F1"
    ]
    if metric in summary.columns
]

for client in clients:

    temp = summary[
        summary["Client"] == client
    ].copy()

    print(f"\n{client}")

    for metric in result_metrics:

        valid = temp.dropna(
            subset=[metric]
        )

        if len(valid) == 0:
            print(
                f"  {metric:12s}: NO DATA"
            )
            continue

        best_index = valid[
            metric
        ].idxmax()

        best_method = summary.loc[
            best_index,
            "Method"
        ]

        best_value = summary.loc[
            best_index,
            metric
        ]

        print(
            f"  {metric:12s}: "
            f"{best_method:12s} "
            f"{best_value:.3f}%"
        )


# ============================================================
# FINAL CHECK
# ============================================================

print("\n" + "=" * 90)
print("FINAL CHECK")
print("=" * 90)

problems = []

for client in clients:

    for method in methods:

        temp = df[
            (df["client"] == client) &
            (df["method"] == method)
        ]

        n_unique = temp["seed"].nunique()

        if n_unique != 30:

            problems.append(
                (
                    client,
                    method,
                    n_unique
                )
            )


if not problems:

    print(
        "\nAll 5 methods × 6 clients "
        "contain exactly 30 unique seeds."
    )

    print(
        "Dataset is ready for the "
        "30-seed Phase One comparison."
    )

else:

    print(
        "\nWARNING: These groups do not "
        "contain exactly 30 seeds:"
    )

    for client, method, n in problems:

        print(
            f"  {client:3s} | "
            f"{method:12s} | "
            f"{n} seeds"
        )