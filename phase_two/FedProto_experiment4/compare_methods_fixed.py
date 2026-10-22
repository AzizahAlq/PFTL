#!/usr/bin/env python3
import os
import glob
import re
import math
import pandas as pd
import numpy as np

ROOT = "/nfs/aalqahtani/Proto_PFTL_Multi_class/DISJOINT_ATTACK-LABEL_EXPERIMENT"

METHOD_DIRS = {
    "Standalone": os.path.join(ROOT, "standalone_logs"),
    "PFTL": os.path.join(ROOT, "pftl_logs"),
    "FedProto": os.path.join(ROOT, "fedproto_logs"),
}

OUTPUT_DIR = os.path.join(ROOT, "comparison_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLIENT_INFO = {
    "client1": "MLP",
    "client2": "CNN",
    "client3": "LSTM",
    "client4": "Transformer",
    "client5": "MLP",
}

CLIENT_ORDER = list(CLIENT_INFO)
METHOD_ORDER = ["Standalone", "PFTL", "FedProto"]

# These are the seed folders shown in the experiment.
EXPECTED_SEEDS = [5, 12, 17, 32, 45, 77, 101, 123, 190, 308, 999]

ACC_COLUMNS = ["test_accuracy", "accuracy", "test_acc", "acc"]
MACRO_F1_COLUMNS = ["test_macro_f1", "macro_f1", "test_f1", "f1_macro"]
WEIGHTED_F1_COLUMNS = ["test_weighted_f1", "weighted_f1"]
TRAINING_TIME_COLUMNS = [
    "training_time_sec", "total_training_time_sec", "train_time_sec",
    "training_time", "total_time_sec"
]
UPLOAD_COLUMNS = ["total_upload_bytes", "upload_bytes", "uploaded_bytes"]
DOWNLOAD_COLUMNS = ["total_download_bytes", "download_bytes", "downloaded_bytes"]


def normalize_column_name(name):
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def get_value(row, candidates):
    for c in candidates:
        c = normalize_column_name(c)
        if c in row.index and pd.notna(row[c]):
            return row[c]
    return np.nan


def detect_client(path):
    lower = path.lower()
    for client in CLIENT_ORDER:
        n = client.replace("client", "")
        patterns = [
            rf"(^|[/_])client{n}([/_]|$)",
            rf"(^|[/_])client_{n}([/_]|$)",
            rf"(^|[/_])client0{n}([/_]|$)",
        ]
        if any(re.search(p, lower) for p in patterns):
            return client
    return None


def detect_seed(path):
    # Extract ONLY a directory component such as seed_123.
    m = re.search(r"(?:^|[\\/])seed_(\d+)(?:[\\/]|$)", path, flags=re.I)
    return int(m.group(1)) if m else None


def ci95(series):
    x = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    n = len(x)
    if n < 2:
        return np.nan, np.nan
    # t critical values for df=1..30; n=11 -> df=10 -> 2.228
    tcrit = {
        1:12.706, 2:4.303, 3:3.182, 4:2.776, 5:2.571,
        6:2.447, 7:2.365, 8:2.306, 9:2.262, 10:2.228,
        11:2.201, 12:2.179, 13:2.160, 14:2.145, 15:2.131,
        16:2.120, 17:2.110, 18:2.101, 19:2.093, 20:2.086,
        21:2.080, 22:2.074, 23:2.069, 24:2.064, 25:2.060,
        26:2.056, 27:2.052, 28:2.048, 29:2.045, 30:2.042
    }.get(n - 1, 1.96)
    mean = x.mean()
    margin = tcrit * x.std(ddof=1) / math.sqrt(n)
    return mean - margin, mean + margin


# ------------------------------------------------------------------
# Read final_metrics.csv
# ------------------------------------------------------------------
records = []

for method, method_dir in METHOD_DIRS.items():
    files = sorted(glob.glob(
        os.path.join(method_dir, "**", "final_metrics.csv"),
        recursive=True
    ))
    print(f"{method}: found {len(files)} final_metrics.csv files")

    for path in files:
        client = detect_client(path)
        seed = detect_seed(path)

        if client is None or seed is None:
            raise RuntimeError(
                f"Could not extract client/seed from path:\n{path}"
            )

        df = pd.read_csv(path)
        df.columns = [normalize_column_name(c) for c in df.columns]
        if df.empty:
            raise RuntimeError(f"Empty final_metrics.csv: {path}")
        row = df.iloc[-1]

        records.append({
            "method": method,
            "client": client,
            "architecture": CLIENT_INFO[client],
            "seed": seed,
            "accuracy": get_value(row, ACC_COLUMNS),
            "macro_f1": get_value(row, MACRO_F1_COLUMNS),
            "weighted_f1": get_value(row, WEIGHTED_F1_COLUMNS),
            "training_time_sec": get_value(row, TRAINING_TIME_COLUMNS),
            "upload_bytes": get_value(row, UPLOAD_COLUMNS),
            "download_bytes": get_value(row, DOWNLOAD_COLUMNS),
            "source_file": path,
        })

results = pd.DataFrame(records)

# ------------------------------------------------------------------
# Integrity checks
# ------------------------------------------------------------------
dup_mask = results.duplicated(["method", "client", "seed"], keep=False)
if dup_mask.any():
    print("\nERROR: duplicate method/client/seed results:")
    print(results.loc[
        dup_mask, ["method", "client", "seed", "source_file"]
    ].sort_values(["method", "client", "seed"]).to_string(index=False))
    raise RuntimeError("Duplicate results detected.")

expected = pd.MultiIndex.from_product(
    [METHOD_ORDER, CLIENT_ORDER, EXPECTED_SEEDS],
    names=["method", "client", "seed"]
).to_frame(index=False)

check = expected.merge(
    results[["method", "client", "seed"]],
    on=["method", "client", "seed"],
    how="left",
    indicator=True
)
missing = check[check["_merge"] != "both"]

extra = results[~results["seed"].isin(EXPECTED_SEEDS)]

if not missing.empty:
    print("\nWARNING: missing expected runs:")
    print(missing[["method", "client", "seed"]].to_string(index=False))

if not extra.empty:
    print("\nWARNING: unexpected seeds:")
    print(extra[["method", "client", "seed", "source_file"]].to_string(index=False))

# Require the same seed to exist for all 3 methods and all 5 clients.
counts = (
    results.groupby("seed")
    .apply(lambda g: g[["method", "client"]].drop_duplicates().shape[0],
           include_groups=False)
)
matched_seeds = sorted(counts[counts == len(METHOD_ORDER) * len(CLIENT_ORDER)].index.tolist())

print("\nMatched seeds:", matched_seeds)
print("Number of matched seeds:", len(matched_seeds))

if not matched_seeds:
    raise RuntimeError("No fully matched seeds across all methods/clients.")

matched = results[results["seed"].isin(matched_seeds)].copy()

# ------------------------------------------------------------------
# Save long-form table
# ------------------------------------------------------------------
matched = matched.sort_values(["seed", "client", "method"])
matched.to_csv(os.path.join(OUTPUT_DIR, "all_final_metrics.csv"), index=False)

# ------------------------------------------------------------------
# Seed/client paired table
# ------------------------------------------------------------------
paired = matched.pivot_table(
    index=["seed", "client", "architecture"],
    columns="method",
    values="macro_f1",
    aggfunc="first"
).reset_index()

for method in METHOD_ORDER:
    if method not in paired.columns:
        paired[method] = np.nan

paired["delta_pftl_vs_standalone"] = paired["PFTL"] - paired["Standalone"]
paired["delta_fedproto_vs_standalone"] = paired["FedProto"] - paired["Standalone"]
paired["pftl_negative_transfer"] = paired["delta_pftl_vs_standalone"] < 0
paired["fedproto_negative_transfer"] = paired["delta_fedproto_vs_standalone"] < 0

paired.to_csv(
    os.path.join(OUTPUT_DIR, "per_seed_client_comparison.csv"),
    index=False
)

# ------------------------------------------------------------------
# Client-level mean, SD, 95% CI across seeds
# ------------------------------------------------------------------
summary_rows = []
for (client, architecture, method), g in matched.groupby(
    ["client", "architecture", "method"], observed=True
):
    x = pd.to_numeric(g["macro_f1"], errors="coerce").dropna()
    lo, hi = ci95(x)
    summary_rows.append({
        "client": client,
        "architecture": architecture,
        "method": method,
        "n_seeds": len(x),
        "mean_macro_f1": x.mean(),
        "sd_macro_f1": x.std(ddof=1),
        "ci95_low": lo,
        "ci95_high": hi,
    })

summary = pd.DataFrame(summary_rows)
summary.to_csv(os.path.join(OUTPUT_DIR, "macro_f1_summary.csv"), index=False)

# ------------------------------------------------------------------
# Paired delta summaries + negative-transfer frequency
# ------------------------------------------------------------------
delta_rows = []
for client in CLIENT_ORDER:
    g = paired[paired["client"] == client]
    for method, col in [
        ("PFTL", "delta_pftl_vs_standalone"),
        ("FedProto", "delta_fedproto_vs_standalone"),
    ]:
        x = pd.to_numeric(g[col], errors="coerce").dropna()
        lo, hi = ci95(x)
        delta_rows.append({
            "client": client,
            "architecture": CLIENT_INFO[client],
            "method": method,
            "n_seeds": len(x),
            "mean_delta_macro_f1": x.mean(),
            "sd_delta_macro_f1": x.std(ddof=1),
            "ci95_low": lo,
            "ci95_high": hi,
            "negative_transfer_count": int((x < 0).sum()),
            "negative_transfer_rate": float((x < 0).mean()),
        })

delta_summary = pd.DataFrame(delta_rows)
delta_summary.to_csv(
    os.path.join(OUTPUT_DIR, "paired_delta_summary.csv"),
    index=False
)

# ------------------------------------------------------------------
# Overall performance: average 5 clients WITHIN each seed first.
# Seed is the independent replication unit.
# ------------------------------------------------------------------
seed_method = (
    matched.groupby(["seed", "method"], observed=True)["macro_f1"]
    .mean()
    .reset_index(name="mean_macro_f1_across_clients")
)

overall_rows = []
for method in METHOD_ORDER:
    x = seed_method.loc[
        seed_method["method"] == method,
        "mean_macro_f1_across_clients"
    ]
    lo, hi = ci95(x)
    overall_rows.append({
        "method": method,
        "n_seeds": len(x),
        "mean_macro_f1": x.mean(),
        "sd_macro_f1": x.std(ddof=1),
        "ci95_low": lo,
        "ci95_high": hi,
    })

overall_summary = pd.DataFrame(overall_rows)
overall_summary.to_csv(
    os.path.join(OUTPUT_DIR, "overall_seed_level_summary.csv"),
    index=False
)

overall_paired = seed_method.pivot(
    index="seed",
    columns="method",
    values="mean_macro_f1_across_clients"
).reset_index()

overall_paired["delta_pftl_vs_standalone"] = (
    overall_paired["PFTL"] - overall_paired["Standalone"]
)
overall_paired["delta_fedproto_vs_standalone"] = (
    overall_paired["FedProto"] - overall_paired["Standalone"]
)
overall_paired.to_csv(
    os.path.join(OUTPUT_DIR, "overall_seed_level_paired.csv"),
    index=False
)

# ------------------------------------------------------------------
# FedProto C1 collapse frequency
# Explicit empirical criterion for this balanced 3-class client:
# Macro-F1 <= 1/6 + tiny tolerance AND accuracy ~= 1/3.
# Also save raw values so the criterion is transparent.
# ------------------------------------------------------------------
c1fp = matched[
    (matched["method"] == "FedProto") &
    (matched["client"] == "client1")
].copy()

c1fp["collapse"] = (
    (pd.to_numeric(c1fp["macro_f1"], errors="coerce") <= (1/6 + 1e-6)) &
    (np.isclose(
        pd.to_numeric(c1fp["accuracy"], errors="coerce"),
        1/3,
        atol=1e-6
    ))
)

collapse_table = c1fp[
    ["seed", "accuracy", "macro_f1", "collapse", "source_file"]
].sort_values("seed")
collapse_table.to_csv(
    os.path.join(OUTPUT_DIR, "fedproto_client1_collapse.csv"),
    index=False
)

# ------------------------------------------------------------------
# Time and upload: summarize PER RUN, never sum all seeds and call it
# one experiment. Download remains excluded here if final_metrics.csv
# does not contain trustworthy server-side values.
# ------------------------------------------------------------------
cost_summary = (
    matched.groupby(["method", "client", "architecture"], observed=True)
    .agg(
        n_seeds=("seed", "nunique"),
        mean_training_time_sec=("training_time_sec", "mean"),
        sd_training_time_sec=("training_time_sec", "std"),
        mean_upload_bytes_per_run=("upload_bytes", "mean"),
        sd_upload_bytes_per_run=("upload_bytes", "std"),
    )
    .reset_index()
)
cost_summary.to_csv(
    os.path.join(OUTPUT_DIR, "cost_summary_per_run.csv"),
    index=False
)

# ------------------------------------------------------------------
# Print concise final report
# ------------------------------------------------------------------
print("\n" + "=" * 88)
print("CLIENT-LEVEL MACRO-F1: MEAN ± SD [95% CI]")
print("=" * 88)
for client in CLIENT_ORDER:
    print(f"\n{client} ({CLIENT_INFO[client]})")
    sub = summary[summary["client"] == client]
    for method in METHOD_ORDER:
        r = sub[sub["method"] == method].iloc[0]
        print(
            f"  {method:10s}: "
            f"{r['mean_macro_f1']:.4f} ± {r['sd_macro_f1']:.4f} "
            f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] "
            f"(n={int(r['n_seeds'])})"
        )

print("\n" + "=" * 88)
print("PAIRED ΔMACRO-F1 VS STANDALONE")
print("=" * 88)
print(delta_summary.to_string(index=False))

print("\n" + "=" * 88)
print("OVERALL SEED-LEVEL PERFORMANCE")
print("=" * 88)
print(overall_summary.to_string(index=False))

print("\n" + "=" * 88)
print("FEDPROTO CLIENT1 COLLAPSE")
print("=" * 88)
print(collapse_table[["seed", "accuracy", "macro_f1", "collapse"]].to_string(index=False))
print(
    f"\nCollapse frequency: {int(c1fp['collapse'].sum())}/{len(c1fp)} "
    f"({100*c1fp['collapse'].mean():.1f}%)"
)

print("\n" + "=" * 88)
print("OUTPUT FILES")
print("=" * 88)
for name in [
    "all_final_metrics.csv",
    "per_seed_client_comparison.csv",
    "macro_f1_summary.csv",
    "paired_delta_summary.csv",
    "overall_seed_level_summary.csv",
    "overall_seed_level_paired.csv",
    "fedproto_client1_collapse.csv",
    "cost_summary_per_run.csv",
]:
    print(os.path.join(OUTPUT_DIR, name))

print("\nDone.")
