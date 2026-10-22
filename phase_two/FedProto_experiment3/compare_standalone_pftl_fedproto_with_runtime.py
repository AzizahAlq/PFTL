#!/usr/bin/env python3

"""

Compare Standalone vs PFTL across 9 clients and multiple paired seeds.



Designed for:

  /nfs/aalqahtani/Proto_PFTL_Multi_class/PFTL_Multi_Models/

      standalone_logs/clientX_arch/

      pftl_logs/clientX_arch/



Current methods:

  - Standalone

  - PFTL



Later:

  Add FedProto / another baseline to METHOD_ROOTS and standardize their

  final-result columns in read_method_final_file().



Outputs:

  analysis_10seeds/

      master_results.csv

      paired_comparison.csv

      client_summary.csv

      architecture_summary.csv

      seed_summary.csv

      pftl_round_master.csv

      pftl_gate_summary.csv

      pftl_stability_summary.csv

      statistical_tests.csv

      figures/*.png

"""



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

# CONFIG

# ============================================================



BASE_DIR = Path(

    "/nfs/aalqahtani/Proto_PFTL_Multi_class/PFTL_Multi_Models"

)



STANDALONE_ROOT = BASE_DIR / "standalone_logs"

PFTL_ROOT = BASE_DIR / "pftl_logs"

FEDPROTO_ROOT = BASE_DIR / "fedproto_logs"

OUT_DIR = BASE_DIR / "analysis_10seeds"

FIG_DIR = OUT_DIR / "figures"



OUT_DIR.mkdir(parents=True, exist_ok=True)

FIG_DIR.mkdir(parents=True, exist_ok=True)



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



# Expected paired seeds. Change only if your experiment uses another list.

#EXPECTED_SEEDS = [123, 321, 42, 2024, 7, 77, 101, 555, 999, 1234]

EXPECTED_SEEDS = [5, 12, 32, 45, 77, 101, 123, 190, 308, 999]
STRICT_10_SEEDS = True

# If True, stop when any client is missing one of EXPECTED_SEEDS.





# Last rounds used for convergence/stability calculation.

STABILITY_LAST_N = 10



# ============================================================

# HELPERS

# ============================================================



def norm_client(value):

    """Normalize client IDs such as client1 / Client 1 / 1 -> client1."""

    s = str(value).strip().lower().replace("_", "").replace("-", "")

    m = re.search(r"(\d+)", s)

    return f"client{int(m.group(1))}" if m else str(value).strip().lower()





def client_number(client):

    m = re.search(r"(\d+)", str(client))

    return int(m.group(1)) if m else 999





def folder_for(root, client, architecture):

    return root / f"{client}_{architecture.lower()}"





def first_existing_col(df, names):

    lookup = {str(c).strip().lower(): c for c in df.columns}

    for n in names:

        if n.lower() in lookup:

            return lookup[n.lower()]

    return None





def numeric_series(df, names, default=np.nan):

    c = first_existing_col(df, names)

    if c is None:

        return pd.Series([default] * len(df), index=df.index)

    return pd.to_numeric(df[c], errors="coerce")





def text_series(df, names, default=""):

    c = first_existing_col(df, names)

    if c is None:

        return pd.Series([default] * len(df), index=df.index)

    return df[c].astype(str)





def ci95(values):

    """95% t CI across independent seeds."""

    x = pd.Series(values).dropna().astype(float).to_numpy()

    n = len(x)

    if n == 0:

        return np.nan, np.nan, np.nan, np.nan

    mean = float(np.mean(x))

    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0

    if n == 1:

        return mean, sd, mean, mean

    if stats is not None:

        half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))

    else:

        half = float(1.96 * sd / np.sqrt(n))

    return mean, sd, mean - half, mean + half





def savefig(name):

    plt.tight_layout()

    plt.savefig(FIG_DIR / name, dpi=300, bbox_inches="tight")

    plt.close()





# ============================================================

# READ FINAL RESULTS

# ============================================================



def read_standalone_client(client, architecture):

    """

    Reads all Standalone final metric CSVs in a client folder.



    Supports either:

      clientX_standalone_seed_123_final_metrics.csv

    or a CSV containing multiple seed rows.

    """

    folder = folder_for(STANDALONE_ROOT, client, architecture)

    if not folder.exists():

        warnings.warn(f"Missing Standalone folder: {folder}")

        return pd.DataFrame()



    files = sorted(folder.glob("*.csv"))

    final_files = [

        f for f in files

        if "final" in f.name.lower() and "metric" in f.name.lower()

    ]



    rows = []

    for f in final_files:

        try:

            df = pd.read_csv(f)

        except Exception as e:

            warnings.warn(f"Cannot read {f}: {e}")

            continue

        if df.empty:

            continue



        seed_from_name = None

        m = re.search(r"seed[_-]?(\d+)", f.name.lower())

        if m:

            seed_from_name = int(m.group(1))



        for i in range(len(df)):

            r = df.iloc[[i]].copy()

            seed_col = first_existing_col(r, ["seed"])

            seed = (

                int(pd.to_numeric(r.iloc[0][seed_col], errors="coerce"))

                if seed_col is not None and pd.notna(

                    pd.to_numeric(r.iloc[0][seed_col], errors="coerce")

                )

                else seed_from_name

            )

            if seed is None:

                warnings.warn(f"No seed found in {f}")

                continue



            rows.append({

                "client_id": client,

                "architecture": architecture,

                "method": "Standalone",

                "seed": seed,

                "samples_train": numeric_series(r, ["samples_train", "train_samples"]).iloc[0],

                "samples_val": numeric_series(r, ["samples_val", "val_samples"]).iloc[0],

                "samples_test": numeric_series(r, ["samples_test", "test_samples"]).iloc[0],

                "input_features": numeric_series(r, ["input_features", "features"]).iloc[0],

                "num_classes": numeric_series(r, ["num_classes", "classes"]).iloc[0],

                "epochs": numeric_series(r, ["epochs", "num_epochs"]).iloc[0],

                "batch_size": numeric_series(r, ["batch_size"]).iloc[0],

                "learning_rate": numeric_series(r, ["learning_rate", "lr"]).iloc[0],

                "private_adapter_dim": numeric_series(r, ["private_adapter_dim"]).iloc[0],

                "interface_dim": numeric_series(r, ["interface_dim", "hidden_dim", "shared_dim"]).iloc[0],

                "total_parameters": numeric_series(r, ["total_parameters", "parameters"]).iloc[0],

                "training_time_sec": numeric_series(r, ["training_time_sec", "total_time_sec"]).iloc[0],

                "communication_rounds": numeric_series(r, ["communication_rounds"], 0).iloc[0],

                "payload_per_round_bytes": numeric_series(r, ["payload_per_round_bytes"], 0).iloc[0],

                "upload_bytes": numeric_series(r, ["upload_bytes"], 0).iloc[0],

                "download_bytes": numeric_series(r, ["download_bytes"], 0).iloc[0],

                "total_communication_bytes": numeric_series(r, ["total_communication_bytes"], 0).iloc[0],

                "test_accuracy": numeric_series(r, ["test_accuracy", "accuracy"]).iloc[0],

                "test_macro_precision": numeric_series(r, ["test_macro_precision", "macro_precision"]).iloc[0],

                "test_macro_recall": numeric_series(r, ["test_macro_recall", "macro_recall"]).iloc[0],

                "test_macro_f1": numeric_series(r, ["test_macro_f1", "macro_f1"]).iloc[0],

                "test_weighted_precision": numeric_series(r, ["test_weighted_precision", "weighted_precision"]).iloc[0],

                "test_weighted_recall": numeric_series(r, ["test_weighted_recall", "weighted_recall"]).iloc[0],

                "test_weighted_f1": numeric_series(r, ["test_weighted_f1", "weighted_f1"]).iloc[0],

                "source_file": str(f),

            })



    return pd.DataFrame(rows)





def read_pftl_final_client(client, architecture):

    """

    Reads PFTL final test results.



    Expected current file:

      clientX_final_test_results.csv



    It may contain one row per seed.

    """

    folder = folder_for(PFTL_ROOT, client, architecture)

    if not folder.exists():

        warnings.warn(f"Missing PFTL folder: {folder}")

        return pd.DataFrame()



    candidates = sorted(folder.glob("*final*test*.csv"))

    if not candidates:

        candidates = sorted(folder.glob("*final*.csv"))



    rows = []

    for f in candidates:

        try:

            df = pd.read_csv(f)

        except Exception as e:

            warnings.warn(f"Cannot read {f}: {e}")

            continue

        if df.empty:

            continue



        seed_col = first_existing_col(df, ["seed"])

        if seed_col is None:

            warnings.warn(f"PFTL final file has no seed column: {f}")

            continue



        for _, r0 in df.iterrows():

            seed = pd.to_numeric(r0[seed_col], errors="coerce")

            if pd.isna(seed):

                continue

            r = pd.DataFrame([r0])



            rows.append({

                "client_id": client,

                "architecture": architecture,

                "method": "PFTL",

                "seed": int(seed),

                "test_accuracy": numeric_series(r, ["test_accuracy", "accuracy"]).iloc[0],

                "test_macro_precision": numeric_series(r, ["test_macro_precision", "macro_precision"]).iloc[0],

                "test_macro_recall": numeric_series(r, ["test_macro_recall", "macro_recall"]).iloc[0],

                "test_macro_f1": numeric_series(r, ["test_macro_f1", "macro_f1"]).iloc[0],

                "test_weighted_precision": numeric_series(r, ["test_weighted_precision", "weighted_precision"]).iloc[0],

                "test_weighted_recall": numeric_series(r, ["test_weighted_recall", "weighted_recall"]).iloc[0],

                "test_weighted_f1": numeric_series(r, ["test_weighted_f1", "weighted_f1"]).iloc[0],

                "source_file": str(f),

            })



    return pd.DataFrame(rows)





# ============================================================

# READ FEDPROTO FINAL RESULTS / RUNTIME

# ============================================================

def read_fedproto_client(client, architecture):
    """Read ONLY fedproto_logs/clientX_arch; *_20k folders are never scanned."""
    folder = folder_for(FEDPROTO_ROOT, client, architecture)
    if not folder.exists():
        warnings.warn(f"Missing FedProto folder: {folder}")
        return pd.DataFrame()

    # The Group-A FedProto clients save this file explicitly.
    f = folder / f"{client}_final_metrics.csv"
    if not f.exists():
        candidates = sorted(folder.glob("*final_metrics*.csv"))
        if not candidates:
            warnings.warn(f"Missing FedProto final metrics file in: {folder}")
            return pd.DataFrame()
        f = candidates[-1]

    try:
        df = pd.read_csv(f)
    except Exception as e:
        warnings.warn(f"Cannot read {f}: {e}")
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()

    rows = []
    for _, r0 in df.iterrows():
        r = pd.DataFrame([r0])
        seed = pd.to_numeric(r0.get("seed", np.nan), errors="coerce")
        if pd.isna(seed):
            continue
        total_sec = numeric_series(
            r, ["total_experiment_time_sec", "training_time_sec", "total_time_sec"]
        ).iloc[0]
        rows.append({
            "client_id": client,
            "architecture": architecture,
            "method": "FedProto",
            "seed": int(seed),
            "test_accuracy": numeric_series(r, ["accuracy", "test_accuracy"]).iloc[0],
            "test_macro_precision": numeric_series(r, ["macro_precision", "test_macro_precision"]).iloc[0],
            "test_macro_recall": numeric_series(r, ["macro_recall", "test_macro_recall"]).iloc[0],
            "test_macro_f1": numeric_series(r, ["macro_f1", "test_macro_f1"]).iloc[0],
            "test_weighted_precision": numeric_series(r, ["weighted_precision", "test_weighted_precision"]).iloc[0],
            "test_weighted_recall": numeric_series(r, ["weighted_recall", "test_weighted_recall"]).iloc[0],
            "test_weighted_f1": numeric_series(r, ["weighted_f1", "test_weighted_f1"]).iloc[0],
            "training_time_sec": total_sec,
            "finish_time_sec": total_sec,
            "finish_time_min": total_sec / 60.0 if pd.notna(total_sec) else np.nan,
            "average_round_time_sec": numeric_series(r, ["average_round_time_sec"]).iloc[0],
            "convergence_time_sec": numeric_series(r, ["convergence_time_sec"]).iloc[0],
            "source_file": str(f),
        })
    return pd.DataFrame(rows)

# ============================================================

# READ PFTL ROUND LOGS

# ============================================================



def read_pftl_round_client(client, architecture):

    folder = folder_for(PFTL_ROOT, client, architecture)

    metrics_file = folder / f"{client}_metrics_log.csv"

    curve_file = folder / f"{client}_local_vs_global_curve.csv"

    comm_file = folder / f"{client}_comm_log.csv"



    # ---------- curve ----------

    curve = pd.DataFrame()

    if curve_file.exists():

        curve = pd.read_csv(curve_file)

        curve["seed"] = numeric_series(curve, ["seed"])

        curve["round"] = numeric_series(curve, ["round"])

        curve["local_macro_f1"] = numeric_series(

            curve, ["local_macro_f1", "local_f1"]

        )

        curve["mixed_macro_f1"] = numeric_series(

            curve, ["global_macro_f1", "mixed_macro_f1", "candidate_macro_f1"]

        )

        curve["switch_on"] = numeric_series(

            curve, ["switch_on", "gate_accept", "accepted"]

        )

        curve["gamma_global"] = numeric_series(

            curve, ["gamma_global", "gamma"]

        )

        curve["delta_macro_f1"] = (

            curve["mixed_macro_f1"] - curve["local_macro_f1"]

        )

        curve["client_id"] = client

        curve["architecture"] = architecture



    # ---------- metrics ----------

    metrics = pd.DataFrame()

    if metrics_file.exists():

        metrics = pd.read_csv(metrics_file)

        metrics["seed"] = numeric_series(metrics, ["seed"])

        metrics["round"] = numeric_series(metrics, ["round"])

        stage_col = first_existing_col(metrics, ["stage"])

        if stage_col is not None:

            metrics["stage"] = metrics[stage_col].astype(str).str.upper()

        metrics["gamma_global"] = numeric_series(

            metrics, ["gamma_global", "gamma"]

        )

        metrics["switch_on"] = numeric_series(

            metrics, ["switch_on", "gate_accept", "accepted"]

        )

        metrics["delta_macro_f1"] = numeric_series(

            metrics,

            [

                "delta_macro_f1_mixed_minus_local",

                "delta_macro_f1",

                "delta_f1",

            ],

        )

        metrics["local_train_time_sec"] = numeric_series(

            metrics, ["local_train_time_sec"]

        )

        metrics["round_total_time_sec"] = numeric_series(

            metrics, ["round_total_time_sec"]

        )

        metrics["client_id"] = client

        metrics["architecture"] = architecture



    # ---------- communication ----------

    comm = pd.DataFrame()

    if comm_file.exists():

        comm = pd.read_csv(comm_file)

        comm["seed"] = numeric_series(comm, ["seed"])

        comm["round"] = numeric_series(comm, ["round"])

        comm["bytes_sent"] = numeric_series(

            comm, ["bytes_sent", "upload_bytes"]

        )

        comm["rtt_sec"] = numeric_series(comm, ["rtt_sec"])

        comm["barrier_wait_sec"] = numeric_series(

            comm, ["barrier_wait_sec"]

        )

        comm["client_id"] = client

        comm["architecture"] = architecture



    return curve, metrics, comm





# ============================================================

# BUILD MASTER DATA

# ============================================================



standalone_parts = []

pftl_parts = []

fedproto_parts = []

curve_parts = []

metrics_parts = []

comm_parts = []



for client, architecture in CLIENTS.items():

    standalone_parts.append(read_standalone_client(client, architecture))

    pftl_parts.append(read_pftl_final_client(client, architecture))

    fedproto_parts.append(read_fedproto_client(client, architecture))

    curve, metrics, comm = read_pftl_round_client(client, architecture)

    if not curve.empty:

        curve_parts.append(curve)

    if not metrics.empty:

        metrics_parts.append(metrics)

    if not comm.empty:

        comm_parts.append(comm)



standalone = pd.concat(

    [x for x in standalone_parts if not x.empty],

    ignore_index=True,

) if any(not x.empty for x in standalone_parts) else pd.DataFrame()



pftl = pd.concat(

    [x for x in pftl_parts if not x.empty],

    ignore_index=True,

) if any(not x.empty for x in pftl_parts) else pd.DataFrame()


fedproto = pd.concat(

    [x for x in fedproto_parts if not x.empty],

    ignore_index=True,

) if any(not x.empty for x in fedproto_parts) else pd.DataFrame()

if not fedproto.empty:
    fedproto = (
        fedproto.sort_values(["client_id", "seed"])
        .drop_duplicates(["client_id", "seed"], keep="last")
    )
    fedproto[[
        "client_id", "architecture", "seed", "finish_time_sec",
        "finish_time_min", "average_round_time_sec", "convergence_time_sec",
        "source_file"
    ]].to_csv(OUT_DIR / "fedproto_runtime_by_client_seed.csv", index=False)



curve_master = pd.concat(curve_parts, ignore_index=True) if curve_parts else pd.DataFrame()

metrics_master = pd.concat(metrics_parts, ignore_index=True) if metrics_parts else pd.DataFrame()

comm_master = pd.concat(comm_parts, ignore_index=True) if comm_parts else pd.DataFrame()



# Deduplicate rerun/appended final rows by client+seed, keeping last.

if not standalone.empty:

    standalone = (

        standalone.sort_values(["client_id", "seed"])

        .drop_duplicates(["client_id", "seed"], keep="last")

    )



if not pftl.empty:

    pftl = (

        pftl.sort_values(["client_id", "seed"])

        .drop_duplicates(["client_id", "seed"], keep="last")

    )



master_results = pd.concat([standalone, pftl, fedproto], ignore_index=True, sort=False)

master_results["client_num"] = master_results["client_id"].map(client_number)

master_results = master_results.sort_values(

    ["seed", "client_num", "method"]

).drop(columns="client_num")



master_results.to_csv(OUT_DIR / "master_results.csv", index=False)



# ============================================================

# CHECK SEED COMPLETENESS

# ============================================================



coverage_rows = []

for client, architecture in CLIENTS.items():

    for method, df in [("Standalone", standalone), ("PFTL", pftl), ("FedProto", fedproto)]:

        if df.empty:

            found = []

        else:

            found = sorted(

                df.loc[df["client_id"] == client, "seed"]

                .dropna().astype(int).unique().tolist()

            )

        missing = sorted(set(EXPECTED_SEEDS) - set(found))

        coverage_rows.append({

            "client_id": client,

            "architecture": architecture,

            "method": method,

            "n_seeds_found": len(found),

            "seeds_found": ",".join(map(str, found)),

            "missing_expected_seeds": ",".join(map(str, missing)),

        })



coverage = pd.DataFrame(coverage_rows)

coverage.to_csv(OUT_DIR / "seed_coverage.csv", index=False)



if STRICT_10_SEEDS:

    bad = coverage[coverage["missing_expected_seeds"] != ""]

    if not bad.empty:

        raise RuntimeError(

            "Missing expected seeds. See seed_coverage.csv:\n"

            + bad.to_string(index=False)

        )



# ============================================================

# PAIRED STANDALONE vs PFTL

# ============================================================



metrics_to_compare = [

    "test_accuracy",

    "test_macro_precision",

    "test_macro_recall",

    "test_macro_f1",

    "test_weighted_precision",

    "test_weighted_recall",

    "test_weighted_f1",

]



s_cols = ["client_id", "architecture", "seed"] + metrics_to_compare

p_cols = ["client_id", "architecture", "seed"] + metrics_to_compare



s = standalone[s_cols].copy() if not standalone.empty else pd.DataFrame(columns=s_cols)

p = pftl[p_cols].copy() if not pftl.empty else pd.DataFrame(columns=p_cols)



paired = s.merge(

    p,

    on=["client_id", "architecture", "seed"],

    how="inner",

    suffixes=("_standalone", "_pftl"),

)



for m in metrics_to_compare:

    paired[f"delta_{m}"] = paired[f"{m}_pftl"] - paired[f"{m}_standalone"]



paired["transfer_outcome"] = np.select(

    [

        paired["delta_test_macro_f1"] > 0,

        paired["delta_test_macro_f1"] < 0,

    ],

    ["PFTL_win", "negative_transfer"],

    default="tie",

)



paired["client_num"] = paired["client_id"].map(client_number)

paired = paired.sort_values(["seed", "client_num"]).drop(columns="client_num")

paired.to_csv(OUT_DIR / "paired_comparison.csv", index=False)



# ============================================================

# ADD PFTL GATE / GAMMA / COMMUNICATION SUMMARIES

# ============================================================



gate_rows = []



if not curve_master.empty:

    for (client, architecture, seed), g in curve_master.groupby(

        ["client_id", "architecture", "seed"]

    ):

        g = g.sort_values("round")

        delta = g["delta_macro_f1"].dropna()

        switch = g["switch_on"].dropna()



        accepted = int((switch > 0.5).sum()) if len(switch) else np.nan

        total_rounds = int(g["round"].nunique())



        accepted_delta = g.loc[g["switch_on"] > 0.5, "delta_macro_f1"].dropna()

        rejected_delta = g.loc[g["switch_on"] <= 0.5, "delta_macro_f1"].dropna()



        gate_rows.append({

            "client_id": client,

            "architecture": architecture,

            "seed": int(seed),

            "rounds_logged": total_rounds,

            "gate_accepted_rounds": accepted,

            "gate_acceptance_rate": accepted / total_rounds if total_rounds else np.nan,

            "candidate_positive_rounds": int((delta > 0).sum()),

            "candidate_negative_rounds": int((delta < 0).sum()),

            "candidate_equal_rounds": int((delta == 0).sum()),

            "candidate_negative_rate": float((delta < 0).mean()) if len(delta) else np.nan,

            "mean_candidate_delta_f1": float(delta.mean()) if len(delta) else np.nan,

            "mean_delta_f1_accepted": float(accepted_delta.mean()) if len(accepted_delta) else np.nan,

            "mean_delta_f1_rejected": float(rejected_delta.mean()) if len(rejected_delta) else np.nan,

            "final_gamma_global": float(g["gamma_global"].dropna().iloc[-1])

                if g["gamma_global"].notna().any() else np.nan,

        })



gate_summary = pd.DataFrame(gate_rows)



# Communication per client/seed

if not comm_master.empty:

    comm_seed = (

        comm_master.groupby(["client_id", "architecture", "seed"], as_index=False)

        .agg(

            upload_bytes=("bytes_sent", "sum"),

            mean_payload_bytes=("bytes_sent", "mean"),

            mean_rtt_sec=("rtt_sec", "mean"),

            total_barrier_wait_sec=("barrier_wait_sec", "sum"),

            mean_barrier_wait_sec=("barrier_wait_sec", "mean"),

        )

    )

    gate_summary = gate_summary.merge(

        comm_seed,

        on=["client_id", "architecture", "seed"],

        how="outer",

    )



gate_summary.to_csv(OUT_DIR / "pftl_gate_summary.csv", index=False)



if not paired.empty and not gate_summary.empty:

    paired = paired.merge(

        gate_summary,

        on=["client_id", "architecture", "seed"],

        how="left",

    )

    paired.to_csv(OUT_DIR / "paired_comparison.csv", index=False)



# ============================================================

# CLIENT SUMMARY: MEAN ± SD + 95% CI ACROSS SEEDS

# ============================================================



client_rows = []



for client, architecture in CLIENTS.items():

    for method, df in [("Standalone", standalone), ("PFTL", pftl), ("FedProto", fedproto)]:

        d = df[df["client_id"] == client] if not df.empty else pd.DataFrame()



        for metric in ["test_accuracy", "test_macro_f1", "test_weighted_f1"]:

            vals = d[metric].dropna() if metric in d else []

            mean, sd, lo, hi = ci95(vals)

            client_rows.append({

                "client_id": client,

                "architecture": architecture,

                "method": method,

                "metric": metric,

                "n_seeds": len(vals),

                "mean": mean,

                "sd": sd,

                "ci95_low": lo,

                "ci95_high": hi,

            })



# Paired ΔF1 rows

for client, architecture in CLIENTS.items():

    d = paired[paired["client_id"] == client] if not paired.empty else pd.DataFrame()

    vals = d["delta_test_macro_f1"].dropna() if "delta_test_macro_f1" in d else []

    mean, sd, lo, hi = ci95(vals)

    client_rows.append({

        "client_id": client,

        "architecture": architecture,

        "method": "PFTL-Standalone",

        "metric": "delta_test_macro_f1",

        "n_seeds": len(vals),

        "mean": mean,

        "sd": sd,

        "ci95_low": lo,

        "ci95_high": hi,

    })



client_summary = pd.DataFrame(client_rows)

client_summary.to_csv(OUT_DIR / "client_summary.csv", index=False)



# ============================================================

# ARCHITECTURE SUMMARY

# IMPORTANT: average clients within architecture PER SEED first,

# then compute CI across seeds.

# ============================================================



arch_seed_rows = []



for method, df in [("Standalone", standalone), ("PFTL", pftl), ("FedProto", fedproto)]:

    if df.empty:

        continue

    for (architecture, seed), g in df.groupby(["architecture", "seed"]):

        arch_seed_rows.append({

            "architecture": architecture,

            "seed": int(seed),

            "method": method,

            "test_macro_f1": g["test_macro_f1"].mean(),

            "test_accuracy": g["test_accuracy"].mean(),

        })



arch_seed = pd.DataFrame(arch_seed_rows)

arch_rows = []



if not arch_seed.empty:

    for (architecture, method), g in arch_seed.groupby(["architecture", "method"]):

        for metric in ["test_macro_f1", "test_accuracy"]:

            mean, sd, lo, hi = ci95(g[metric])

            arch_rows.append({

                "architecture": architecture,

                "method": method,

                "metric": metric,

                "n_seeds": g["seed"].nunique(),

                "mean": mean,

                "sd": sd,

                "ci95_low": lo,

                "ci95_high": hi,

            })



architecture_summary = pd.DataFrame(arch_rows)

architecture_summary.to_csv(OUT_DIR / "architecture_summary.csv", index=False)



# ============================================================

# SEED-LEVEL OVERALL SUMMARY

# Average clients within each seed first.

# ============================================================



seed_rows = []

if not master_results.empty:

    for (method, seed), g in master_results.groupby(["method", "seed"]):

        seed_rows.append({

            "method": method,

            "seed": int(seed),

            "n_clients": g["client_id"].nunique(),

            "mean_test_accuracy": g["test_accuracy"].mean(),

            "mean_test_macro_f1": g["test_macro_f1"].mean(),

            "mean_test_weighted_f1": g["test_weighted_f1"].mean(),

        })



seed_summary = pd.DataFrame(seed_rows)

seed_summary.to_csv(OUT_DIR / "seed_summary.csv", index=False)



# ============================================================

# STABILITY: LAST N ROUNDS

# Per client/seed first; then seed-level summaries can be reported.

# ============================================================



stability_rows = []



if not curve_master.empty:

    for (client, architecture, seed), g in curve_master.groupby(

        ["client_id", "architecture", "seed"]

    ):

        g = g.sort_values("round")

        last = g.tail(STABILITY_LAST_N)



        for series_name in ["local_macro_f1", "mixed_macro_f1"]:

            vals = last[series_name].dropna()

            mean = float(vals.mean()) if len(vals) else np.nan

            sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

            cv = sd / abs(mean) if pd.notna(mean) and mean != 0 else np.nan

            stability_rows.append({

                "client_id": client,

                "architecture": architecture,

                "seed": int(seed),

                "series": series_name,

                "last_n_rounds": STABILITY_LAST_N,

                "mean_last_n": mean,

                "sd_last_n": sd,

                "cv_last_n": cv,

            })



stability = pd.DataFrame(stability_rows)

stability.to_csv(OUT_DIR / "pftl_stability_summary.csv", index=False)



if not curve_master.empty:

    curve_master.to_csv(OUT_DIR / "pftl_round_master.csv", index=False)



# ============================================================

# PAIRED STATISTICAL TESTS

# Unit of replication = seed.

# For each client: paired across seeds.

# Overall: first average the 9 clients within each seed.

# ============================================================



test_rows = []



def paired_test_row(label, architecture, x, y):

    tmp = pd.DataFrame({"standalone": x, "pftl": y}).dropna()

    n = len(tmp)

    if n < 2:

        return {

            "comparison": label,

            "architecture": architecture,

            "n_paired_seeds": n,

            "mean_standalone": tmp["standalone"].mean() if n else np.nan,

            "mean_pftl": tmp["pftl"].mean() if n else np.nan,

            "mean_delta": (tmp["pftl"] - tmp["standalone"]).mean() if n else np.nan,

            "paired_t_p": np.nan,

            "wilcoxon_p": np.nan,

        }



    delta = tmp["pftl"] - tmp["standalone"]

    t_p = np.nan

    w_p = np.nan



    if stats is not None:

        try:

            t_p = float(stats.ttest_rel(

                tmp["pftl"], tmp["standalone"], nan_policy="omit"

            ).pvalue)

        except Exception:

            pass

        try:

            if not np.allclose(delta.to_numpy(), 0):

                w_p = float(stats.wilcoxon(delta).pvalue)

        except Exception:

            pass



    return {

        "comparison": label,

        "architecture": architecture,

        "n_paired_seeds": n,

        "mean_standalone": float(tmp["standalone"].mean()),

        "mean_pftl": float(tmp["pftl"].mean()),

        "mean_delta": float(delta.mean()),

        "paired_t_p": t_p,

        "wilcoxon_p": w_p,

    }



for client, architecture in CLIENTS.items():

    d = paired[paired["client_id"] == client].sort_values("seed")

    test_rows.append(

        paired_test_row(

            client,

            architecture,

            d["test_macro_f1_standalone"],

            d["test_macro_f1_pftl"],

        )

    )



# Overall paired test: mean across clients for each seed.

if not paired.empty:

    overall_seed = (

        paired.groupby("seed", as_index=False)

        .agg(

            standalone=("test_macro_f1_standalone", "mean"),

            pftl=("test_macro_f1_pftl", "mean"),

            n_clients=("client_id", "nunique"),

        )

    )

    test_rows.append(

        paired_test_row(

            "overall_seed_mean",

            "All",

            overall_seed["standalone"],

            overall_seed["pftl"],

        )

    )



stat_tests = pd.DataFrame(test_rows)

stat_tests.to_csv(OUT_DIR / "statistical_tests.csv", index=False)



# ============================================================

# FIGURES

# No hard-coded colors/styles.

# ============================================================



# 1. Macro-F1 by client: mean ± 95% CI

plot_df = client_summary[

    (client_summary["metric"] == "test_macro_f1")

    & (client_summary["method"].isin(["Standalone", "PFTL", "FedProto"]))

].copy()



if not plot_df.empty:

    order = list(CLIENTS.keys())

    x = np.arange(len(order))

    width = 0.25



    plt.figure(figsize=(12, 6))

    for j, method in enumerate(["Standalone", "PFTL", "FedProto"]):

        d = (

            plot_df[plot_df["method"] == method]

            .set_index("client_id")

            .reindex(order)

        )

        y = d["mean"].to_numpy(dtype=float)

        lo = d["ci95_low"].to_numpy(dtype=float)

        hi = d["ci95_high"].to_numpy(dtype=float)

        yerr = np.vstack([y - lo, hi - y])

        plt.bar(x + (j - 0.5) * width, y, width=width, label=method)

        plt.errorbar(

            x + (j - 0.5) * width,

            y,

            yerr=yerr,

            fmt="none",

            capsize=3,

        )



    plt.xticks(x, [f"C{i}" for i in range(1, 10)])

    plt.xlabel("Client")

    plt.ylabel("Test Macro-F1")

    plt.title("Standalone vs PFTL test Macro-F1 across seeds")

    plt.legend()

    savefig("01_macro_f1_by_client_95ci.png")



# 2. Delta F1 by client

delta_df = client_summary[

    client_summary["metric"] == "delta_test_macro_f1"

].copy()



if not delta_df.empty:

    order = list(CLIENTS.keys())

    d = delta_df.set_index("client_id").reindex(order)

    y = d["mean"].to_numpy(dtype=float)

    lo = d["ci95_low"].to_numpy(dtype=float)

    hi = d["ci95_high"].to_numpy(dtype=float)

    yerr = np.vstack([y - lo, hi - y])



    plt.figure(figsize=(11, 6))

    plt.bar(np.arange(len(order)), y)

    plt.errorbar(

        np.arange(len(order)),

        y,

        yerr=yerr,

        fmt="none",

        capsize=3,

    )

    plt.axhline(0, linewidth=1)

    plt.xticks(np.arange(len(order)), [f"C{i}" for i in range(1, 10)])

    plt.xlabel("Client")

    plt.ylabel("Δ Macro-F1 (PFTL − Standalone)")

    plt.title("Paired PFTL transfer effect across seeds")

    savefig("02_delta_macro_f1_by_client_95ci.png")



# 3. Architecture Macro-F1

if not architecture_summary.empty:

    d0 = architecture_summary[

        architecture_summary["metric"] == "test_macro_f1"

    ].copy()

    arch_order = ["MLP", "CNN", "LSTM", "Transformer"]

    x = np.arange(len(arch_order))

    width = 0.25



    plt.figure(figsize=(9, 6))

    for j, method in enumerate(["Standalone", "PFTL", "FedProto"]):

        d = d0[d0["method"] == method].set_index("architecture").reindex(arch_order)

        y = d["mean"].to_numpy(dtype=float)

        lo = d["ci95_low"].to_numpy(dtype=float)

        hi = d["ci95_high"].to_numpy(dtype=float)

        yerr = np.vstack([y - lo, hi - y])

        plt.bar(x + (j - 0.5) * width, y, width=width, label=method)

        plt.errorbar(

            x + (j - 0.5) * width,

            y,

            yerr=yerr,

            fmt="none",

            capsize=3,

        )



    plt.xticks(x, arch_order)

    plt.xlabel("Architecture")

    plt.ylabel("Test Macro-F1")

    plt.title("Architecture-level performance across seeds")

    plt.legend()

    savefig("03_macro_f1_by_architecture_95ci.png")



# 4. Convergence: average clients within each seed/round first,

# then CI across seeds. This avoids treating clients as replicates.

if not curve_master.empty:

    seed_round = (

        curve_master.groupby(["seed", "round"], as_index=False)

        .agg(

            local_macro_f1=("local_macro_f1", "mean"),

            mixed_macro_f1=("mixed_macro_f1", "mean"),

        )

    )



    rows = []

    for round_id, g in seed_round.groupby("round"):

        for col, label in [

            ("local_macro_f1", "Local"),

            ("mixed_macro_f1", "Mixed candidate"),

        ]:

            mean, sd, lo, hi = ci95(g[col])

            rows.append({

                "round": round_id,

                "series": label,

                "mean": mean,

                "low": lo,

                "high": hi,

            })

    conv = pd.DataFrame(rows)



    plt.figure(figsize=(11, 6))

    for label in ["Local", "Mixed candidate"]:

        d = conv[conv["series"] == label].sort_values("round")

        plt.plot(d["round"], d["mean"], label=label)

        plt.fill_between(

            d["round"],

            d["low"],

            d["high"],

            alpha=0.2,

        )



    plt.xlabel("Round")

    plt.ylabel("Validation Macro-F1")

    plt.title("PFTL convergence across paired seeds")

    plt.legend()

    savefig("04_pftl_convergence_95ci.png")



# 5. Gate acceptance by client

if not gate_summary.empty:

    seed_client_gate = (

        gate_summary.groupby(["client_id", "seed"], as_index=False)

        ["gate_acceptance_rate"].mean()

    )



    rows = []

    for client, g in seed_client_gate.groupby("client_id"):

        mean, sd, lo, hi = ci95(g["gate_acceptance_rate"])

        rows.append({

            "client_id": client,

            "mean": mean * 100,

            "low": lo * 100,

            "high": hi * 100,

        })

    gd = pd.DataFrame(rows)

    gd["client_num"] = gd["client_id"].map(client_number)

    gd = gd.sort_values("client_num")



    y = gd["mean"].to_numpy()

    yerr = np.vstack([

        y - gd["low"].to_numpy(),

        gd["high"].to_numpy() - y,

    ])



    plt.figure(figsize=(11, 6))

    plt.bar(gd["client_id"], y)

    plt.errorbar(

        gd["client_id"],

        y,

        yerr=yerr,

        fmt="none",

        capsize=3,

    )

    plt.xlabel("Client")

    plt.ylabel("Gate acceptance (%)")

    plt.title("PFTL validation-gate acceptance across seeds")

    savefig("05_gate_acceptance_by_client_95ci.png")



# 6. Final gamma by client

if not gate_summary.empty and "final_gamma_global" in gate_summary:

    rows = []

    for client, g in gate_summary.groupby("client_id"):

        mean, sd, lo, hi = ci95(g["final_gamma_global"])

        rows.append({

            "client_id": client,

            "mean": mean,

            "low": lo,

            "high": hi,

        })

    gg = pd.DataFrame(rows)

    gg["client_num"] = gg["client_id"].map(client_number)

    gg = gg.sort_values("client_num")



    y = gg["mean"].to_numpy()

    yerr = np.vstack([

        y - gg["low"].to_numpy(),

        gg["high"].to_numpy() - y,

    ])



    plt.figure(figsize=(11, 6))

    plt.bar(gg["client_id"], y)

    plt.errorbar(

        gg["client_id"],

        y,

        yerr=yerr,

        fmt="none",

        capsize=3,

    )

    plt.xlabel("Client")

    plt.ylabel("Final global γ")

    plt.title("Final PFTL global mixing weight across seeds")

    savefig("06_final_gamma_by_client_95ci.png")



# 7. PFTL upload bytes by client

if not gate_summary.empty and "upload_bytes" in gate_summary:

    rows = []

    for client, g in gate_summary.groupby("client_id"):

        mean, sd, lo, hi = ci95(g["upload_bytes"])

        rows.append({

            "client_id": client,

            "mean": mean,

            "low": lo,

            "high": hi,

        })

    cd = pd.DataFrame(rows)

    cd["client_num"] = cd["client_id"].map(client_number)

    cd = cd.sort_values("client_num")



    y = cd["mean"].to_numpy()

    yerr = np.vstack([

        y - cd["low"].to_numpy(),

        cd["high"].to_numpy() - y,

    ])



    plt.figure(figsize=(11, 6))

    plt.bar(cd["client_id"], y)

    plt.errorbar(

        cd["client_id"],

        y,

        yerr=yerr,

        fmt="none",

        capsize=3,

    )

    plt.xlabel("Client")

    plt.ylabel("Total uploaded bytes")

    plt.title("PFTL communication cost across seeds")

    savefig("07_pftl_upload_bytes_by_client_95ci.png")



# ============================================================

# CONSOLE SUMMARY

# ============================================================



print("\n" + "=" * 78)

print("ANALYSIS COMPLETE")

print("=" * 78)

print(f"Output directory: {OUT_DIR}")

print(f"Standalone final rows: {len(standalone)}")

print(f"PFTL final rows:       {len(pftl)}")
print(f"FedProto final rows:   {len(fedproto)}")

print(f"Paired rows:           {len(paired)}")

print(f"Expected paired rows:  {len(CLIENTS) * len(EXPECTED_SEEDS)}")

print()



if not paired.empty:

    print("Overall paired Macro-F1:")

    overall = (

        paired.groupby("seed", as_index=False)

        .agg(

            standalone=("test_macro_f1_standalone", "mean"),

            pftl=("test_macro_f1_pftl", "mean"),

        )

    )

    overall["delta"] = overall["pftl"] - overall["standalone"]



    for col in ["standalone", "pftl", "delta"]:

        mean, sd, lo, hi = ci95(overall[col])

        print(

            f"  {col:12s}: mean={mean:.6f}, SD={sd:.6f}, "

            f"95% CI=[{lo:.6f}, {hi:.6f}]"

        )



    wins = int((paired["delta_test_macro_f1"] > 0).sum())

    losses = int((paired["delta_test_macro_f1"] < 0).sum())

    ties = int((paired["delta_test_macro_f1"] == 0).sum())

    print(f"\nClient-seed outcomes: wins={wins}, negative={losses}, ties={ties}")




# ============================================================
# THREE-METHOD TEST MACRO-F1 COMPARISON
# Standalone vs PFTL vs FedProto, matched by client + architecture + seed
# ============================================================

if not master_results.empty:
    macro = master_results[[
        "client_id", "architecture", "seed", "method", "test_macro_f1"
    ]].copy()

    macro_wide = (
        macro.pivot_table(
            index=["client_id", "architecture", "seed"],
            columns="method",
            values="test_macro_f1",
            aggfunc="last",
        )
        .reset_index()
    )

    # Ensure all three method columns exist even if one method is temporarily missing.
    for method in ["Standalone", "PFTL", "FedProto"]:
        if method not in macro_wide.columns:
            macro_wide[method] = np.nan

    macro_wide["delta_PFTL_minus_Standalone"] = (
        macro_wide["PFTL"] - macro_wide["Standalone"]
    )
    macro_wide["delta_FedProto_minus_Standalone"] = (
        macro_wide["FedProto"] - macro_wide["Standalone"]
    )
    macro_wide["delta_PFTL_minus_FedProto"] = (
        macro_wide["PFTL"] - macro_wide["FedProto"]
    )

    macro_wide["client_num"] = macro_wide["client_id"].map(client_number)
    macro_wide = macro_wide.sort_values(["seed", "client_num"]).drop(columns="client_num")
    macro_wide.to_csv(OUT_DIR / "test_macro_f1_three_method_comparison.csv", index=False)

    print("\nTEST MACRO-F1: Standalone vs PFTL vs FedProto")
    print("=" * 78)
    display_cols = [
        "client_id", "architecture", "seed",
        "Standalone", "PFTL", "FedProto",
        "delta_PFTL_minus_Standalone",
        "delta_FedProto_minus_Standalone",
        "delta_PFTL_minus_FedProto",
    ]
    print(macro_wide[display_cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    # Overall mean across the 9 clients, computed separately within each seed.
    complete = macro_wide.dropna(subset=["Standalone", "PFTL", "FedProto"]).copy()
    if not complete.empty:
        overall_three = (
            complete.groupby("seed", as_index=False)
            .agg(
                n_clients=("client_id", "nunique"),
                Standalone=("Standalone", "mean"),
                PFTL=("PFTL", "mean"),
                FedProto=("FedProto", "mean"),
            )
        )
        overall_three["PFTL-Standalone"] = overall_three["PFTL"] - overall_three["Standalone"]
        overall_three["FedProto-Standalone"] = overall_three["FedProto"] - overall_three["Standalone"]
        overall_three["PFTL-FedProto"] = overall_three["PFTL"] - overall_three["FedProto"]
        overall_three.to_csv(OUT_DIR / "test_macro_f1_three_method_seed_means.csv", index=False)

        print("\nOVERALL TEST MACRO-F1 (mean across matched clients within each seed)")
        print(overall_three.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

        print("\nAcross-seed summary:")
        for method in ["Standalone", "PFTL", "FedProto"]:
            vals = overall_three[method].dropna()
            mean, sd, lo, hi = ci95(vals)
            if len(vals) < 2:
                print(f"  {method:10s}: mean={mean:.6f} (SD/95% CI: N/A; only {len(vals)} seed)")
            else:
                print(f"  {method:10s}: mean={mean:.6f}, SD={sd:.6f}, 95% CI=[{lo:.6f}, {hi:.6f}]")

        # Direct PFTL vs FedProto client-seed outcomes.
        d_pf = complete["PFTL"] - complete["FedProto"]
        pf_wins = int((d_pf > 0).sum())
        fp_wins = int((d_pf < 0).sum())
        pf_ties = int((d_pf == 0).sum())
        print(
            f"\nPFTL vs FedProto client-seed outcomes: "
            f"PFTL wins={pf_wins}, FedProto wins={fp_wins}, ties={pf_ties}"
        )


if not fedproto.empty:
    print("\nFedProto finish time (only clientX_arch folders; *_20k ignored):")
    rt = fedproto[[
        "client_id", "architecture", "seed", "finish_time_sec",
        "finish_time_min", "average_round_time_sec"
    ]].sort_values(["seed", "client_id"])
    print(rt.to_string(index=False))

print("\nSeed coverage:")

print(coverage.to_string(index=False))

print("\nSaved CSV tables and figures.")
