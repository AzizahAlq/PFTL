from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_rel, wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "MIA_Comparison"
OUT.mkdir(exist_ok=True)

METHODS = ["FedAvg", "FedProto", "PFTL"]
SEEDS = [64, 256, 321, 456, 567, 678, 789, 1024, 2048, 3141]
CLIENTS = [f"client{i}" for i in range(1, 10)]
METRICS = [
    "roc_auc",
    "tpr_at_1pct_fpr",
    "tpr_at_5pct_fpr",
    "attack_advantage",
]

frames = []
expected = pd.MultiIndex.from_product(
    [SEEDS, CLIENTS], names=["seed", "client"]
)

for method in METHODS:
    path = ROOT / method / "analysis" / "mia_all_seeds.csv"
    df = pd.read_csv(path)

    required = {"seed", "client", *METRICS}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"{method}: missing {missing_columns}")

    df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)
    df["client"] = df["client"].astype(str)

    actual = pd.MultiIndex.from_frame(df[["seed", "client"]])

    if len(df) != 90 or not actual.is_unique or set(actual) != set(expected):
        raise ValueError(f"{method}: incomplete or duplicated seed/client data")

    for metric in METRICS:
        df[metric] = pd.to_numeric(df[metric], errors="raise")
        if not np.isfinite(df[metric]).all():
            raise ValueError(f"{method}: nonfinite {metric}")
        if not df[metric].between(0, 1).all():
            raise ValueError(f"{method}: invalid {metric}")

    df["method"] = method
    frames.append(df)
    print(f"[OK] {method}: 90 evaluations")

all_df = pd.concat(frames, ignore_index=True)
all_df.to_csv(OUT / "mia_all_methods_all_seeds.csv", index=False)

# Per-client mean and standard deviation over 10 seeds.
client_summary = (
    all_df.groupby(["method", "client"])[METRICS]
    .agg(["mean", "std"])
)
client_summary.columns = [
    f"{metric}_{stat}" for metric, stat in client_summary.columns
]
client_summary = client_summary.reset_index()
client_summary.to_csv(OUT / "mia_client_summary.csv", index=False)

# First average over the nine clients within each seed.
# This keeps the seed as the unit for overall inference.
seed_means = (
    all_df.groupby(["method", "seed"], as_index=False)[METRICS]
    .mean()
)
seed_means.to_csv(OUT / "mia_seed_means.csv", index=False)

overall = (
    seed_means.groupby("method")[METRICS]
    .agg(["mean", "std"])
)
overall.columns = [
    f"{metric}_{stat}" for metric, stat in overall.columns
]
overall = overall.reset_index()

# 95% t confidence intervals across seed-level means.
for metric in METRICS:
    lower, upper = [], []
    for method in overall["method"]:
        vals = seed_means.loc[
            seed_means["method"] == method, metric
        ].to_numpy()
        half = t.ppf(0.975, len(vals) - 1) * (
            vals.std(ddof=1) / np.sqrt(len(vals))
        )
        lower.append(vals.mean() - half)
        upper.append(vals.mean() + half)

    overall[f"{metric}_ci95_low"] = lower
    overall[f"{metric}_ci95_high"] = upper

overall.to_csv(OUT / "mia_overall_summary.csv", index=False)

# Paired statistical comparisons across matched seeds.
comparisons = []

for metric in METRICS:
    pivot = seed_means.pivot(
        index="seed", columns="method", values=metric
    ).loc[SEEDS]

    for a, b in combinations(METHODS, 2):
        x = pivot[a].to_numpy()
        y = pivot[b].to_numpy()
        diff = x - y

        tp = float(ttest_rel(x, y).pvalue)

        if np.allclose(diff, 0, atol=1e-12, rtol=0):
            wp = 1.0
        else:
            wp = float(wilcoxon(diff).pvalue)

        comparisons.append({
            "metric": metric,
            "method_a": a,
            "method_b": b,
            "n_paired_seeds": len(diff),
            "mean_difference_a_minus_b": diff.mean(),
            "std_difference": diff.std(ddof=1),
            "paired_t_p": tp,
            "wilcoxon_p": wp,
        })

stats = pd.DataFrame(comparisons)

# Holm correction separately for each metric's 3 comparisons.
for metric in METRICS:
    mask = stats["metric"] == metric
    for source, target in [
        ("paired_t_p", "paired_t_p_holm"),
        ("wilcoxon_p", "wilcoxon_p_holm"),
    ]:
        stats.loc[mask, target] = multipletests(
            stats.loc[mask, source].to_numpy(),
            method="holm"
        )[1]

stats.to_csv(OUT / "mia_paired_statistics.csv", index=False)

print("\n=== OVERALL ROC-AUC ===")
print(overall[
    ["method", "roc_auc_mean", "roc_auc_std",
     "roc_auc_ci95_low", "roc_auc_ci95_high"]
].to_string(index=False, float_format=lambda v: f"{v:.5f}"))

print("\n=== PAIRED ROC-AUC COMPARISONS ===")
print(stats.loc[
    stats["metric"] == "roc_auc",
    ["method_a", "method_b", "mean_difference_a_minus_b",
     "paired_t_p_holm", "wilcoxon_p_holm"]
].to_string(index=False, float_format=lambda v: f"{v:.5f}"))

print("\nSaved results in:", OUT)
