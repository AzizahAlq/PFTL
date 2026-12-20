from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from itertools import product

ROOT = Path(".")
OUT = ROOT / "analysis/gamma"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = {64, 256, 321, 456, 567, 678, 789,
         1024, 2048, 3141}

CLIENTS = {f"client{i}" for i in range(1, 7)}

GAMMAS = {
    "G0":   ("gamma_0", 0.0),
    "G01":  ("gamma_0.1", 0.1),
    "G03":  ("gamma_03", 0.3),
    "G05":  ("gamma_0.5", 0.5),
    "G07":  ("gamma_0.7", 0.7),
    "G09":  ("gamma_0.9", 0.9),
    "G1":   ("gamma_1", 1.0),
}

ORDER = ["Standalone", *GAMMAS]

METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "train_time_sec",
    "bytes_sent",
    "bytes_recv",
]

TEST_METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
]

# --------------------------------------------------
# 1. Load and validate
# --------------------------------------------------

def validate(df, name):
    assert len(df) == 60, f"{name}: incorrect row count"
    assert set(df.seed) == SEEDS, f"{name}: seed mismatch"
    assert set(df.client) == CLIENTS, f"{name}: client mismatch"
    assert not df.duplicated(["seed", "client"]).any()
    assert set(df["round"]) == {8}
    assert set(zip(df.seed, df.client)) == set(
        product(SEEDS, CLIENTS)
    )

    for metric in METRICS:
        assert np.isfinite(df[metric]).all(), (
            f"{name}: invalid {metric}"
        )

    for metric in TEST_METRICS:
        assert df[metric].between(0, 1).all()

    print(f"Validated {name}: {len(df)} records")


frames = []

sa = pd.read_csv(
    ROOT / "standalone/results/reference/all_clients_final_test.csv"
)

validate(sa, "Standalone")
assert (sa.bytes_sent == 0).all()
assert (sa.bytes_recv == 0).all()

sa["config"] = "Standalone"
sa["gamma_global"] = np.nan
frames.append(sa)

for name, (folder, gamma) in GAMMAS.items():

    path = ROOT / "results" / folder

    with open(path / "config.json") as f:
        cfg = json.load(f)

    assert float(cfg["GAMMA_GLOBAL"]) == gamma
    assert int(cfg["PRIVATE_DIM"]) == 4
    assert int(cfg["SHARED_DIM"]) == 4
    assert cfg["POOLING"] == "gap"
    assert int(cfg["ADAPTER_DEPTH"]) == 1
    assert int(cfg["SHARED_DEPTH"]) == 1
    assert int(cfg["split_seed"]) == 42
    assert int(cfg["rounds"]) == 8

    df = pd.read_csv(
        path / "all_clients_final_test_30seeds.csv"
    )

    validate(df, name)

    expected_gamma = df["method"].str.replace(
        "pftl_gamma_", "", regex=False
    ).astype(float)

    assert np.allclose(expected_gamma, gamma)

    assert (df.bytes_sent == 2104).all()
    assert (df.bytes_recv == 2744).all()

    df["config"] = name
    df["gamma_global"] = gamma

    frames.append(df)

data = pd.concat(frames, ignore_index=True)

assert len(data) == 480

# Verify matched dataset names and test support.

data["test_support"] = data[
    ["tn", "fp", "fn", "tp"]
].sum(axis=1)

assert data.groupby(
    ["seed", "client"]
)["dataset"].nunique().eq(1).all()

assert data.groupby(
    ["seed", "client"]
)["test_support"].nunique().eq(1).all()

data.to_csv(OUT / "all_results.csv", index=False)

# --------------------------------------------------
# 2. Descriptive statistics
# --------------------------------------------------

rows = []

for (config, client), group in data.groupby(
    ["config", "client"]
):
    for metric in METRICS:

        x = group[metric].to_numpy()
        n = len(x)
        mean = x.mean()
        sd = x.std(ddof=1)

        margin = stats.t.ppf(
            0.975, n - 1
        ) * sd / np.sqrt(n)

        rows.append({
            "config": config,
            "client": client,
            "metric": metric,
            "n": n,
            "mean": mean,
            "std": sd,
            "ci95_lower": mean - margin,
            "ci95_upper": mean + margin,
        })

desc = pd.DataFrame(rows)

desc.to_csv(
    OUT / "descriptive_statistics.csv",
    index=False
)

# --------------------------------------------------
# 3. Paired statistical comparisons
# --------------------------------------------------

comparisons = []

# Seven comparisons against Standalone.
for config in GAMMAS:
    comparisons.append((config, "Standalone"))

# Six comparisons against reference gamma = 0.3.
for config in GAMMAS:
    if config != "G03":
        comparisons.append((config, "G03"))

tests = []

for client in sorted(CLIENTS):
    subset = data[data.client == client]

    for metric in TEST_METRICS:

        pivot = subset.pivot(
            index="seed",
            columns="config",
            values=metric
        ).sort_index()

        assert len(pivot) == 10
        assert not pivot.isna().any().any()

        for a, b in comparisons:

            diff = (
                pivot[a] - pivot[b]
            ).to_numpy()

            n = len(diff)
            mean = diff.mean()
            sd = diff.std(ddof=1)

            margin = stats.t.ppf(
                0.975, n - 1
            ) * sd / np.sqrt(n)

            if np.all(diff == 0):
                p = 1.0
            else:
                p = stats.wilcoxon(
                    diff,
                    alternative="two-sided"
                ).pvalue

            dz = mean / sd if sd > 0 else np.nan

            tests.append({
                "client": client,
                "metric": metric,
                "comparison": f"{a}_vs_{b}",
                "n": n,
                "mean_difference": mean,
                "std_difference": sd,
                "ci95_lower": mean - margin,
                "ci95_upper": mean + margin,
                "cohens_dz": dz,
                "p_value": p,
            })

tests = pd.DataFrame(tests)

# --------------------------------------------------
# 4. Holm correction: 78 comparisons per metric
# --------------------------------------------------

tests["p_holm"] = np.nan

for metric, group in tests.groupby("metric"):

    idx = group.sort_values("p_value").index
    p = tests.loc[idx, "p_value"].to_numpy()

    m = len(p)
    assert m == 78

    adjusted = np.minimum(
        1.0,
        np.maximum.accumulate(
            p * (m - np.arange(m))
        )
    )

    tests.loc[idx, "p_holm"] = adjusted

tests["significant"] = tests.p_holm < 0.05

tests.to_csv(
    OUT / "paired_statistical_tests.csv",
    index=False
)

# --------------------------------------------------
# 5. Client-level performance tables
# --------------------------------------------------

for metric in ["accuracy", "f1_macro"]:

    print("\n" + "=" * 100)
    print(metric.upper(), "(Mean +/- SD %)")
    print("=" * 100)

    sub = desc[desc.metric == metric].copy()

    sub["value"] = sub.apply(
        lambda r: (
            f"{100*r['mean']:.2f} +/- "
            f"{100*r['std']:.2f}"
        ),
        axis=1
    )

    table = sub.pivot(
        index="client",
        columns="config",
        values="value"
    )[ORDER]

    print(table.to_string())

    table.to_csv(OUT / f"{metric}_table.csv")

# --------------------------------------------------
# 6. Average performance across clients
# --------------------------------------------------

summary = data.groupby("config")[
    METRICS
].mean().reindex(ORDER)

summary["total_bytes"] = (
    summary.bytes_sent + summary.bytes_recv
)

summary["f1_vs_standalone_pp"] = 100 * (
    summary.f1_macro -
    summary.loc["Standalone", "f1_macro"]
)

summary["f1_vs_reference_pp"] = 100 * (
    summary.f1_macro -
    summary.loc["G03", "f1_macro"]
)

summary.to_csv(OUT / "overall_summary.csv")

print("\nAVERAGE PERFORMANCE ACROSS CLIENTS")

display = summary.copy()
display[TEST_METRICS] *= 100

print(display.round(4).to_string())

# --------------------------------------------------
# 7. Best observed gamma per client
# --------------------------------------------------

pftl = desc[
    (desc.metric == "f1_macro") &
    (desc.config != "Standalone")
]

best = pftl.loc[
    pftl.groupby("client")["mean"].idxmax()
].copy()

best["gamma_global"] = best.config.map(
    {k: v[1] for k, v in GAMMAS.items()}
)

best.to_csv(OUT / "best_gamma_per_client.csv", index=False)

print("\nBEST OBSERVED GAMMA PER CLIENT")
print(
    best[
        ["client", "gamma_global", "mean", "std"]
    ].to_string(index=False)
)

# --------------------------------------------------
# 8. Paired differences
# --------------------------------------------------

f1_tests = tests[tests.metric == "f1_macro"]

effects = f1_tests.pivot(
    index="client",
    columns="comparison",
    values="mean_difference"
) * 100

print("\nMACRO-F1 PAIRED DIFFERENCES (percentage points)")
print(effects.round(3).to_string())

effects.to_csv(OUT / "f1_paired_differences_pp.csv")

print("\nMACRO-F1 HOLM-ADJUSTED P-VALUES")

p_table = f1_tests.pivot(
    index="client",
    columns="comparison",
    values="p_holm"
)

print(p_table.round(5).to_string())

# --------------------------------------------------
# 9. Statistical significance summary
# --------------------------------------------------

print("\nSTATISTICAL SIGNIFICANCE SUMMARY")

for metric, group in tests.groupby("metric"):
    print(
        f"{metric}: "
        f"{group.significant.sum()}/{len(group)} "
        f"significant; "
        f"minimum adjusted p = {group.p_holm.min():.6f}"
    )

print(f"\nAll results saved to: {OUT.resolve()}")

