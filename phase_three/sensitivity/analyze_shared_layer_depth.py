from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("analysis/shared_layer_depth")
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "PFTL_S1": "results/reference/all_clients_final_test_30seeds.csv",
    "PFTL_S2": "results/shared_layer_depth_2/all_clients_final_test_30seeds.csv",
    "Standalone_S1": "standalone/results/reference/all_clients_final_test.csv",
    "Standalone_S2": "standalone/results/shared_depth_2/all_clients_final_test.csv",
}

SEEDS = {64, 256, 321, 456, 567, 678, 789, 1024, 2048, 3141}

METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "train_time_sec",
    "bytes_sent",
    "bytes_recv",
    "parameters",
]

frames = []

for config, path in FILES.items():
    df = pd.read_csv(path)
    df["client"] = df["client"].astype(str)
    df["client"] = df["client"].str.extract(r"(\d+)")[0].astype(int)

    assert len(df) == 60, config
    assert set(df.seed) == SEEDS, config
    assert set(df.client) == set(range(1, 7)), config
    assert not df.duplicated(["seed", "client"]).any()
    assert (df["round"] == 8).all()

    for metric in METRICS[:7]:
        assert np.isfinite(df[metric]).all(), (config, metric)


    if config.startswith("PFTL"):
        folder = Path(path).parent

        df["parameters"] = [
            int(
                (folder / f"seed_{seed}" /
                 f"client{client}" /
                 "model_parameters.txt").read_text().strip()
            )
            for seed, client in zip(df.seed, df.client)
        ]

    assert np.isfinite(df["parameters"]).all(), config


    expected_parameters = 89 if config.endswith("S2") else 69

    assert (df["parameters"] == expected_parameters).all(), (
        config, "Unexpected parameter count"
    )

    if config == "PFTL_S1":
        expected_sent, expected_recv = 2104, 2744
    elif config == "PFTL_S2":
        expected_sent, expected_recv = 3240, 4520
    else:
        expected_sent, expected_recv = 0, 0

    assert (df["bytes_sent"] == expected_sent).all(), (
        config, "Unexpected upload cost",
        df["bytes_sent"].unique()
    )

    assert (df["bytes_recv"] == expected_recv).all(), (
        config, "Unexpected download cost",
        df["bytes_recv"].unique()
    )

    print(f"VALIDATED: {config}, {len(df)} observations, "
          f"{expected_parameters} parameters, "
          f"upload={expected_sent} B, "
          f"download={expected_recv} B")

    df["configuration"] = config

    frames.append(df)

data = pd.concat(frames, ignore_index=True)
data.to_csv(OUT / "all_results.csv", index=False)

def ci95(values):
    x = np.asarray(values, dtype=float)
    mean = x.mean()
    sd = x.std(ddof=1)
    margin = stats.t.ppf(0.975, len(x)-1) * sd / np.sqrt(len(x))
    return mean, sd, mean-margin, mean+margin

# Descriptive statistics
rows = []

for (config, client), group in data.groupby(
        ["configuration", "client"]):

    for metric in METRICS:
        if metric not in group:
            continue

        x = group[metric].dropna().to_numpy()
        if len(x) < 2:
            continue

        mean, sd, low, high = ci95(x)

        rows.append({
            "configuration": config,
            "client": client,
            "metric": metric,
            "n": len(x),
            "mean": mean,
            "std": sd,
            "ci95_lower": low,
            "ci95_upper": high,
        })

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "descriptive_statistics.csv", index=False)

# Paired shared-depth comparisons and interaction
comparisons = []

for metric in ["accuracy", "precision_macro",
               "recall_macro", "f1_macro"]:

    for client in range(1, 7):

        pivot = data[data.client == client].pivot(
            index="seed",
            columns="configuration",
            values=metric
        )

        standalone_gain = (
            pivot["Standalone_S2"] - pivot["Standalone_S1"]
        )

        pftl_gain = (
            pivot["PFTL_S2"] - pivot["PFTL_S1"]
        )

        effects = {
            "Standalone_S2_vs_S1": standalone_gain,
            "PFTL_S2_vs_S1": pftl_gain,
            "PFTL_vs_Standalone_S1":
                pivot["PFTL_S1"] - pivot["Standalone_S1"],
            "PFTL_vs_Standalone_S2":
                pivot["PFTL_S2"] - pivot["Standalone_S2"],
            "Shared_Depth_Collaboration_Interaction":
                pftl_gain - standalone_gain,
        }

        for name, diff in effects.items():
            mean, sd, low, high = ci95(diff)

            if np.all(diff == 0):
                p = 1.0
            else:
                p = stats.wilcoxon(diff).pvalue

            comparisons.append({
                "client": client,
                "metric": metric,
                "comparison": name,
                "n": len(diff),
                "mean_difference": mean,
                "std_difference": sd,
                "ci95_lower": low,
                "ci95_upper": high,
                "cohens_dz": mean / sd if sd > 0 else np.nan,
                "p_value": p,
            })

tests = pd.DataFrame(comparisons)

# Holm correction within each metric across all
# six clients and five planned comparisons.
tests["p_holm"] = np.nan

for metric, group in tests.groupby("metric"):
    idx = group.sort_values("p_value").index
    p = tests.loc[idx, "p_value"].to_numpy()
    m = len(p)

    adjusted = np.minimum(
        1, np.maximum.accumulate(p * (m - np.arange(m)))
    )

    tests.loc[idx, "p_holm"] = adjusted

tests["significant"] = tests["p_holm"] < 0.05
tests.to_csv(OUT / "paired_statistical_tests.csv", index=False)


for metric, title in [
    ("accuracy", "ACCURACY"),
    ("f1_macro", "MACRO-F1")
]:
    subset = summary[summary.metric == metric].copy()

    subset["Mean_SD"] = subset.apply(
        lambda r: f"{100*r['mean']:.2f} +/- {100*r['std']:.2f}",
        axis=1
    )

    print(f"\n===== {title} (%) =====")
    print(subset.pivot(
        index="client",
        columns="configuration",
        values="Mean_SD"
    ).to_string())

    print(f"\n===== {title}: CLIENT AVERAGES (%) =====")
    print(
        (subset.groupby("configuration")["mean"].mean()*100)
        .round(3).to_string()
    )

    effects = tests[tests.metric == metric].copy()
    effects["difference_pp"] = 100 * effects["mean_difference"]

    print(f"\n===== {title} DIFFERENCES (pp) =====")
    print(effects.pivot(
        index="client",
        columns="comparison",
        values="difference_pp"
    ).round(3).to_string())

    print(f"\n===== {title} HOLM-ADJUSTED P-VALUES =====")
    print(effects.pivot(
        index="client",
        columns="comparison",
        values="p_holm"
    ).round(5).to_string())

    print("Significant comparisons:",
          effects["significant"].sum(), "/", len(effects))

print("\n===== COMPUTATIONAL COST =====")
cost = summary[summary.metric.isin([
    "train_time_sec", "bytes_sent",
    "bytes_recv", "parameters"
])]

print(cost.pivot(
    index=["client", "metric"],
    columns="configuration",
    values="mean"
).round(3).to_string())

print("\nAnalysis saved to:", OUT.resolve())
