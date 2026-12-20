from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("analysis/shared_dimension")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = {64, 256, 321, 456, 567, 678,
         789, 1024, 2048, 3141}

DIMS = [4, 8, 16, 32]

COMM = {
    4: (263, 343),
    8: (343, 506),
    16: (506, 826),
    32: (826, 1469),
}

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

# Validate and combine all eight configurations
for method in ["PFTL", "Standalone"]:
    for dim in DIMS:

        config = f"{method}_D{dim}"

        folder = (
            "reference" if dim == 4
            else f"shared_dimension_{dim}"
        )

        if method == "PFTL":
            root = Path("results") / folder
            path = root / "all_clients_final_test_30seeds.csv"
        else:
            root = Path("standalone/results") / folder
            path = root / "all_clients_final_test.csv"

        df = pd.read_csv(path)

        df["client"] = (
            df["client"].astype(str)
            .str.extract(r"(\d+)")[0].astype(int)
        )

        assert len(df) == 60, config
        assert set(df.seed) == SEEDS, config
        assert set(df.client) == set(range(1, 7)), config
        assert not df.duplicated(["seed", "client"]).any()
        assert (df["round"] == 8).all()

        if method == "PFTL":
            df["parameters"] = [
                int(
                    (root / f"seed_{seed}" /
                     f"client{client}" /
                     "model_parameters.txt").read_text().strip()
                )
                for seed, client in zip(df.seed, df.client)
            ]

        for metric in METRICS:
            assert np.isfinite(df[metric]).all(), (
                config, metric
            )

        expected_params = 45 + 6 * dim

        assert (df.parameters == expected_params).all(), (
            config, "Unexpected parameter count"
        )

        if method == "PFTL":
            up, down = COMM[dim]
            expected_sent = 8 * up
            expected_recv = 8 * down
        else:
            expected_sent = expected_recv = 0

        assert (df.bytes_sent == expected_sent).all(), (
            config, df.bytes_sent.unique()
        )

        assert (df.bytes_recv == expected_recv).all(), (
            config, df.bytes_recv.unique()
        )

        df["method"] = method
        df["dimension"] = dim
        df["configuration"] = config

        frames.append(df)

        print(
            f"VALIDATED: {config}, "
            f"{len(df)} observations, "
            f"{expected_params} parameters, "
            f"upload={expected_sent}, "
            f"download={expected_recv}"
        )

data = pd.concat(frames, ignore_index=True)
assert len(data) == 480

data.to_csv(OUT / "all_results.csv", index=False)


def ci95(values):
    x = np.asarray(values, dtype=float)
    mean = x.mean()
    sd = x.std(ddof=1)

    margin = (
        stats.t.ppf(0.975, len(x)-1)
        * sd / np.sqrt(len(x))
    )

    return mean, sd, mean-margin, mean+margin


# Descriptive statistics
rows = []

for (config, client), group in data.groupby(
    ["configuration", "client"]
):
    for metric in METRICS:

        mean, sd, low, high = ci95(group[metric])

        rows.append({
            "configuration": config,
            "method": group.method.iloc[0],
            "dimension": group.dimension.iloc[0],
            "client": client,
            "metric": metric,
            "n": len(group),
            "mean": mean,
            "std": sd,
            "ci95_lower": low,
            "ci95_upper": high,
        })

summary = pd.DataFrame(rows)

summary.to_csv(
    OUT / "descriptive_statistics.csv",
    index=False
)


# Paired statistical comparisons
comparisons = []

for metric in [
    "accuracy", "precision_macro",
    "recall_macro", "f1_macro"
]:
    for client in range(1, 7):

        pivot = data[data.client == client].pivot(
            index="seed",
            columns="configuration",
            values=metric
        )

        effects = {}

        # Collaboration effect at each dimension
        for dim in DIMS:
            effects[f"PFTL_vs_Standalone_D{dim}"] = (
                pivot[f"PFTL_D{dim}"]
                - pivot[f"Standalone_D{dim}"]
            )

        # Dimension effects relative to D4
        for dim in [8, 16, 32]:

            sa_gain = (
                pivot[f"Standalone_D{dim}"]
                - pivot["Standalone_D4"]
            )

            pftl_gain = (
                pivot[f"PFTL_D{dim}"]
                - pivot["PFTL_D4"]
            )

            effects[f"Standalone_D{dim}_vs_D4"] = sa_gain

            effects[f"PFTL_D{dim}_vs_D4"] = pftl_gain

            effects[f"Interaction_D{dim}_vs_D4"] = (
                pftl_gain - sa_gain
            )

        for name, diff in effects.items():

            mean, sd, low, high = ci95(diff)

            p = (
                1.0 if np.all(diff == 0)
                else stats.wilcoxon(diff).pvalue
            )

            comparisons.append({
                "client": client,
                "metric": metric,
                "comparison": name,
                "n": len(diff),
                "mean_difference": mean,
                "std_difference": sd,
                "ci95_lower": low,
                "ci95_upper": high,
                "cohens_dz": (
                    mean / sd if sd > 0 else np.nan
                ),
                "p_value": p,
            })

tests = pd.DataFrame(comparisons)

# Holm correction across all 78 comparisons per metric
tests["p_holm"] = np.nan

for metric, group in tests.groupby("metric"):

    idx = group.sort_values("p_value").index
    p = tests.loc[idx, "p_value"].to_numpy()
    m = len(p)

    adjusted = np.minimum(
        1,
        np.maximum.accumulate(
            p * (m - np.arange(m))
        )
    )

    tests.loc[idx, "p_holm"] = adjusted

tests["significant"] = tests["p_holm"] < 0.05

tests.to_csv(
    OUT / "paired_statistical_tests.csv",
    index=False
)


# Print predictive performance
order = [
    f"{method}_D{dim}"
    for method in ["Standalone", "PFTL"]
    for dim in DIMS
]

for metric, title in [
    ("accuracy", "ACCURACY"),
    ("f1_macro", "MACRO-F1")
]:

    subset = summary[summary.metric == metric].copy()

    subset["Mean_SD"] = subset.apply(
        lambda r: (
            f"{100*r['mean']:.2f} "
            f"+/- {100*r['std']:.2f}"
        ),
        axis=1
    )

    print(f"\n===== {title} (%) =====")

    print(
        subset.pivot(
            index="client",
            columns="configuration",
            values="Mean_SD"
        )[order].to_string()
    )

    averages = (
        subset.groupby(["dimension", "method"])["mean"]
        .mean().unstack() * 100
    )

    averages["PFTL_minus_Standalone_pp"] = (
        averages["PFTL"] - averages["Standalone"]
    )

    print(f"\n===== {title}: CLIENT AVERAGES (%) =====")
    print(averages.round(3).to_string())

    effects = tests[tests.metric == metric].copy()

    effects["difference_pp"] = (
        100 * effects["mean_difference"]
    )

    print(f"\n===== {title}: COLLABORATION EFFECT (pp) =====")

    print(
        effects[
            effects.comparison.str.startswith(
                "PFTL_vs_Standalone"
            )
        ].pivot(
            index="client",
            columns="comparison",
            values="difference_pp"
        ).round(3).to_string()
    )

    for dim in [8, 16, 32]:

        names = [
            f"Standalone_D{dim}_vs_D4",
            f"PFTL_D{dim}_vs_D4",
            f"Interaction_D{dim}_vs_D4"
        ]

        print(
            f"\n===== {title}: "
            f"D{dim} vs D4 EFFECTS (pp) ====="
        )

        table = effects[
            effects.comparison.isin(names)
        ].pivot(
            index="client",
            columns="comparison",
            values="difference_pp"
        )[names]

        table.loc["Average"] = table.mean()

        print(table.round(3).to_string())

    print("\nSignificant comparisons:",
          effects.significant.sum(), "/", len(effects))

    print("Minimum Holm-adjusted p-value:",
          effects.p_holm.min())


# Computational and communication costs
cost = summary[
    summary.metric.isin([
        "train_time_sec",
        "parameters",
        "bytes_sent",
        "bytes_recv"
    ])
]

print("\n===== COMPUTATIONAL COST =====")

print(
    cost.pivot(
        index=["client", "metric"],
        columns="configuration",
        values="mean"
    )[order].round(3).to_string()
)

print("\n===== AVERAGE COMPUTATIONAL COST =====")

print(
    cost.groupby(
        ["configuration", "metric"]
    )["mean"].mean().unstack().loc[order]
    .round(3).to_string()
)

print("\nAnalysis saved to:", OUT.resolve())
