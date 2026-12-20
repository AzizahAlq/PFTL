from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("analysis/adapter_depth")

summary = pd.read_csv(
    OUT / "descriptive_statistics.csv"
)

tests = pd.read_csv(
    OUT / "paired_statistical_tests.csv"
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
})

# Figure 1: Mean and standard deviation

f1 = summary[summary.metric == "f1_macro"]

configs = [
    "Standalone_D1",
    "Standalone_D2",
    "PFTL_D1",
    "PFTL_D2"
]

labels = [
    "Standalone D1",
    "Standalone D2",
    "PFTL D1",
    "PFTL D2"
]

x = np.arange(6)
width = 0.19

fig, ax = plt.subplots(figsize=(10, 4.8))

for j, (cfg, label) in enumerate(zip(configs, labels)):
    d = f1[f1.configuration == cfg].sort_values("client")

    ax.bar(
        x + (j-1.5)*width,
        100*d["mean"],
        width,
        yerr=100*d["std"],
        capsize=3,
        label=label,
        edgecolor="black",
        linewidth=0.5
    )

ax.set_xticks(x)
ax.set_xticklabels([f"C{i}" for i in range(1, 7)])
ax.set_ylabel("Macro-F1 (%)")
ax.set_xlabel("Client")
ax.set_ylim(0, 110)
ax.legend(ncol=2, loc="upper center")
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()

fig.savefig(OUT / "adapter_depth_macro_f1.pdf",
            bbox_inches="tight")
fig.savefig(OUT / "adapter_depth_macro_f1.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 2: Paired depth effects and 95% CIs

f1tests = tests[tests.metric == "f1_macro"]

effects = [
    "Standalone_D2_vs_D1",
    "PFTL_D2_vs_D1",
    "Depth_Collaboration_Interaction"
]

labels = [
    "Standalone depth effect",
    "PFTL depth effect",
    "Depth-collaboration interaction"
]

fig, ax = plt.subplots(figsize=(10, 5))

for j, (effect, label) in enumerate(zip(effects, labels)):
    d = f1tests[
        f1tests.comparison == effect
    ].sort_values("client")

    mean = 100*d.mean_difference.to_numpy()
    low = 100*d.ci95_lower.to_numpy()
    high = 100*d.ci95_upper.to_numpy()

    ax.errorbar(
        x + (j-1)*0.18,
        mean,
        yerr=[mean-low, high-mean],
        fmt="o",
        capsize=4,
        label=label
    )

ax.axhline(0, linestyle="--", linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels([f"C{i}" for i in range(1, 7)])
ax.set_ylabel("Macro-F1 difference (pp)")
ax.set_xlabel("Client")
ax.legend()
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()

fig.savefig(OUT / "adapter_depth_interaction.pdf",
            bbox_inches="tight")
fig.savefig(OUT / "adapter_depth_interaction.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)

print("Figures saved in:", OUT.resolve())
