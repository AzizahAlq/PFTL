from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("analysis/shared_layer_depth")

df = pd.read_csv(OUT / "descriptive_statistics.csv")
df = df[df.metric == "f1_macro"]

configs = [
    ("Standalone_S1", "Standalone S1", "#9ECAE1"),
    ("Standalone_S2", "Standalone S2", "#3182BD"),
    ("PFTL_S1", "PFTL S1", "#FDAE6B"),
    ("PFTL_S2", "PFTL S2", "#E6550D"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
})

x = np.arange(6)
width = 0.19

fig, ax = plt.subplots(figsize=(10, 4.5))

for j, (config, label, color) in enumerate(configs):
    sub = df[df.configuration == config].sort_values("client")

    ax.bar(
        x + (j - 1.5) * width,
        sub["mean"] * 100,
        width,
        yerr=sub["std"] * 100,
        label=label,
        color=color,
        edgecolor="black",
        linewidth=0.5,
        capsize=3,
        error_kw={"linewidth": 0.8},
    )

ax.set_xticks(x)
ax.set_xticklabels([f"C{i}" for i in range(1, 7)])
ax.set_xlabel("Client")
ax.set_ylabel("Macro-F1 (%)")
ax.set_ylim(0, 110)
ax.set_yticks(np.arange(0, 101, 20))
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.16),
    ncol=4,
    frameon=False,
)

fig.tight_layout()

fig.savefig(
    OUT / "shared_layer_depth_macro_f1.pdf",
    bbox_inches="tight"
)

fig.savefig(
    OUT / "shared_layer_depth_macro_f1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Figures saved to:", OUT.resolve())
