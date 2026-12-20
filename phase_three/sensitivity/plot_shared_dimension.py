from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("analysis/shared_dimension")

# Load experimental results
df = pd.read_csv(OUT / "descriptive_statistics.csv")

f1 = df[df["metric"] == "f1_macro"]

means = (
    f1.groupby(["dimension", "method"])["mean"]
    .mean()
    .unstack() * 100
)

dims = [4, 8, 16, 32]
comm = [606, 849, 1332, 2295]

# Publication-quality settings
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "pdf.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(8, 4.8))

# Standalone
ax.plot(
    comm,
    means.loc[dims, "Standalone"],
    marker="s",
    linestyle="--",
    linewidth=2,
    markersize=7,
    label="Standalone"
)

# PFTL
ax.plot(
    comm,
    means.loc[dims, "PFTL"],
    marker="o",
    linestyle="-",
    linewidth=2,
    markersize=7,
    label="PFTL"
)

# Annotate performance values
for d, x in zip(dims, comm):

    sa = means.loc[d, "Standalone"]
    pftl = means.loc[d, "PFTL"]

    ax.annotate(
        f"{sa:.2f}",
        (x, sa),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=10
    )

    ax.annotate(
        f"{pftl:.2f}",
        (x, pftl),
        xytext=(0, -16),
        textcoords="offset points",
        ha="center",
        fontsize=10
    )

# Axis configuration
ax.set_xticks(comm)

ax.set_xticklabels([
    f"$d_s={d}$\n{b:,} B"
    for d, b in zip(dims, comm)
])

ax.set_xlabel(
    "Shared Dimension and PFTL Communication per Round"
)

ax.set_ylabel("Mean Macro-F1 (%)")

ax.set_ylim(70, 85)
ax.set_xlim(450, 2450)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.3
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(loc="upper left", frameon=True)

fig.tight_layout()

# Save publication-quality figures
for ext in ["png", "pdf"]:
    path = OUT / f"shared_dimension_tradeoff.{ext}"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    print("Saved:", path.resolve())

plt.close(fig)

print("\n===== MACRO-F1 VALUES (%) =====")
print(means.round(3).to_string())

