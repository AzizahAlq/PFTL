from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

out = Path("analysis/gamma")
df = pd.read_csv(out / "overall_summary.csv", index_col=0)

configs = ["G0", "G01", "G03", "G05", "G07", "G09", "G1"]
gamma = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]

f1 = df.loc[configs, "f1_macro"] * 100
sa = df.loc["Standalone", "f1_macro"] * 100

fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(gamma, f1, marker="o",
        linewidth=2, label="PFTL")

ax.axhline(sa, linestyle="--",
           linewidth=1.5, label="Standalone")

ax.axvline(0.3, linestyle=":",
           alpha=0.6, label="Reference gamma")

ax.set_xlabel(r"Global blending coefficient ($\gamma_g$)")
ax.set_ylabel("Average Macro-F1 (%)")
ax.set_xticks(gamma)
ax.set_ylim(73.5, 74.5)
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(out / "gamma_sensitivity.pdf",
            bbox_inches="tight")

fig.savefig(out / "gamma_sensitivity.png",
            dpi=300, bbox_inches="tight")

plt.close(fig)

print("Gamma sensitivity figures saved.")
