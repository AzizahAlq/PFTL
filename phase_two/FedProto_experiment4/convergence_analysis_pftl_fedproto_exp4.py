#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT"
)

PFTL_FILE = (
    ROOT
    / "convergence_analysis_pftl_exp4"
    / "exp4_pftl_round_summary.csv"
)

FEDPROTO_FILE = (
    ROOT
    / "convergence_analysis_fedproto_exp4"
    / "exp4_fedproto_round_summary.csv"
)

OUT_DIR = ROOT / "convergence_analysis_pftl_fedproto_exp4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / "exp4_pftl_vs_fedproto_convergence.png"
OUT_PDF = OUT_DIR / "exp4_pftl_vs_fedproto_convergence.pdf"


# ============================================================
# LOAD
# ============================================================

pftl = pd.read_csv(PFTL_FILE)
fedproto = pd.read_csv(FEDPROTO_FILE)


# ============================================================
# NORMALIZE COLUMN NAMES
# ============================================================

def normalize(df, method):

    rename = {}

    # PFTL naming
    if "ci95_low" in df.columns:
        rename["ci95_low"] = "ci_low"

    if "ci95_high" in df.columns:
        rename["ci95_high"] = "ci_high"

    # FedProto naming
    if "ci95_lower" in df.columns:
        rename["ci95_lower"] = "ci_low"

    if "ci95_upper" in df.columns:
        rename["ci95_upper"] = "ci_high"

    df = df.rename(columns=rename)

    required = [
        "round",
        "mean_macro_f1",
        "ci_low",
        "ci_high",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{method}: missing columns {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    df = df[
        required
    ].copy()

    df = df.sort_values(
        "round"
    ).reset_index(drop=True)

    return df


pftl = normalize(
    pftl,
    "PFTL"
)

fedproto = normalize(
    fedproto,
    "FedProto"
)


# ============================================================
# CHECK 50 ROUNDS
# ============================================================

expected_rounds = list(
    range(1, 51)
)

if pftl["round"].tolist() != expected_rounds:
    raise ValueError(
        "PFTL does not contain exactly rounds 1--50."
    )

if fedproto["round"].tolist() != expected_rounds:
    raise ValueError(
        "FedProto does not contain exactly rounds 1--50."
    )


# ============================================================
# PRINT ENDPOINTS
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 4 — PFTL vs FEDPROTO")
print("=" * 70)

print(
    f"\nPFTL Round 50     : "
    f"{pftl.iloc[-1]['mean_macro_f1']:.6f}"
)

print(
    f"FedProto Round 50 : "
    f"{fedproto.iloc[-1]['mean_macro_f1']:.6f}"
)


# ============================================================
# FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(9.2, 5.8)
)


# -------------------------
# PFTL
# -------------------------

pftl_line, = ax.plot(
    pftl["round"],
    pftl["mean_macro_f1"],
    linewidth=2.5,
    label="PFTL"
)

pftl_color = (
    pftl_line.get_color()
)

ax.fill_between(
    pftl["round"],
    pftl["ci_low"],
    pftl["ci_high"],
    color=pftl_color,
    alpha=0.16
)


# -------------------------
# FedProto
# -------------------------

fed_line, = ax.plot(
    fedproto["round"],
    fedproto["mean_macro_f1"],
    linewidth=2.5,
    linestyle="--",
    label="FedProto"
)

fed_color = (
    fed_line.get_color()
)

ax.fill_between(
    fedproto["round"],
    fedproto["ci_low"],
    fedproto["ci_high"],
    color=fed_color,
    alpha=0.16
)


# ============================================================
# FORMAT
# ============================================================

ax.set_xlabel(
    "Communication Round",
    fontsize=12
)

ax.set_ylabel(
    "Validation Macro-F1",
    fontsize=12
)

ax.set_xlim(
    1,
    50
)

ax.set_ylim(
    0,
    1.0
)

ax.set_xticks(
    [
        1,
        5,
        10,
        15,
        20,
        25,
        30,
        35,
        40,
        45,
        50,
    ]
)

ax.tick_params(
    axis="both",
    labelsize=11
)

ax.grid(
    alpha=0.25,
    linestyle="--",
    linewidth=0.6
)

ax.legend(
    frameon=False,
    fontsize=11,
    loc="best"
)

plt.tight_layout()


# ============================================================
# SAVE
# ============================================================

plt.savefig(
    OUT_PNG,
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    OUT_PDF,
    bbox_inches="tight"
)

plt.close()


print("\nFiles created:")
print(OUT_PNG)
print(OUT_PDF)

print("\nDONE.")