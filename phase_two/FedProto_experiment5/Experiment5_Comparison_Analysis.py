from pathlib import Path
import pandas as pd

BASE = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/Exp5/"
    "pftl_logs/attack_2of9/gate_on/seed_123"
)

MALICIOUS = {"client1", "client2"}

# ============================================================
# Find all client folders
# ============================================================

client_dirs = sorted(
    [p for p in BASE.iterdir() if p.is_dir()],
    key=lambda x: x.name
)

print("=" * 100)
print("ATTACK 2/9 — GATE ON BEHAVIOR CHECK")
print("=" * 100)
print(f"Path: {BASE}")
print(f"Clients found: {len(client_dirs)}")


# ============================================================
# Read logs
# ============================================================

comm_frames = []
metric_frames = []

for client_dir in client_dirs:

    client = client_dir.name.split("_")[0]
    role = "malicious" if client in MALICIOUS else "benign"

    comm_file = client_dir / f"{client}_comm_log.csv"
    metrics_file = client_dir / f"{client}_metrics_log.csv"

    if comm_file.exists():
        df = pd.read_csv(comm_file)
        df["client"] = client
        df["role"] = role
        df["source_file"] = str(comm_file)
        comm_frames.append(df)

    if metrics_file.exists():
        df = pd.read_csv(metrics_file)
        df["client"] = client
        df["role"] = role
        df["source_file"] = str(metrics_file)
        metric_frames.append(df)


comm = (
    pd.concat(comm_frames, ignore_index=True)
    if comm_frames else pd.DataFrame()
)

metrics = (
    pd.concat(metric_frames, ignore_index=True)
    if metric_frames else pd.DataFrame()
)


# ============================================================
# Show columns first
# ============================================================

print("\n" + "=" * 100)
print("COMM LOG COLUMNS")
print("=" * 100)

if not comm.empty:
    for col in comm.columns:
        print(col)
else:
    print("No comm logs found.")


print("\n" + "=" * 100)
print("METRICS LOG COLUMNS")
print("=" * 100)

if not metrics.empty:
    for col in metrics.columns:
        print(col)
else:
    print("No metrics logs found.")


# ============================================================
# Search automatically for gate-related columns
# ============================================================

keywords = [
    "gate",
    "accept",
    "reject",
    "validation",
    "val_",
    "decision",
    "update",
    "global",
    "local",
    "loss",
    "f1",
    "accuracy",
]

def interesting_columns(df):
    return [
        c for c in df.columns
        if any(k in c.lower() for k in keywords)
    ]


print("\n" + "=" * 100)
print("POSSIBLE GATE-RELATED COLUMNS — COMM LOG")
print("=" * 100)

comm_interesting = interesting_columns(comm)

for col in comm_interesting:
    print(col)


print("\n" + "=" * 100)
print("POSSIBLE GATE-RELATED COLUMNS — METRICS LOG")
print("=" * 100)

metric_interesting = interesting_columns(metrics)

for col in metric_interesting:
    print(col)


# ============================================================
# Print COMM log values client-by-client
# ============================================================

if not comm.empty:

    print("\n" + "=" * 100)
    print("COMM LOG — CLIENT BY CLIENT")
    print("=" * 100)

    display_cols = ["client", "role"]

    for c in comm_interesting:
        if c not in display_cols:
            display_cols.append(c)

    # Avoid printing source_file
    display_cols = [
        c for c in display_cols
        if c != "source_file"
    ]

    for client in sorted(comm["client"].unique()):

        x = comm[comm["client"] == client]

        role = x["role"].iloc[0]

        print("\n" + "-" * 100)
        print(f"{client.upper()} | {role.upper()}")
        print("-" * 100)

        print(
            x[display_cols].to_string(index=False)
        )


# ============================================================
# Automatically identify decision-like columns
# ============================================================

decision_columns = []

for col in comm.columns:

    name = col.lower()

    if (
        "accept" in name
        or "reject" in name
        or "decision" in name
        or "gate" in name
    ):
        decision_columns.append(col)


print("\n" + "=" * 100)
print("GATE DECISION SUMMARY")
print("=" * 100)

if not decision_columns:

    print(
        "No obvious gate-decision column was automatically detected."
    )

else:

    for col in decision_columns:

        print(f"\nCOLUMN: {col}")
        print("-" * 70)

        # Overall values
        print("\nOverall:")
        print(
            comm[col]
            .value_counts(dropna=False)
            .to_string()
        )

        # Per client
        print("\nPer client:")
        print(
            comm.groupby(["client", "role"])[col]
            .value_counts(dropna=False)
            .to_string()
        )


# ============================================================
# Numeric summary of gate-related COMM columns
# ============================================================

numeric_comm = [
    c for c in comm_interesting
    if c in comm.columns
    and pd.api.types.is_numeric_dtype(comm[c])
]


if numeric_comm:

    print("\n" + "=" * 100)
    print("NUMERIC COMM SUMMARY — MALICIOUS VS BENIGN")
    print("=" * 100)

    print(
        comm.groupby("role")[numeric_comm]
        .agg(["mean", "std", "min", "max"])
        .round(6)
        .to_string()
    )


# ============================================================
# Metrics summary
# ============================================================

numeric_metrics = [
    c for c in metric_interesting
    if c in metrics.columns
    and pd.api.types.is_numeric_dtype(metrics[c])
]


if not metrics.empty and numeric_metrics:

    print("\n" + "=" * 100)
    print("METRICS — MALICIOUS VS BENIGN")
    print("=" * 100)

    print(
        metrics.groupby("role")[numeric_metrics]
        .agg(["mean", "std", "min", "max"])
        .round(6)
        .to_string()
    )


# ============================================================
# Per-client metrics summary
# ============================================================

if not metrics.empty and numeric_metrics:

    print("\n" + "=" * 100)
    print("METRICS — PER CLIENT")
    print("=" * 100)

    print(
        metrics.groupby(["client", "role"])[numeric_metrics]
        .mean()
        .round(6)
        .to_string()
    )


# ============================================================
# Save combined logs for later analysis
# ============================================================

OUT = Path(
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/Exp5/"
    "comparison_results"
)

OUT.mkdir(parents=True, exist_ok=True)

if not comm.empty:
    comm.to_csv(
        OUT / "attack_2of9_gate_on_combined_comm_log.csv",
        index=False
    )

if not metrics.empty:
    metrics.to_csv(
        OUT / "attack_2of9_gate_on_combined_metrics_log.csv",
        index=False
    )


print("\n" + "=" * 100)
print("DONE")
print("=" * 100)

print("\nSaved:")
print(OUT / "attack_2of9_gate_on_combined_comm_log.csv")
print(OUT / "attack_2of9_gate_on_combined_metrics_log.csv")