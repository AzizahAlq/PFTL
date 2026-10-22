#!/usr/bin/env python3.10

import os
import re
import numpy as np
import pandas as pd
from collections import Counter


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 123
np.random.seed(SEED)


# ============================================================
# 2. PATHS
# ============================================================

EXPERIMENT_DIR = (
    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"
    "DISJOINT_ATTACK-LABEL_EXPERIMENT"
)

SOURCE_DIR = EXPERIMENT_DIR

OUT_DIR = os.path.join(
    EXPERIMENT_DIR,
    "datasets"
)

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 3. SOURCE FILES
# ============================================================

CSV_FILES = {
    "DDoS": os.path.join(
        SOURCE_DIR,
        "Merged01_DDoS_CIC_IDS_2017._CLEAN.csv"
    ),

    "PortScan": os.path.join(
        SOURCE_DIR,
        "Merged02_PortScan_CIC_IDS_2017_CLEAN.csv"
    ),

    "Bot": os.path.join(
        SOURCE_DIR,
        "Merged03_Bot_CIC_IDS_2017_CLEAN.csv"
    ),

    "WebAttack": os.path.join(
        SOURCE_DIR,
        "Merged06_Web AttackBrute Force_CIC_IDS_2017_CLEAN.csv"
    ),

    "Patator": os.path.join(
        SOURCE_DIR,
        "Merged07_FTB_SSH-Patator_CIC_IDS_CLEAN.csv"
    ),

    "DoS4Types": os.path.join(
        SOURCE_DIR,
        "Merged08_4Types_DOS_CIC_IDS_2017_CLEAN.csv"
    ),
}


# ============================================================
# 4. EXPERIMENT SETTINGS
# ============================================================

LABEL_COL = "Label"

N_CLIENTS = 5
ATTACKS_PER_CLIENT = 2

# ------------------------------------------------------------
# Balanced design:
#
# 1100 BENIGN
# + 1100 attack 1
# + 1100 attack 2
# = 3300 samples/client
#
# We use 1100 because DoS GoldenEye has only 1118 samples.
# No oversampling is performed.
# ------------------------------------------------------------

SAMPLES_PER_LABEL = 1100


# ============================================================
# 5. LABEL NORMALIZATION
# ============================================================

def normalize_label(x):
    """
    Normalize CIC-IDS-2017 label strings.

    Also repairs the corrupted separator seen in:
        Web Attack � Brute Force
    """

    x = str(x)

    x = x.replace("\ufeff", "")

    x = x.strip()

    x = re.sub(
        r"\s+",
        " ",
        x
    )

    # Repair common encoding problem
    x = x.replace(
        "Web Attack � Brute Force",
        "Web Attack - Brute Force"
    )

    x = x.replace(
        "Web Attack – Brute Force",
        "Web Attack - Brute Force"
    )

    x = x.replace(
        "Web Attack — Brute Force",
        "Web Attack - Brute Force"
    )

    return x


# ============================================================
# 6. LOAD DATASET
# ============================================================

def load_df(path):

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"\n[ERROR] File not found:\n"
            f"{path}"
        )

    df = pd.read_csv(
        path,
        low_memory=False
    )

    # Clean column names
    df.columns = (
        df.columns
        .astype(str)
        .str.replace(
            "\ufeff",
            "",
            regex=False
        )
        .str.strip()
    )

    if LABEL_COL not in df.columns:

        raise ValueError(
            f"\n[ERROR] Column '{LABEL_COL}' "
            f"was not found in:\n"
            f"{path}\n\n"
            f"Available columns:\n"
            f"{list(df.columns)}"
        )

    # Remove actual missing labels
    df = df[
        df[LABEL_COL].notna()
    ].copy()

    # Normalize labels
    df[LABEL_COL] = (
        df[LABEL_COL]
        .apply(normalize_label)
    )

    # Remove textual nan if present
    df = df[
        df[LABEL_COL].str.lower() != "nan"
    ].copy()

    df.reset_index(
        drop=True,
        inplace=True
    )

    return df


# ============================================================
# 7. ATTACK LABEL FINDER
# ============================================================

def find_label(source, keywords):
    """
    Find one attack label from a source dataset.

    BENIGN is excluded.

    Example:
        find_label("Patator", ["ftp"])
        -> FTP-Patator
    """

    labels = [
        label
        for label
        in dfs[source][LABEL_COL].unique()
        if label != BENIGN
    ]

    keywords = [
        str(k).lower()
        for k in keywords
    ]

    matches = []

    for label in labels:

        label_lower = label.lower()

        if all(
            keyword in label_lower
            for keyword in keywords
        ):

            matches.append(label)

    if len(matches) != 1:

        raise ValueError(
            f"\n[ERROR] Could not uniquely identify attack.\n"
            f"Source     : {source}\n"
            f"Keywords   : {keywords}\n"
            f"Matches    : {matches}\n"
            f"Available  : {labels}\n"
        )

    return matches[0]


# ============================================================
# 8. EXACT SAMPLING
# ============================================================

def sample_exact(
    df,
    n,
    client,
    label,
    random_state
):

    available = len(df)

    if available < n:

        raise ValueError(
            f"\n[ERROR] Not enough samples.\n"
            f"Client     : {client}\n"
            f"Label      : {label}\n"
            f"Available  : {available:,}\n"
            f"Required   : {n:,}\n"
        )

    return (
        df.sample(
            n=n,
            replace=False,
            random_state=random_state
        )
        .copy()
        .reset_index(drop=True)
    )


# ============================================================
# 9. CHECK SOURCE FILES
# ============================================================

print("\n" + "=" * 80)
print("CHECKING CIC-IDS-2017 SOURCE FILES")
print("=" * 80)

missing_files = []

for source, path in CSV_FILES.items():

    exists = os.path.exists(path)

    status = (
        "FOUND"
        if exists
        else "MISSING"
    )

    print(
        f"{source:12s} | "
        f"{status:7s} | "
        f"{path}"
    )

    if not exists:
        missing_files.append(path)


if missing_files:

    print("\nMissing files:")

    for path in missing_files:
        print("  ", path)

    raise FileNotFoundError(
        "\nOne or more CIC-IDS-2017 "
        "source files are missing."
    )


# ============================================================
# 10. LOAD ALL SOURCE DATASETS
# ============================================================

print("\n" + "=" * 80)
print("LOADING CIC-IDS-2017 DATASETS")
print("=" * 80)

dfs = {}

for source, path in CSV_FILES.items():

    print(
        f"Loading {source} ..."
    )

    dfs[source] = load_df(path)

    print(
        f"  rows = "
        f"{len(dfs[source]):,}"
    )


# ============================================================
# 11. DETECT BENIGN
# ============================================================

all_labels = set()

for df in dfs.values():

    all_labels.update(
        df[LABEL_COL]
        .unique()
        .tolist()
    )


benign_candidates = [
    "BENIGN",
    "Benign",
    "benign",
    "Normal",
    "NORMAL",
    "normal",
]


BENIGN = None

for candidate in benign_candidates:

    if candidate in all_labels:

        BENIGN = candidate
        break


if BENIGN is None:

    raise ValueError(
        "\n[ERROR] Could not detect BENIGN.\n"
        f"Available labels:\n"
        f"{sorted(all_labels)}"
    )


print("\n" + "=" * 80)
print("BENIGN LABEL")
print("=" * 80)

print(
    f"Detected BENIGN = {BENIGN}"
)


# ============================================================
# 12. SHOW AVAILABLE LABELS
# ============================================================

print("\n" + "=" * 80)
print("AVAILABLE LABELS")
print("=" * 80)


for source, df in dfs.items():

    print(
        f"\n--- {source} ---"
    )

    counts = (
        df[LABEL_COL]
        .value_counts()
    )

    for label, count in counts.items():

        print(
            f"{label:45s} -> "
            f"{count:,}"
        )


# ============================================================
# 13. DETECT ATTACK CLASSES
# ============================================================

print("\n" + "=" * 80)
print("DETECTING ATTACK CLASSES")
print("=" * 80)


# ------------------------------------------------------------
# Client 1
# ------------------------------------------------------------

DDoS = find_label(
    "DDoS",
    ["ddos"]
)

PortScan = find_label(
    "PortScan",
    ["port"]
)


# ------------------------------------------------------------
# Client 2
# ------------------------------------------------------------

Bot = find_label(
    "Bot",
    ["bot"]
)

FTP_PATATOR = find_label(
    "Patator",
    ["ftp"]
)


# ------------------------------------------------------------
# Client 3
# ------------------------------------------------------------

SSH_PATATOR = find_label(
    "Patator",
    ["ssh"]
)

DOS_HULK = find_label(
    "DoS4Types",
    ["hulk"]
)


# ------------------------------------------------------------
# Client 4
# ------------------------------------------------------------

DOS_GOLDENEYE = find_label(
    "DoS4Types",
    ["golden"]
)

DOS_SLOWLORIS = find_label(
    "DoS4Types",
    ["slowloris"]
)


# ------------------------------------------------------------
# Client 5
# ------------------------------------------------------------

DOS_SLOWHTTPTEST = find_label(
    "DoS4Types",
    ["slowhttptest"]
)

WEB_BRUTE_FORCE = find_label(
    "WebAttack",
    ["brute", "force"]
)


# ============================================================
# 14. DETECTED ATTACK SUMMARY
# ============================================================

DETECTED_ATTACKS = {

    "DDoS":
        ("DDoS", DDoS),

    "PortScan":
        ("PortScan", PortScan),

    "Bot":
        ("Bot", Bot),

    "FTP-Patator":
        ("Patator", FTP_PATATOR),

    "SSH-Patator":
        ("Patator", SSH_PATATOR),

    "DoS Hulk":
        ("DoS4Types", DOS_HULK),

    "DoS GoldenEye":
        ("DoS4Types", DOS_GOLDENEYE),

    "DoS slowloris":
        ("DoS4Types", DOS_SLOWLORIS),

    "DoS Slowhttptest":
        ("DoS4Types", DOS_SLOWHTTPTEST),

    "Web Attack - Brute Force":
        ("WebAttack", WEB_BRUTE_FORCE),
}


print("\nDetected attacks:")

for name, (source, label) in DETECTED_ATTACKS.items():

    n = len(
        dfs[source][
            dfs[source][LABEL_COL]
            == label
        ]
    )

    print(
        f"{name:25s} | "
        f"{label:40s} | "
        f"N={n:,}"
    )


# ============================================================
# 15. CHECK SAMPLE SIZE BEFORE GENERATION
# ============================================================

print("\n" + "=" * 80)
print("CHECKING ATTACK SAMPLE AVAILABILITY")
print("=" * 80)

minimum_available = None
minimum_label = None

for name, (source, label) in DETECTED_ATTACKS.items():

    available = len(
        dfs[source][
            dfs[source][LABEL_COL] == label
        ]
    )

    status = (
        "OK"
        if available >= SAMPLES_PER_LABEL
        else "INSUFFICIENT"
    )

    print(
        f"{label:40s} | "
        f"available={available:8,d} | "
        f"required={SAMPLES_PER_LABEL:5,d} | "
        f"{status}"
    )

    if (
        minimum_available is None
        or available < minimum_available
    ):

        minimum_available = available
        minimum_label = label


print(
    f"\nSmallest selected class: "
    f"{minimum_label} "
    f"({minimum_available:,})"
)


if minimum_available < SAMPLES_PER_LABEL:

    raise ValueError(
        f"\n[ERROR] SAMPLES_PER_LABEL="
        f"{SAMPLES_PER_LABEL:,} is too large.\n"
        f"Smallest class: "
        f"{minimum_label} = "
        f"{minimum_available:,}"
    )


print(
    f"\n✓ All 10 attacks contain at least "
    f"{SAMPLES_PER_LABEL:,} samples."
)


# ============================================================
# 16. FIXED CLIENT PLAN
# ============================================================
#
# C1 MLP:
#   BENIGN + DDoS + PortScan
#
# C2 CNN:
#   BENIGN + Bot + FTP-Patator
#
# C3 LSTM:
#   BENIGN + SSH-Patator + DoS Hulk
#
# C4 Transformer:
#   BENIGN + DoS GoldenEye + DoS slowloris
#
# C5 MLP:
#   BENIGN + DoS Slowhttptest
#          + Web Attack - Brute Force
#
# ============================================================

CLIENT_PLAN = {

    "client01": {

        "architecture": "MLP",

        "attacks": [
            ("DDoS", DDoS),
            ("PortScan", PortScan),
        ],
    },


    "client02": {

        "architecture": "CNN",

        "attacks": [
            ("Bot", Bot),
            ("Patator", FTP_PATATOR),
        ],
    },


    "client03": {

        "architecture": "LSTM",

        "attacks": [
            ("Patator", SSH_PATATOR),
            ("DoS4Types", DOS_HULK),
        ],
    },


    "client04": {

        "architecture": "Transformer",

        "attacks": [
            ("DoS4Types", DOS_GOLDENEYE),
            ("DoS4Types", DOS_SLOWLORIS),
        ],
    },


    "client05": {

        "architecture": "MLP",

        "attacks": [
            ("DoS4Types", DOS_SLOWHTTPTEST),
            ("WebAttack", WEB_BRUTE_FORCE),
        ],
    },
}


# ============================================================
# 17. VERIFY CLIENT PLAN
# ============================================================

print("\n" + "=" * 80)
print("VERIFYING CLIENT PLAN")
print("=" * 80)


if len(CLIENT_PLAN) != N_CLIENTS:

    raise AssertionError(
        f"Expected {N_CLIENTS} clients, "
        f"found {len(CLIENT_PLAN)}."
    )


all_assigned_attacks = []

for client, cfg in CLIENT_PLAN.items():

    if (
        len(cfg["attacks"])
        != ATTACKS_PER_CLIENT
    ):

        raise AssertionError(
            f"{client} does not have "
            f"{ATTACKS_PER_CLIENT} attacks."
        )

    for source, label in cfg["attacks"]:

        all_assigned_attacks.append(
            label
        )


attack_frequency = Counter(
    all_assigned_attacks
)


duplicate_attacks = {

    label: count

    for label, count
    in attack_frequency.items()

    if count > 1
}


if duplicate_attacks:

    raise AssertionError(
        f"\nAttack labels are not disjoint:\n"
        f"{duplicate_attacks}"
    )


if len(all_assigned_attacks) != 10:

    raise AssertionError(
        f"Expected 10 attack assignments, "
        f"found {len(all_assigned_attacks)}."
    )


if len(set(all_assigned_attacks)) != 10:

    raise AssertionError(
        "Expected exactly 10 unique attacks."
    )


print(
    "✓ Clients              = 5"
)

print(
    "✓ Attacks/client       = 2"
)

print(
    "✓ Unique attacks       = 10"
)

print(
    "✓ Attack overlap       = NONE"
)

print(
    "✓ Shared semantic label= BENIGN only"
)


# ============================================================
# 18. PRINT FINAL CLIENT PLAN
# ============================================================

print("\n" + "=" * 80)
print("FINAL CLIENT PLAN")
print("=" * 80)


for client, cfg in CLIENT_PLAN.items():

    attack1 = (
        cfg["attacks"][0][1]
    )

    attack2 = (
        cfg["attacks"][1][1]
    )

    print(
        f"{client:8s} | "
        f"{cfg['architecture']:11s} | "
        f"{BENIGN} + "
        f"{attack1} + "
        f"{attack2}"
    )


# ============================================================
# 19. BUILD GLOBAL UNIQUE BENIGN POOL
# ============================================================
#
# BENIGN is shared semantically between clients.
#
# However, the exact BENIGN records should NOT be repeated
# between clients.
#
# Therefore:
#
# 1. Collect BENIGN from all source datasets.
# 2. Remove duplicate rows.
# 3. Shuffle once.
# 4. Allocate a different BENIGN block to each client.
#
# ============================================================

print("\n" + "=" * 80)
print("PREPARING NON-OVERLAPPING BENIGN SAMPLES")
print("=" * 80)


benign_parts = []

for source, df in dfs.items():

    benign_df = df[
        df[LABEL_COL] == BENIGN
    ].copy()

    benign_parts.append(
        benign_df
    )


benign_pool = pd.concat(
    benign_parts,
    ignore_index=True
)


print(
    f"BENIGN rows before deduplication: "
    f"{len(benign_pool):,}"
)


benign_pool = (
    benign_pool
    .drop_duplicates()
    .reset_index(drop=True)
)


print(
    f"BENIGN rows after deduplication : "
    f"{len(benign_pool):,}"
)


required_benign = (
    N_CLIENTS
    * SAMPLES_PER_LABEL
)


print(
    f"BENIGN rows required            : "
    f"{required_benign:,}"
)


if len(benign_pool) < required_benign:

    raise ValueError(
        f"\n[ERROR] Need "
        f"{required_benign:,} unique "
        f"BENIGN rows but only "
        f"{len(benign_pool):,} "
        f"are available."
    )


# Shuffle BENIGN pool once
benign_pool = (
    benign_pool
    .sample(
        frac=1.0,
        random_state=SEED
    )
    .reset_index(drop=True)
)


CLIENT_BENIGN = {}


for client_index, client in enumerate(
    CLIENT_PLAN.keys()
):

    start = (
        client_index
        * SAMPLES_PER_LABEL
    )

    end = (
        start
        + SAMPLES_PER_LABEL
    )

    CLIENT_BENIGN[client] = (
        benign_pool
        .iloc[start:end]
        .copy()
        .reset_index(drop=True)
    )

    print(
        f"{client}: BENIGN rows "
        f"{start:,} to "
        f"{end - 1:,}"
    )


# ============================================================
# 20. GENERATE CLIENT DATASETS
# ============================================================

print("\n" + "=" * 80)
print("GENERATING CLIENT DATASETS")
print("=" * 80)


summary = []


for client_number, (
    client,
    cfg
) in enumerate(
    CLIENT_PLAN.items(),
    start=1
):

    architecture = (
        cfg["architecture"]
    )


    source1, attack1 = (
        cfg["attacks"][0]
    )

    source2, attack2 = (
        cfg["attacks"][1]
    )


    # --------------------------------------------------------
    # BENIGN
    # --------------------------------------------------------

    benign_sample = (
        CLIENT_BENIGN[client]
        .copy()
    )


    # --------------------------------------------------------
    # ATTACK 1
    # --------------------------------------------------------

    attack1_df = (
        dfs[source1][
            dfs[source1][LABEL_COL]
            == attack1
        ]
        .copy()
    )


    # --------------------------------------------------------
    # ATTACK 2
    # --------------------------------------------------------

    attack2_df = (
        dfs[source2][
            dfs[source2][LABEL_COL]
            == attack2
        ]
        .copy()
    )


    print(
        "\n" + "-" * 80
    )

    print(
        f"{client} | "
        f"{architecture}"
    )

    print(
        f"{BENIGN:45s} "
        f"selected="
        f"{len(benign_sample):,}"
    )

    print(
        f"{attack1:45s} "
        f"available="
        f"{len(attack1_df):,}"
    )

    print(
        f"{attack2:45s} "
        f"available="
        f"{len(attack2_df):,}"
    )


    base_state = (
        SEED
        + client_number * 100
    )


    # --------------------------------------------------------
    # SAMPLE ATTACK 1
    # --------------------------------------------------------

    attack1_sample = sample_exact(
        attack1_df,
        SAMPLES_PER_LABEL,
        client,
        attack1,
        base_state + 1
    )


    # --------------------------------------------------------
    # SAMPLE ATTACK 2
    # --------------------------------------------------------

    attack2_sample = sample_exact(
        attack2_df,
        SAMPLES_PER_LABEL,
        client,
        attack2,
        base_state + 2
    )


    # --------------------------------------------------------
    # COMBINE
    # --------------------------------------------------------

    client_df = pd.concat(
        [
            benign_sample,
            attack1_sample,
            attack2_sample,
        ],
        ignore_index=True
    )


    # --------------------------------------------------------
    # SHUFFLE CLIENT DATA
    # --------------------------------------------------------

    client_df = (
        client_df
        .sample(
            frac=1.0,
            random_state=base_state + 3
        )
        .reset_index(drop=True)
    )


    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    out_path = os.path.join(
        OUT_DIR,
        f"{client}.csv"
    )


    client_df.to_csv(
        out_path,
        index=False
    )


    # --------------------------------------------------------
    # VERIFY CLASS COUNTS
    # --------------------------------------------------------

    counts = (
        client_df[LABEL_COL]
        .value_counts()
        .to_dict()
    )


    expected_labels = {
        BENIGN,
        attack1,
        attack2,
    }


    actual_labels = set(
        counts.keys()
    )


    if actual_labels != expected_labels:

        raise AssertionError(
            f"\n{client}: incorrect labels.\n"
            f"Expected: "
            f"{expected_labels}\n"
            f"Actual:   "
            f"{actual_labels}"
        )


    for label in expected_labels:

        if (
            counts[label]
            != SAMPLES_PER_LABEL
        ):

            raise AssertionError(
                f"{client}: "
                f"{label} has "
                f"{counts[label]} samples; "
                f"expected "
                f"{SAMPLES_PER_LABEL}."
            )


    summary.append(
        {
            "client":
                client,

            "architecture":
                architecture,

            "benign_label":
                BENIGN,

            "attack_1":
                attack1,

            "attack_2":
                attack2,

            "benign_samples":
                counts[BENIGN],

            "attack_1_samples":
                counts[attack1],

            "attack_2_samples":
                counts[attack2],

            "total_samples":
                len(client_df),

            "csv_path":
                out_path,
        }
    )


    print(
        f"✓ SAVED: "
        f"{out_path}"
    )

    print(
        f"✓ Total samples: "
        f"{len(client_df):,}"
    )

    print(
        f"✓ Distribution: "
        f"{counts}"
    )


# ============================================================
# 21. VERIFY SAVED CLIENT DATASETS
# ============================================================

print("\n" + "=" * 80)
print("VERIFYING SAVED CLIENT DATASETS")
print("=" * 80)


generated_label_sets = {}
generated_attack_sets = {}


for client, cfg in CLIENT_PLAN.items():

    path = os.path.join(
        OUT_DIR,
        f"{client}.csv"
    )


    check_df = pd.read_csv(
        path,
        low_memory=False
    )


    check_df[LABEL_COL] = (
        check_df[LABEL_COL]
        .apply(normalize_label)
    )


    labels = set(
        check_df[LABEL_COL]
        .unique()
    )


    attacks = (
        labels - {BENIGN}
    )


    generated_label_sets[client] = (
        labels
    )

    generated_attack_sets[client] = (
        attacks
    )


    if BENIGN not in labels:

        raise AssertionError(
            f"{client}: BENIGN missing."
        )


    if len(labels) != 3:

        raise AssertionError(
            f"{client}: expected "
            f"3 labels, found "
            f"{labels}."
        )


    if len(attacks) != 2:

        raise AssertionError(
            f"{client}: expected "
            f"2 attacks, found "
            f"{attacks}."
        )


    print(
        f"{client:8s} | "
        f"{cfg['architecture']:11s} | "
        f"{sorted(labels)}"
    )


# ============================================================
# 22. VERIFY PAIRWISE LABEL OVERLAP
# ============================================================

print("\n" + "=" * 80)
print("PAIRWISE LABEL OVERLAP")
print("=" * 80)


client_ids = list(
    generated_label_sets.keys()
)


for i in range(
    len(client_ids)
):

    for j in range(
        i + 1,
        len(client_ids)
    ):

        ci = client_ids[i]
        cj = client_ids[j]


        label_overlap = (
            generated_label_sets[ci]
            &
            generated_label_sets[cj]
        )


        attack_overlap = (
            generated_attack_sets[ci]
            &
            generated_attack_sets[cj]
        )


        print(
            f"{ci} vs {cj} | "
            f"label overlap="
            f"{label_overlap} | "
            f"attack overlap="
            f"{attack_overlap}"
        )


        if label_overlap != {BENIGN}:

            raise AssertionError(
                f"\nUnexpected semantic "
                f"label overlap between "
                f"{ci} and {cj}:\n"
                f"{label_overlap}"
            )


        if attack_overlap:

            raise AssertionError(
                f"\nAttack overlap between "
                f"{ci} and {cj}:\n"
                f"{attack_overlap}"
            )


print(
    "\n✓ Every pair of clients "
    "shares BENIGN only."
)

print(
    "✓ No attack category is "
    "shared across clients."
)


# ============================================================
# 23. VERIFY NO EXACT ROW DUPLICATION ACROSS CLIENTS
# ============================================================

print("\n" + "=" * 80)
print("CHECKING CROSS-CLIENT ROW DUPLICATION")
print("=" * 80)


client_hash_sets = {}


for client in CLIENT_PLAN:

    path = os.path.join(
        OUT_DIR,
        f"{client}.csv"
    )


    df = pd.read_csv(
        path,
        low_memory=False
    )


    hashes = (
        pd.util.hash_pandas_object(
            df,
            index=False
        )
    )


    client_hash_sets[client] = set(
        hashes.tolist()
    )


for i in range(
    len(client_ids)
):

    for j in range(
        i + 1,
        len(client_ids)
    ):

        ci = client_ids[i]
        cj = client_ids[j]


        overlap = (
            client_hash_sets[ci]
            &
            client_hash_sets[cj]
        )


        print(
            f"{ci} vs {cj} | "
            f"duplicate rows="
            f"{len(overlap)}"
        )


        if overlap:

            raise AssertionError(
                f"\nExact row duplication "
                f"detected between "
                f"{ci} and {cj}: "
                f"{len(overlap)} rows."
            )


print(
    "\n✓ No exact sample is duplicated "
    "between clients."
)


# ============================================================
# 24. GLOBAL SEMANTIC LABEL MAP
# ============================================================
#
# IMPORTANT FOR FEDPROTO
#
# Each client will eventually use a LOCAL classifier for its
# three local classes.
#
# But FedProto's prototype server MUST identify prototypes
# using GLOBAL SEMANTIC CLASS IDs.
#
# Otherwise:
#
# C1 local class 1 = DDoS
# C2 local class 1 = Bot
#
# could incorrectly be aggregated as the same class.
#
# ============================================================

GLOBAL_LABELS = [
    BENIGN,
    DDoS,
    PortScan,
    Bot,
    FTP_PATATOR,
    SSH_PATATOR,
    DOS_HULK,
    DOS_GOLDENEYE,
    DOS_SLOWLORIS,
    DOS_SLOWHTTPTEST,
    WEB_BRUTE_FORCE,
]


if len(GLOBAL_LABELS) != 11:

    raise AssertionError(
        f"Expected 11 global classes; "
        f"found {len(GLOBAL_LABELS)}."
    )


if len(set(GLOBAL_LABELS)) != 11:

    duplicate_global_labels = [

        label

        for label, count
        in Counter(
            GLOBAL_LABELS
        ).items()

        if count > 1
    ]

    raise AssertionError(
        f"Duplicate global labels: "
        f"{duplicate_global_labels}"
    )


GLOBAL_LABEL_MAP = {

    label: class_id

    for class_id, label
    in enumerate(
        GLOBAL_LABELS
    )
}


print("\n" + "=" * 80)
print("GLOBAL SEMANTIC LABEL MAP")
print("=" * 80)


for label, class_id in (
    GLOBAL_LABEL_MAP.items()
):

    print(
        f"{class_id:2d} -> "
        f"{label}"
    )


global_map_df = pd.DataFrame(
    [
        {
            "global_class_id":
                class_id,

            "label":
                label,
        }

        for label, class_id
        in GLOBAL_LABEL_MAP.items()
    ]
)


global_map_path = os.path.join(
    OUT_DIR,
    "global_label_map.csv"
)


global_map_df.to_csv(
    global_map_path,
    index=False
)


# ============================================================
# 25. LOCAL-TO-GLOBAL LABEL MAP
# ============================================================
#
# This file is especially important for FedProto.
#
# Each client has:
#
# local ID 0 = BENIGN
# local ID 1 = attack 1
# local ID 2 = attack 2
#
# But each local class also receives its correct GLOBAL
# semantic class ID.
#
# ============================================================

mapping_rows = []


for client, cfg in CLIENT_PLAN.items():

    architecture = (
        cfg["architecture"]
    )


    client_labels = [
        BENIGN,
        cfg["attacks"][0][1],
        cfg["attacks"][1][1],
    ]


    for local_id, label in enumerate(
        client_labels
    ):

        if label == BENIGN:

            label_type = (
                "shared_benign"
            )

        else:

            label_type = (
                "client_unique_attack"
            )


        mapping_rows.append(
            {
                "client":
                    client,

                "architecture":
                    architecture,

                "local_class_id":
                    local_id,

                "global_class_id":
                    GLOBAL_LABEL_MAP[label],

                "label":
                    label,

                "label_type":
                    label_type,
            }
        )


local_global_df = pd.DataFrame(
    mapping_rows
)


local_global_path = os.path.join(
    OUT_DIR,
    "client_local_global_label_map.csv"
)


local_global_df.to_csv(
    local_global_path,
    index=False
)


# ============================================================
# 26. SAVE CLIENT MANIFEST
# ============================================================

summary_df = pd.DataFrame(
    summary
)


manifest_path = os.path.join(
    OUT_DIR,
    "client_manifest.csv"
)


summary_df.to_csv(
    manifest_path,
    index=False
)


# ============================================================
# 27. SAVE CLIENT-LABEL ASSIGNMENT
# ============================================================

assignment_rows = []


for client, cfg in CLIENT_PLAN.items():

    architecture = (
        cfg["architecture"]
    )


    # BENIGN
    assignment_rows.append(
        {
            "client":
                client,

            "architecture":
                architecture,

            "label":
                BENIGN,

            "global_class_id":
                GLOBAL_LABEL_MAP[BENIGN],

            "label_type":
                "shared_benign",
        }
    )


    # Unique attacks
    for source, attack in cfg["attacks"]:

        assignment_rows.append(
            {
                "client":
                    client,

                "architecture":
                    architecture,

                "label":
                    attack,

                "global_class_id":
                    GLOBAL_LABEL_MAP[attack],

                "label_type":
                    "client_unique_attack",
            }
        )


assignment_df = pd.DataFrame(
    assignment_rows
)


assignment_path = os.path.join(
    OUT_DIR,
    "client_label_assignment.csv"
)


assignment_df.to_csv(
    assignment_path,
    index=False
)


# ============================================================
# 28. CREATE LOG DIRECTORIES
# ============================================================

METHODS = [
    "standalone_logs",
    "pftl_logs",
    "fedproto_logs",
]


for method in METHODS:

    method_root = os.path.join(
        EXPERIMENT_DIR,
        method
    )

    os.makedirs(
        method_root,
        exist_ok=True
    )


    for client, cfg in CLIENT_PLAN.items():

        client_number = int(
            client.replace(
                "client",
                ""
            )
        )

        architecture = (
            cfg["architecture"]
            .lower()
        )


        folder_name = (
            f"client{client_number}_"
            f"{architecture}"
        )


        os.makedirs(
            os.path.join(
                method_root,
                folder_name
            ),
            exist_ok=True
        )


analysis_dir = os.path.join(
    EXPERIMENT_DIR,
    "analysis"
)

os.makedirs(
    analysis_dir,
    exist_ok=True
)


# ============================================================
# 29. FINAL REPORT
# ============================================================

print("\n" + "=" * 80)
print("FINAL EXPERIMENT SUMMARY")
print("=" * 80)


print(
    summary_df[
        [
            "client",
            "architecture",
            "benign_label",
            "attack_1",
            "attack_2",
            "total_samples",
        ]
    ].to_string(
        index=False
    )
)


print("\n" + "=" * 80)
print("EXPERIMENT CHARACTERISTICS")
print("=" * 80)


print(
    f"Clients                  : "
    f"{N_CLIENTS}"
)

print(
    "Architectures            : "
    "MLP, CNN, LSTM, Transformer, MLP"
)

print(
    f"Shared semantic label    : "
    f"{BENIGN}"
)

print(
    "Shared attack classes    : 0"
)

print(
    "Unique attack classes    : 10"
)

print(
    "Classes per client       : 3"
)

print(
    f"Samples per class        : "
    f"{SAMPLES_PER_LABEL:,}"
)

print(
    f"Samples per client       : "
    f"{SAMPLES_PER_LABEL * 3:,}"
)

print(
    f"Total generated samples  : "
    f"{SAMPLES_PER_LABEL * 3 * N_CLIENTS:,}"
)


print(
    "\nMethods:"
)

print(
    "  1. Standalone"
)

print(
    "  2. PFTL"
)

print(
    "  3. FedProto"
)


# ============================================================
# 30. OUTPUT FILES
# ============================================================

print("\n" + "=" * 80)
print("OUTPUT FILES")
print("=" * 80)


print(
    f"\nExperiment root:\n"
    f"{EXPERIMENT_DIR}"
)


print(
    f"\nGenerated datasets:\n"
    f"{OUT_DIR}"
)


print(
    f"\nClient manifest:\n"
    f"{manifest_path}"
)


print(
    f"\nGlobal semantic label map:\n"
    f"{global_map_path}"
)


print(
    f"\nLocal/global label map:\n"
    f"{local_global_path}"
)


print(
    f"\nClient-label assignment:\n"
    f"{assignment_path}"
)


# ============================================================
# 31. FINAL DESIGN VERIFICATION
# ============================================================

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)


print(
    "\nVerified experimental design:"
)

print(
    "  5 heterogeneous clients"
)

print(
    "  3 labels/client"
)

print(
    "  1 shared BENIGN class"
)

print(
    "  2 unique attack classes/client"
)

print(
    "  10 unique attack classes total"
)

print(
    "  No attack-label overlap"
)

print(
    "  No exact row duplication "
    "between clients"
)


print(
    "\nFormally:"
)

print(
    "  Li = {BENIGN} ∪ Ai"
)

print(
    "  |Ai| = 2"
)

print(
    "  Li ∩ Lj = {BENIGN}, "
    "for i != j"
)

print(
    "  Ai ∩ Aj = empty, "
    "for i != j"
)


print(
    "\n✓ Dataset generation completed successfully."
)