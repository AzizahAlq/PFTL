#!/usr/bin/env python3.10
import os
import re
import numpy as np
import pandas as pd
from collections import Counter, defaultdict

# -------------------------
# Reproducibility
# -------------------------
SEED = 123
np.random.seed(SEED)

# -------------------------
# Paths
# -------------------------
BASE_DIR = "/Users/azizahalq/Desktop/HPFTL_project/Datasets_processed/D4_CICIDS2017"

CSV_FILES = {
    "DDoS": os.path.join(BASE_DIR, "Merged01_DDoS_CIC_IDS_2017._CLEAN.csv"),
    "PortScan": os.path.join(BASE_DIR, "Merged02_PortScan_CIC_IDS_2017_CLEAN.csv"),
    "Bot": os.path.join(BASE_DIR, "Merged03_Bot_CIC_IDS_2017_CLEAN.csv"),
    "WebAttack": os.path.join(BASE_DIR, "Merged06_Web AttackBrute Force_CIC_IDS_2017_CLEAN.csv"),
    "SSH-Patator": os.path.join(BASE_DIR, "Merged07_FTB_SSH-Patator_CIC_IDS_CLEAN.csv"),
    "DoS4Types": os.path.join(BASE_DIR, "Merged08_4Types_DOS_CIC_IDS_2017_CLEAN.csv"),
}

OUT_DIR = os.path.join(BASE_DIR, "clients_10_3labels_new")
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------
# Settings
# -------------------------
N_CLIENTS = 10
SAMPLES_PER_LABEL = 7000
LABEL_COL = "Label"

# WebAttack should appear in exactly K clients (randomly selected)
WEBATTACK_IN_K_CLIENTS = 3
WEBATTACK_LABEL_MODE = "first"   # "first" or "random" (if file has multiple web labels)

# -------------------------
# Helpers
# -------------------------
def norm(x: str) -> str:
    x = str(x).replace("\ufeff", "").strip()
    x = re.sub(r"\s+", " ", x)
    return x

def sample_n(df, n):
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=SEED)

def load_df(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    if LABEL_COL not in df.columns:
        raise ValueError(f"Label column '{LABEL_COL}' not found in {path}. Columns head: {list(df.columns)[:30]}")
    df[LABEL_COL] = df[LABEL_COL].apply(norm)
    return df

# -------------------------
# Load all datasets
# -------------------------
dfs = {k: load_df(v) for k, v in CSV_FILES.items()}

# Detect BENIGN label robustly
all_labels = set()
for df in dfs.values():
    all_labels.update(df[LABEL_COL].unique().tolist())

benign_candidates = ["BENIGN", "Benign", "benign", "Normal", "NORMAL", "normal"]
BENIGN = None
for b in benign_candidates:
    if b in all_labels:
        BENIGN = b
        break
if BENIGN is None:
    raise ValueError(f"Could not find BENIGN label. Example labels: {sorted(list(all_labels))[:40]}")

print("\n===== BENIGN LABEL DETECTED =====")
print("BENIGN =", BENIGN)

# -------------------------
# Build attack pool: list of (source_name, attack_label)
# -------------------------
attack_pool = []

for name in ["DDoS", "PortScan", "Bot", "WebAttack", "SSH-Patator"]:
    labels = [l for l in dfs[name][LABEL_COL].unique().tolist() if l != BENIGN]
    if len(labels) == 0:
        raise ValueError(f"{name} has no attack labels (only benign?)")
    if len(labels) > 1:
        print(f"[WARN] {name} has multiple attack labels: {labels}. We'll include them all as separate attacks.")
    for lab in labels:
        attack_pool.append((name, lab))

dos_labels = [l for l in dfs["DoS4Types"][LABEL_COL].unique().tolist() if l != BENIGN]
if len(dos_labels) < 2:
    raise ValueError(f"DoS4Types expected multiple attacks, found: {dos_labels}")
for lab in dos_labels:
    attack_pool.append(("DoS4Types", lab))

print("\n===== ATTACK POOL (source, label) =====")
for src, lab in attack_pool:
    print(f"{src:12s} -> {lab}")

# Group by source
by_source = defaultdict(list)
for src, lab in attack_pool:
    by_source[src].append(lab)

# Pick ONE webattack label to represent "WebAttack" in clients (you can change to random)
web_labels = by_source.get("WebAttack", [])
if len(web_labels) == 0:
    raise ValueError("WebAttack source has no attack labels!")

if WEBATTACK_LABEL_MODE == "random":
    WEB_LAB = str(np.random.choice(web_labels))
else:
    WEB_LAB = web_labels[0]

WEB_ATTACK_TUPLE = ("WebAttack", WEB_LAB)

print("\n===== WEBATTACK CONFIG =====")
print(f"WebAttack will appear in exactly {WEBATTACK_IN_K_CLIENTS} clients.")
print("Chosen WebAttack label:", WEB_LAB)

# -------------------------
# Client plan: 2 attacks per client
# -------------------------
clients = [f"client{str(i+1).zfill(2)}" for i in range(N_CLIENTS)]
client_attacks = {c: [] for c in clients}

# ✅ FIX: define attack_counts BEFORE using it
attack_counts = Counter()  # counts how many clients already got each (src,label)

# Randomly select which clients will contain WebAttack (NOT fixed IDs)
if WEBATTACK_IN_K_CLIENTS > N_CLIENTS:
    raise ValueError("WEBATTACK_IN_K_CLIENTS cannot be > N_CLIENTS")

web_clients = list(np.random.choice(clients, size=WEBATTACK_IN_K_CLIENTS, replace=False))
web_clients = sorted(web_clients)

for c in web_clients:
    client_attacks[c].append(WEB_ATTACK_TUPLE)
    attack_counts[WEB_ATTACK_TUPLE] += 1

print("Selected WebAttack clients:", web_clients)

# Build a pool EXCLUDING WebAttack for other selections (so only chosen clients see it)
attack_pool_no_web = [a for a in attack_pool if a[0] != "WebAttack"]

def pick_attack_for_client(c, pool, avoid_sources=None):
    avoid_sources = avoid_sources or set()
    used = set(client_attacks[c])

    cand = [a for a in pool if (a not in used and a[0] not in avoid_sources)]
    if not cand:
        return None

    cand = sorted(cand, key=lambda a: (attack_counts[a], np.random.rand()))
    return cand[0]

# Fill each client until it has 2 attacks
for c in clients:
    while len(client_attacks[c]) < 2:
        # If this client is NOT in web_clients, do not allow WebAttack at all
        pool = attack_pool if c in web_clients else attack_pool_no_web

        avoid_sources = set([a[0] for a in client_attacks[c]])  # avoid same source twice
        a = pick_attack_for_client(c, pool=pool, avoid_sources=avoid_sources)

        if a is None:
            # relax "avoid_sources" if needed
            a = pick_attack_for_client(c, pool=pool, avoid_sources=set())

        if a is None:
            raise RuntimeError(f"Could not pick attack for {c}. Check attack pools and constraints.")

        client_attacks[c].append(a)
        attack_counts[a] += 1

# -------------------------
# Create client CSVs (BENIGN + attack1 + attack2)
# -------------------------
summary = []
attack_appearance = Counter()

for c in clients:
    a1, a2 = client_attacks[c]

    # BENIGN sampled from a1 source (it includes benign)
    df_benign = dfs[a1[0]][dfs[a1[0]][LABEL_COL] == BENIGN]
    df_a1 = dfs[a1[0]][dfs[a1[0]][LABEL_COL] == a1[1]]
    df_a2 = dfs[a2[0]][dfs[a2[0]][LABEL_COL] == a2[1]]

    parts = [
        sample_n(df_benign, SAMPLES_PER_LABEL),
        sample_n(df_a1, SAMPLES_PER_LABEL),
        sample_n(df_a2, SAMPLES_PER_LABEL),
    ]

    client_df = pd.concat(parts, axis=0).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    out_path = os.path.join(OUT_DIR, f"{c}.csv")
    client_df.to_csv(out_path, index=False)

    labels_used = [BENIGN, a1[1], a2[1]]
    summary.append((c, len(client_df), labels_used))
    attack_appearance[a1] += 1
    attack_appearance[a2] += 1

    print(f"[SAVED] {c} -> {out_path}")
    print(f"        labels: {BENIGN} | {a1[1]} | {a2[1]} | samples={len(client_df)}")

# -------------------------
# Final reports
# -------------------------
print("\n===== FINAL CLIENT SUMMARY =====")
for c, n, labs in summary:
    print(f"{c:8s} | samples={n:6d} | labels={labs}")

print("\n===== ATTACK APPEARANCE (in how many clients) =====")
for (src, lab), cnt in sorted(attack_appearance.items(),
                             key=lambda x: (-x[1], x[0][0], x[0][1])):
    print(f"{src:12s} | {lab:35s} -> {cnt} clients")

print(f"\nDONE. Clients saved in: {OUT_DIR}")
print(f"WebAttack label '{WEB_LAB}' appears in clients: {web_clients}")
