#!/usr/bin/env python3
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parent
files=sorted((ROOT/"server_mia_results").glob("seed_*/plato_server_mia_all_clients.csv"))
if not files:
    print("No Plato-style server MIA CSV found.")
    print("Run python run_fedavg.py, ensure client MIA prediction NPZ exports exist, then python run_plato_server_mia.py")
    raise SystemExit(1)
rows=[]
for p in files:
    with p.open(newline="") as f:rows.extend(csv.DictReader(f))
out=ROOT/"server_mia_results"/"plato_server_mia_summary.csv"
with out.open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(f"Found {len(files)} files, {len(rows)} rows. Saved {out}")
