#!/usr/bin/env python3
"""Validate completed FedProto label-flipping runs without relying on process exit codes alone."""
import argparse, csv, json, math
from pathlib import Path

def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def check(run, seed, level, rounds):
    problems=[]
    def require(path):
        if not path.is_file() or path.stat().st_size==0:
            problems.append(f"missing/empty: {path.relative_to(run)}")
            return False
        return True
    server=run/"server"/"server_fedproto_aggregation_log.csv"
    if require(server):
        try:
            sr=rows(server)
            if len(sr)!=rounds: problems.append(f"server aggregated {len(sr)} rounds; expected {rounds}")
            for r in sr:
                if int(r.get("num_clients_used","0"))!=9:
                    problems.append(f"server round {r.get('server_round_after_aggregation')} used fewer than 9 clients")
                    break
        except Exception as exc: problems.append(f"invalid server aggregation log: {exc}")
    for i in range(1,10):
        c=run/f"client{i}"
        required=[
            f"client{i}_final_test_results.csv",
            f"client{i}_final_metrics.csv",
            f"client{i}_confusion_matrix.csv",
            f"client{i}_confusion_matrix_normalized.csv",
            f"client{i}_fedproto_metrics_log.csv",
            "client.log",
        ]
        for filename in required: require(c/filename)
        final=c/f"client{i}_final_test_results.csv"
        if final.is_file() and final.stat().st_size:
            try:
                data=rows(final)
                matching=[r for r in data if str(r.get("seed"))==str(seed)]
                if len(matching)!=1: problems.append(f"client{i}: expected one final row for seed {seed}, got {len(matching)}")
                else:
                    for key in ("accuracy","macro_f1","macro_recall"):
                        val=float(matching[0][key])
                        if not math.isfinite(val) or not 0<=val<=1: problems.append(f"client{i}: invalid {key}={val}")
            except Exception as exc: problems.append(f"client{i}: invalid final test CSV: {exc}")
        log=c/"client.log"
        if log.is_file():
            txt=log.read_text(errors="replace")
            flip_lines=[line for line in txt.splitlines() if "Label-flipped" in line]
            if i<=level:
                if not flip_lines: problems.append(f"client{i}: malicious but no label-flipping evidence")
            elif flip_lines: problems.append(f"client{i}: benign but label-flipping logged")
            if "Traceback (most recent call last)" in txt: problems.append(f"client{i}: Python traceback in log")
    return problems

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--results-dir",required=True)
    ap.add_argument("--seed",type=int)
    ap.add_argument("--attack-level",type=int,choices=range(4))
    ap.add_argument("--rounds",type=int,default=50)
    ap.add_argument("--summary",action="store_true")
    ap.add_argument("--quiet",action="store_true")
    a=ap.parse_args()
    root=Path(a.results_dir)
    if a.summary:
        entries=[]
        for level in range(4):
            for run in sorted((root/f"malicious_{level}").glob("seed_*")):
                if not run.is_dir(): continue
                try: seed=int(run.name.split("_")[-1])
                except ValueError: continue
                problems=check(run,seed,level,a.rounds)
                entries.append({"attack_level":level,"seed":seed,"status":"PASS" if not problems else "FAIL","issues":" | ".join(problems)})
        out=root/"validation_summary.csv"
        with out.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=["attack_level","seed","status","issues"])
            writer.writeheader();writer.writerows(entries)
        print(f"Saved {out}: {sum(x['status']=='PASS' for x in entries)}/{len(entries)} valid runs")
        return 0 if entries and all(x["status"]=="PASS" for x in entries) else 1
    if a.seed is None or a.attack_level is None:
        ap.error("--seed and --attack-level are required unless --summary")
    problems=check(root,a.seed,a.attack_level,a.rounds)
    if not a.quiet:
        print("PASS" if not problems else "FAIL")
        for issue in problems: print(" -",issue)
    return 1 if problems else 0

if __name__=="__main__":
    raise SystemExit(main())
