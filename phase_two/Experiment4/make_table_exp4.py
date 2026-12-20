#!/usr/bin/env python3
"""Build the Experiment 4 results table (PFTL vs FedProto) from completed runs.

Reproduces the manuscript table "Final-test Macro-F1 under cross-architecture
heterogeneity and disjoint attack-label spaces" (20 matched seeds, 30 rounds).

Usage:  python make_table_exp4.py --tag paper_exp4
Output: <results>/<tag>/table_exp4.csv, table_exp4.tex, paired_test_exp4.csv
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

import fixed_protocol as fp
from run_batch import validate

PAPER_SEEDS = fp.SEEDS[:20]
PAPER_ROUNDS = 30
METHODS = ["PFTL", "FedProto"]
ARCH = dict(zip(fp.CLIENTS, ["MLP", "1D-CNN", "LSTM", "Transformer", "MLP"]))


def ci95(x):
    x = np.asarray(x, float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - half, x.mean() + half


def load(tag, seeds, rounds):
    rows, missing = [], []
    for m in METHODS:
        for s in seeds:
            run = fp.OUTPUT / tag / m / f"seed_{s}"
            st = run / "batch_status.json"
            ok = st.exists() and json.loads(st.read_text()).get("status") == "completed"
            if not ok:
                missing.append((m, s))
                continue
            rows.extend(validate(m, run, s, rounds))
    if missing:
        raise SystemExit(f"Incomplete: {len(missing)} method-seed runs missing, e.g. {missing[:5]}")
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="paper_exp4")
    p.add_argument("--rounds", type=int, default=PAPER_ROUNDS)
    p.add_argument("--seeds", type=int, nargs="+", default=PAPER_SEEDS)
    a = p.parse_args()
    df = load(a.tag, a.seeds, a.rounds)
    out = fp.OUTPUT / a.tag

    lines, recs = [], []
    for c in fp.CLIENTS + ["Overall"]:
        cells = []
        for m in METHODS:
            d = df[df.method == m]
            # Overall = per-seed mean across the five clients, then mean/SD across seeds.
            x = (d.groupby("seed").macro_f1.mean() if c == "Overall" else d[d.client_id == c].set_index("seed").macro_f1).sort_index()
            lo, hi = ci95(x)
            recs.append(dict(client=c, method=m, mean=x.mean(), sd=x.std(ddof=1), ci_low=lo, ci_high=hi, n_seeds=len(x)))
            cells.append((x.mean(), x.std(ddof=1), lo, hi))
        best = int(np.argmax([v[0] for v in cells]))
        fmt = [(r"\mathbf{%.4f \pm %.4f}" if i == best else r"%.4f \pm %.4f") % v[:2] for i, v in enumerate(cells)]
        name = c if c == "Overall" else f"C{c[6:]}"
        if c == "Overall":
            lines.append(r"\midrule")
        lines.append(f"{name} & {ARCH.get(c, '--')} & ${fmt[0]}$ & ${fmt[1]}$ \\\\")
        lines.append("   & & " + " & ".join(f"$[{v[2]:.4f},{v[3]:.4f}]$" for v in cells) + r" \\[2pt]")
    pd.DataFrame(recs).to_csv(out / "table_exp4.csv", index=False)

    tests = []
    for c in fp.CLIENTS + ["Overall"]:
        piv = (df.groupby(["seed", "method"]).macro_f1.mean() if c == "Overall"
               else df[df.client_id == c].set_index(["seed", "method"]).macro_f1).unstack()
        diff = piv["PFTL"] - piv["FedProto"]
        t = stats.ttest_rel(piv["PFTL"], piv["FedProto"])
        lo, hi = ci95(diff)
        tests.append(dict(client=c, mean_diff=diff.mean(), ci_low=lo, ci_high=hi, t=t.statistic, p=t.pvalue,
                          d_z=diff.mean() / diff.std(ddof=1)))
    pd.DataFrame(tests).to_csv(out / "paired_test_exp4.csv", index=False)

    tex = "\n".join([r"\begin{tabular}{llcc}", r"\toprule", r"Client & Architecture & PFTL & FedProto \\",
                     r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"])
    (out / "table_exp4.tex").write_text(tex + "\n")
    print(tex)
    print(pd.DataFrame(tests).round(4).to_string(index=False))
    print("Saved", out / "table_exp4.csv", out / "table_exp4.tex", out / "paired_test_exp4.csv")


if __name__ == "__main__":
    main()
