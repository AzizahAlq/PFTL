#!/usr/bin/env python3
"""Summarize held-out AUC with stratified percentile bootstrap intervals.

CIs condition on the already fitted attacker and held-out run set. They do
not quantify attacker-training variability or account for window selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target-client", default="client1")
    parser.add_argument("--rounds", nargs="+", type=int, default=[5, 10, 20, 50])
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    results = []
    for count in args.rounds:
        folder = args.root / "property_analysis" / f"rounds_{count}"
        summary = json.loads((folder / f"{args.target_client}_summary.json").read_text())
        df = pd.read_csv(folder / f"{args.target_client}_run_scores.csv")
        heldout = df.loc[df.group == "heldout"].copy()
        if heldout.empty or heldout.attack_score.isna().any():
            raise ValueError(f"Missing held-out scores for {count} rounds")
        y = heldout.property.to_numpy(dtype=int)
        scores = heldout.attack_score.to_numpy(dtype=float)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(f"Need both property classes at {count} rounds")
        rng = np.random.default_rng(args.seed + count)
        class_indices = [np.flatnonzero(y == c) for c in classes]
        bootstrap_aucs = np.empty(args.bootstrap)
        for i in range(args.bootstrap):
            idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True)
                                  for ix in class_indices])
            bootstrap_aucs[i] = roc_auc_score(y[idx], scores[idx])
        lo, hi = np.percentile(bootstrap_aucs, [2.5, 97.5])
        auc = float(roc_auc_score(y, scores))
        accuracy = float(accuracy_score(y, scores >= 0.5))
        if not np.isclose(auc, summary["roc_auc"]) or not np.isclose(accuracy, summary["accuracy"]):
            raise ValueError(f"Scores and JSON disagree for {count} rounds")
        results.append({
            "target_client": args.target_client, "observed_rounds": count,
            "roc_auc": auc, "auc_ci95_lower": float(lo), "auc_ci95_upper": float(hi),
            "accuracy": accuracy, "n_shadow_runs": summary["n_shadow_runs"],
            "n_heldout_runs": len(heldout), "n_bootstrap": args.bootstrap,
            "bootstrap_seed": args.seed + count,
        })
    result_df = pd.DataFrame(results)
    output = args.root / "property_analysis" / f"{args.target_client}_round_sensitivity_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output, index=False)
    print(result_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
