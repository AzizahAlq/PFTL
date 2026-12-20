#!/usr/bin/env python3
"""Server-observed FedAvg update property-inference evaluation.

Each federated run contributes one observation. Shadow runs train the
attacker; held-out runs evaluate it. No IDS metrics are used as attack features.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def vector_for_run(run: Path, client: str, first_rounds: int):
    observed = run / "server" / "observed_client_updates"
    features = []
    for round_number in range(first_rounds):
        path = observed / f"round_{round_number:03d}_{client}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing observed update: {path}")
        with np.load(path, allow_pickle=False) as archive:
            keys = sorted(
                (key for key in archive.files if key.startswith("shared_tensor_")),
                key=lambda key: int(key.rsplit("_", 1)[-1]),
            )
            if not keys:
                raise ValueError(f"No shared_tensor_* arrays in {path}")
            flattened = np.concatenate(
                [np.asarray(archive[key], dtype=np.float64).ravel() for key in keys]
            )
        if not np.isfinite(flattened).all():
            raise ValueError(f"Non-finite model updates in {path}")
        features.extend([
            float(np.log1p(np.linalg.norm(flattened))),
            float(np.mean(flattened)),
            float(np.std(flattened)),
            float(np.mean(np.abs(flattened))),
            float(np.max(np.abs(flattened))),
        ])
    return features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--target-client", default="client1")
    parser.add_argument("--first-rounds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("property_analysis"))
    parser.add_argument("--expected-seeds", type=int, default=10)
    args = parser.parse_args()
    if args.first_rounds < 1:
        parser.error("--first-rounds must be >= 1")
    rows, vectors = [], []
    for group in ("shadow", "heldout"):
        for label, prevalence in ((0, 5), (1, 15)):
            folder = (args.root / "fedavg_base" / "property_runs" / args.target_client
                      / group / f"prevalence_{prevalence:02d}pct")
            runs = sorted(folder.glob("seed_*"))
            passed = [run for run in runs if (run / "PASS").exists()]
            if len(passed) != args.expected_seeds:
                raise RuntimeError(
                    f"Expected {args.expected_seeds} PASS runs at {folder}; "
                    f"found {len(passed)} (of {len(runs)} seed directories)."
                )
            for run in passed:
                vector = vector_for_run(run, args.target_client, args.first_rounds)
                rows.append({"group": group, "property": label,
                             "seed": int(run.name.removeprefix("seed_")), "run": str(run)})
                vectors.append(vector)

    df = pd.DataFrame(rows)
    X = np.asarray(vectors, dtype=np.float64)
    y = df["property"].to_numpy(dtype=int)
    train = (df["group"] == "shadow").to_numpy()
    test = (df["group"] == "heldout").to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=3000, class_weight="balanced", random_state=42))
    model.fit(X[train], y[train])
    scores = model.predict_proba(X[test])[:, 1]
    predictions = (scores >= 0.5).astype(int)
    summary = {
        "roc_auc": float(roc_auc_score(y[test], scores)),
        "accuracy": float(accuracy_score(y[test], predictions)),
        "confusion_matrix": confusion_matrix(y[test], predictions, labels=[0, 1]).tolist(),
        "n_shadow_runs": int(train.sum()),
        "n_heldout_runs": int(test.sum()),
        "target_client": args.target_client,
        "first_rounds": args.first_rounds,
        "property_0": "5% target label",
        "property_1": "15% target label",
        "feature_count": int(X.shape[1]),
        "attack_model": "StandardScaler + balanced LogisticRegression",
    }
    output = args.output if args.output.is_absolute() else args.root / args.output
    output.mkdir(parents=True, exist_ok=True)
    df["attack_score"] = np.nan
    df["predicted_property"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[test, "attack_score"] = scores
    df.loc[test, "predicted_property"] = predictions
    df.to_csv(output / f"{args.target_client}_run_scores.csv", index=False)
    (output / f"{args.target_client}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
