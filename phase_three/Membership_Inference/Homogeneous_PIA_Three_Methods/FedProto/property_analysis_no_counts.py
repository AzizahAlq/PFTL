
#!/usr/bin/env python3
"""
FedProto Property Inference Attack — No Class Counts

Property 0: 5% target-label prevalence
Property 1: 15% target-label prevalence

Attack features:
- Prototype L2 norm
- Prototype mean
- Prototype standard deviation

Training: shadow runs
Evaluation: heldout runs

Results are saved separately to:
    property_analysis_no_counts/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent


def features(run, client, first_rounds):
    """Extract prototype statistics without class counts."""

    out = []

    for r in range(1, first_rounds + 1):
        f = (
            run
            / "server"
            / "observed_client_prototypes"
            / f"round_{r:03d}_client{client}.npz"
        )

        if not f.exists():
            raise FileNotFoundError(f)

        with np.load(f, allow_pickle=False) as z:
            for c in range(8):
                key = f"proto_{c}"

                if key in z:
                    proto = np.asarray(
                        z[key], dtype=np.float64
                    ).ravel()
                else:
                    # Preserve original missing-prototype convention.
                    proto = np.zeros(8, dtype=np.float64)

                # Class counts are excluded.
                out.extend([
                    float(np.linalg.norm(proto)),
                    float(np.mean(proto)),
                    float(np.std(proto)),
                ])

    return out


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target-client",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--first-rounds",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.first_rounds < 1:
        parser.error("first-rounds must be >= 1")

    rows = []
    X = []

    # Load completed shadow and heldout experiments.
    for group in ["shadow", "heldout"]:
        for value in [0, 1]:
            prevalence = 5 if value == 0 else 15

            base = (
                ROOT
                / "property_runs"
                / f"client{args.target_client}"
                / group
                / f"prevalence_{prevalence:02d}pct"
            )

            for run in sorted(base.glob("seed_*")):
                if not (run / "PASS").exists():
                    continue

                X.append(
                    features(
                        run,
                        args.target_client,
                        args.first_rounds,
                    )
                )

                rows.append({
                    "group": group,
                    "property": value,
                    "seed": int(run.name.split("_")[-1]),
                    "path": str(run),
                })

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError("No completed runs found.")

    train = (df["group"] == "shadow").to_numpy()
    test = (df["group"] == "heldout").to_numpy()

    if (
        set(df.loc[train, "property"]) != {0, 1}
        or set(df.loc[test, "property"]) != {0, 1}
    ):
        raise RuntimeError(
            "Both property labels are required "
            "in shadow and heldout groups."
        )

    X = np.asarray(X, dtype=np.float64)

    if not np.isfinite(X).all():
        raise RuntimeError("Non-finite features detected.")

    y_train = df.loc[train, "property"].to_numpy()
    y_test = df.loc[test, "property"].to_numpy()

    print("=" * 60)
    print("FEDPROTO PROPERTY INFERENCE — WITHOUT COUNTS")
    print("=" * 60)
    print(f"Target client: {args.target_client}")
    print(f"First rounds: {args.first_rounds}")
    print(f"Shadow runs: {train.sum()}")
    print(f"Heldout runs: {test.sum()}")
    print(f"Features per run: {X.shape[1]}")

    # Train attack classifier on shadow observations.
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        ),
    )

    clf.fit(X[train], y_train)

    # Evaluate on heldout observations.
    prob = clf.predict_proba(X[test])[:, 1]
    pred = (prob >= 0.5).astype(int)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_test,
            pred,
            average="binary",
            zero_division=0,
        )
    )

    summary = {
        "method": "FedProto",
        "attack": "Property Inference",
        "configuration": "prototype_statistics_without_counts",
        "target_client": args.target_client,
        "first_rounds": args.first_rounds,
        "features_per_run": int(X.shape[1]),
        "n_shadow": int(train.sum()),
        "n_heldout": int(test.sum()),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist(),
        "property_0": "5% target-label prevalence",
        "property_1": "15% target-label prevalence",
        "class_counts_included": False,
        "caveat": (
            "Explicit class counts are excluded. "
            "Prototype statistics and missing-class "
            "zero vectors may still reveal prevalence."
        ),
    }

    # Preserve original count-inclusive results.
    output = ROOT / "property_analysis_no_counts"
    output.mkdir(parents=True, exist_ok=True)

    predictions = df.loc[test].copy()
    predictions["probability"] = prob
    predictions["prediction"] = pred

    predictions.to_csv(
        output / "heldout_predictions.csv",
        index=False,
    )

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\nRESULTS")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
