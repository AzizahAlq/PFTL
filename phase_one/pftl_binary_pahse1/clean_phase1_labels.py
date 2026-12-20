import ast
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/Users/azizahalq/Desktop/PFTL/phase_one/pftl_binary_pahse1")

for client_id in range(1, 7):
    script = BASE / f"client{client_id}_PFTL.py"
    tree = ast.parse(script.read_text())

    data_path = None

    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue

        if not any(
            isinstance(t, ast.Name) and t.id == "DATA_PATH"
            for t in node.targets
        ):
            continue

        value = node.value

        if isinstance(value, ast.Constant):
            data_path = value.value

        elif isinstance(value, ast.Call):
            if (
                isinstance(value.func, ast.Attribute)
                and value.func.attr == "get"
                and len(value.args) >= 2
            ):
                env_name = ast.literal_eval(value.args[0])
                default = ast.literal_eval(value.args[1])
                data_path = os.environ.get(env_name, default)

    if not data_path:
        raise RuntimeError(f"Cannot identify Client {client_id} dataset")

    path = Path(data_path)
    print(f"\n{'=' * 55}")
    print(f"CLIENT {client_id}: {path}")

    df = pd.read_csv(
        path,
        encoding="ISO-8859-1",
        low_memory=False
    )

    if "binary_label" not in df.columns:
        raise ValueError(f"Client {client_id}: binary_label missing")

    labels = pd.to_numeric(df["binary_label"], errors="coerce")
    valid = np.isfinite(labels) & labels.isin([0, 1])

    invalid_count = int((~valid).sum())

    print("Original rows:", len(df))
    print("Invalid labels:", invalid_count)
    print("Invalid examples:")
    print(df.loc[~valid, "binary_label"].value_counts(dropna=False).head())

    if invalid_count == 0:
        print("Dataset already valid. No changes.")
        continue

    backup = path.with_name(path.stem + "_before_label_cleaning.csv")

    if not backup.exists():
        shutil.copy2(path, backup)

    cleaned = df.loc[valid].copy()
    cleaned["binary_label"] = labels.loc[valid].astype(int)

    temp_path = path.with_name(path.name + ".tmp")
    cleaned.to_csv(temp_path, index=False)
    temp_path.replace(path)

    print("Cleaned rows:", len(cleaned))
    print("Backup:", backup)

print("\nDataset label cleaning completed.")
