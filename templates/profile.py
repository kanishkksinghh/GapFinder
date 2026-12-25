import glob
import json
import sys

import numpy as np
import pandas as pd

seed = 42
np.random.seed(seed)

OUT = "/outputs/profile.json"

warnings = []


def load_config():
    try:
        with open("/data/config.json", "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def find_data_path():
    """The pipeline uploads exactly one dataset (never predictions.csv)."""
    csvs = [p for p in glob.glob("/data/*.csv") if "predictions" not in p]
    if len(csvs) != 1:
        raise ValueError(f"expected exactly one dataset CSV in /data, found {csvs}")
    return csvs[0]


def main():
    config = load_config()
    target_col = config.get("target_col", "target") or "target"
    sensitive_col = config.get("sensitive_col", "group") or "group"

    DATA = find_data_path()
    df = pd.read_csv(DATA)
    if df.empty:
        df = pd.DataFrame()
        return

    n_rows, n_columns = df.shape
    dups = df.columns[df.columns.duplicated()].tolist()
    if dups:
        warnings.append(f"duplicate column names found: {dups}")
    columns = {col: str(dtype) for col, dtype in df.dtypes.items()}
    missing_rate = {col: float(df[col].isna().mean()) for col in df.columns}
    if target_col in df.columns:
        target_counts = {str(k): int(v) for k, v in df[target_col].value_counts().items()}
    else:
        target_counts = {}
        warnings.append(f"target column {target_col!r} not found")
    if sensitive_col in df.columns:
        group_counts = {str(k): int(v) for k, v in df[sensitive_col].value_counts().items()}
    else:
        group_counts = {}
        warnings.append(f"sensitive column {sensitive_col!r} not found")

    if len(target_counts) < 2:
        warnings.append("target has fewer than 2 classes")
    for g, c in group_counts.items():
        if c < 30:
            warnings.append(f"group {g!r} has only {c} samples (<30)")

    result = {
        "n_rows": n_rows,
        "n_columns": n_columns,
        "columns": columns,
        "missing_rate": missing_rate,
        "target_counts": target_counts,
        "group_counts": group_counts,
        "valid": len(warnings) == 0,
        "warnings": warnings,
        "data_file": DATA.rsplit("/", 1)[-1],
        "target_col": target_col,
        "sensitive_col": sensitive_col,
    }

    with open(OUT, "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    print(f"profile written: {n_rows} rows x {n_columns} cols")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)