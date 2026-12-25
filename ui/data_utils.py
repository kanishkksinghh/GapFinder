"""Data loading, dataset exploration, and audit-configuration validation.

These helpers compute real statistics from the uploaded DataFrame and validate
the role assignments (ground-truth target / predicted labels / scores /
sensitive attribute) before an audit starts. They are pure functions and
importable without Streamlit.
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path

# Columns often unsuitable as a binary audit target (free-text identifiers).
_IGNORE_TARGET_HINTS = (
    "name", "id", "uid", "uuid", "email", "phone", "address", "ssn",
    "card", "account", "token", "url", "lastname", "firstname", "surname",
)

MIN_GROUP_N = 30

MAX_UPLOAD_MB = 50
ALLOWED_EXT = (".csv",)


def validate_upload(filename: str | None, size: int | None, *, max_mb: int = MAX_UPLOAD_MB) -> str | None:
    """Return an error message for an invalid upload, else None."""
    if not filename:
        return "Please choose a CSV file."
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return f"Only CSV files are supported (got {ext or 'no extension'})."
    if size is not None and size > max_mb * 1024 * 1024:
        return f"File is too large. Maximum size is {max_mb} MB."
    return None


def collect_config(mode: str, columns: list[str], *, target_col: str | None = None,
                   sensitive_col: str | None = None, pred_col: str | None = None,
                   score_col: str | None = None, positive_label: str | None = None,
                   exclude_columns: list[str] | None = None,
                   held_out_confirmed: bool = False) -> tuple[dict, str | None]:
    """Build the backend config.json dict from UI selections. Returns (config, error)."""
    columns = list(columns)
    if not columns:
        return {}, "No columns found in the uploaded CSV."

    def _require(columns: list[str], name: str, field: str) -> str | None:
        if not field:
            return f"Please select the {name} column."
        if field not in columns:
            return f"The {name} column {field!r} was not found in the uploaded CSV."
        return None

    err = _require(columns, "target", target_col)
    if err:
        return {}, err
    err = _require(columns, "sensitive attribute", sensitive_col)
    if err:
        return {}, err

    mode = (mode or "train").strip().lower()
    if mode == "predictions":
        if not held_out_confirmed:
            return {}, "Please confirm these predictions come from data the model was not trained on."
        err = _require(columns, "prediction", pred_col)
        if err:
            return {}, err
        if score_col and score_col not in columns:
            return {}, f"The score column {score_col!r} was not found in the uploaded CSV."
        cfg = {
            "mode": "predictions",
            "target_col": target_col,
            "pred_col": pred_col,
            "score_col": score_col or None,
            "sensitive_col": sensitive_col,
            "positive_label": positive_label or None,
        }
    else:
        cfg = {
            "mode": "train",
            "target_col": target_col,
            "sensitive_col": sensitive_col,
            "exclude_columns": list(exclude_columns or []),
        }
    return cfg, None


# --------------------------------------------------------------------------
# Dataset summary
# --------------------------------------------------------------------------

def dataset_summary(df: pd.DataFrame) -> dict:
    """Total records / columns / missing values / duplicate records."""
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicates": int(df.duplicated().sum()),
        "n_categorical": int(df.select_dtypes(include=["object", "category"]).shape[1]),
        "n_numeric": int(df.select_dtypes(include=["number"]).shape[1]),
    }


def column_stats(df: pd.DataFrame, col: str) -> dict:
    """Statistics for one column, computed only when valid for its type."""
    s = df[col]
    non_null = s.dropna()
    n_missing = int(s.isna().sum())
    n_unique = int(s.nunique())
    stats: dict = {
        "name": col,
        "dtype": str(s.dtype),
        "n_missing": n_missing,
        "n_unique": n_unique,
        "n_non_null": int(non_null.shape[0]),
        "is_numeric": pd.api.types.is_numeric_dtype(s),
    }
    if stats["is_numeric"] and n_unique > 0:
        try:
            stats["min"] = float(non_null.min())
            stats["max"] = float(non_null.max())
            stats["mean"] = float(non_null.mean())
        except (TypeError, ValueError):
            pass
    if n_unique <= 30:
        counts = non_null.value_counts().head(12)
        stats["top_values"] = [
            {"value": str(k), "count": int(v)} for k, v in counts.items()
        ]
    return stats


# --------------------------------------------------------------------------
# Role assignment + validation
# --------------------------------------------------------------------------

ROLE_HELP = {
    "target": "Ground-truth label column. The audit compares predicted vs true outcomes; a real outcome with at least two classes (binary or multi-class) is required.",
    "sensitive": "The protected attribute (e.g. sex, race, age band). Groups are defined by its distinct values.",
    "prediction": "Your model's predicted label column. Only present in 'bring your own predictions' mode.",
    "score": "Optional model probability/score in [0, 1]. Enables AUROC and threshold diagnostics.",
    "positive": "Which value of the target counts as the 'positive' outcome. Defaults to the majority class.",
}


def infer_positive_label(series: pd.Series) -> str | None:
    """Best-guess positive class for a binary series (the larger class)."""
    counts = series.dropna().astype(str).value_counts()
    if len(counts) == 0:
        return None
    return counts.idxmax()


def validate_roles(df: pd.DataFrame, roles: dict) -> list[str]:
    """Return a list of human-readable problems with the role assignment.

    `roles` keys: target, sensitive, prediction, score, positive.
    A valid target with at least two classes (binary or multi-class) should
    produce an empty list.
    """
    problems: list[str] = []
    columns = set(df.columns)

    target = roles.get("target")
    sensitive = roles.get("sensitive")
    pred = roles.get("prediction")

    if target and target not in columns:
        problems.append(f"Target column '{target}' is not in the dataset.")
    if sensitive and sensitive not in columns:
        problems.append(f"Sensitive column '{sensitive}' is not in the dataset.")
    if pred and pred not in columns:
        problems.append(f"Prediction column '{pred}' is not in the dataset.")

    target_values: set[str] | None = None
    if target in columns:
        tcol = df[target]
        nun = int(tcol.nunique())
        if nun == 0:
            problems.append(f"Target column '{target}' is empty.")
        elif nun == 1:
            problems.append(f"Target column '{target}' has only one class; an audit needs at least two.")
        else:
            target_values = {str(v) for v in tcol.dropna().unique()}
        # Name-like heuristic warning.
        tl = target.lower().replace("_", " ").replace("-", " ")
        if any(tok in tl for tok in _IGNORE_TARGET_HINTS):
            problems.append(
                f"'{target}' looks like an identifier/name column, not a real outcome. "
                "Double-check you selected the correct target."
            )

    if sensitive in columns:
        n_groups = int(df[sensitive].nunique())
        if n_groups < 2:
            problems.append(
                f"Sensitive column '{sensitive}' has only {n_groups} group(s); need at least two to compare."
            )

    if pred in columns:
        pcol = df[pred]
        nun = int(pcol.nunique())
        target_is_multiclass = target_values is not None and len(target_values) > 2
        if target_is_multiclass:
            pred_values = {str(v) for v in pcol.dropna().unique()}
            unexpected = sorted(pred_values - target_values)
            if unexpected:
                problems.append(
                    f"Prediction column '{pred}' contains labels not present in "
                    f"target column '{target}': {unexpected}."
                )
        elif nun > 2:
            problems.append(
                f"Prediction column '{pred}' has {nun} labels. Predictions must be binary."
            )

    score = roles.get("score")
    if score and score in columns and "is_numeric" in column_stats(df, score) and not pd.api.types.is_numeric_dtype(df[score]):
        problems.append(f"Score column '{score}' is not numeric.")
    if score and score in columns and pd.api.types.is_numeric_dtype(df[score]):
        s = df[score].dropna()
        if len(s) and ((s < 0).any() or (s > 1).any()):
            problems.append(f"Score column '{score}' contains values outside [0, 1].")

    if sensitive in columns:
        n_missing_groups = int(df[sensitive].isna().sum())
        if n_missing_groups:
            problems.append(
                f"Sensitive column '{sensitive}' has {n_missing_groups} missing value(s)."
            )

    return problems


def available_metrics(roles: dict, df: pd.DataFrame | None = None) -> dict:
    """Which metric families can be computed from the supplied roles/data.

    Returns a dict of metric-name -> bool (available), so the UI can grey out
    metrics that require inputs the user did not provide.
    """
    has_target = bool(roles.get("target"))
    has_sensitive = bool(roles.get("sensitive"))
    has_pred = bool(roles.get("prediction"))
    has_score = bool(roles.get("score"))
    return {
        "positive_prediction_rate": has_pred or has_target,
        "statistical_parity": has_pred or has_target,
        "disparate_impact": has_pred or has_target,
        "tpr": has_target and has_pred,
        "fpr": has_target and has_pred,
        "fnr": has_target and has_pred,
        "equal_opportunity": has_target and has_pred,
        "equalized_odds": has_target and has_pred,
        "auroc": has_target and has_pred and has_score,
    }


def build_config(roles: dict, *, mode: str) -> dict | None:
    """Translate UI roles into the backend config.json shape. Returns None if
    the required columns for the chosen mode are missing."""
    mode = mode or "train"
    if mode == "predictions":
        if not roles.get("target") or not roles.get("prediction") or not roles.get("sensitive"):
            return None
        return {
            "mode": "predictions",
            "target_col": roles["target"],
            "pred_col": roles["prediction"],
            "score_col": roles.get("score") or None,
            "sensitive_col": roles["sensitive"],
            "positive_label": roles.get("positive") or None,
        }
    if not roles.get("target") or not roles.get("sensitive"):
        return None
    return {
        "mode": "train",
        "target_col": roles["target"],
        "sensitive_col": roles["sensitive"],
        "exclude_columns": list(roles.get("exclude") or []),
    }