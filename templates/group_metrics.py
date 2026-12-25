"""Per-group metrics and fairness gaps computed from predictions.csv only.

Reads /data/predictions.csv (y_true, y_pred, y_prob, group, row_id) — the same
file Mode A (baseline) and Mode B (ingest_predictions) produce — so this step
never needs a trained model object. Pure deterministic Python; no randomness.

Binary targets keep the exact two-class metrics. For multi-class targets each
class is evaluated one-vs-rest and subgroup recall, precision, and FPR are
macro-averaged over the usable classes; demographic parity reports the largest
per-class selection-rate gap. Never emits NaN: undefined metrics get null plus a
warning. JSON output matches docs/03-metrics-engine.md.
"""

from __future__ import annotations

import json
import math
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score

DEFAULTS = {"min_n": 30}


def _as_float(value):
    """float(value) but null-safe; never NaN/Infinity."""
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def compute_group_metrics(preds: pd.DataFrame, min_n: int = 30) -> dict:
    """Compute overall + per-group metrics and three fairness gaps.

    `preds` must have columns: y_true, y_pred, group, row_id and optionally
    y_prob. Binary targets encode the positive class as 1; multi-class targets
    use contiguous integer class labels.
    """
    warnings: list[str] = []
    for col in ("y_true", "y_pred", "group"):
        if col not in preds.columns:
            raise ValueError(
                f"predictions.csv missing required column {col!r}; "
                "expected y_true, y_pred, y_prob, group, row_id"
            )

    y_true = preds["y_true"].astype(int)
    y_pred = preds["y_pred"].astype(int)

    overall_acc = float((y_true == y_pred).mean())

    classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    is_multiclass = len(classes) > 2

    auroc = None
    if "y_prob" in preds.columns and preds["y_prob"].notna().any():
        prob = preds["y_prob"].astype(float)
        mask = prob.notna()
        n_present = len(pd.unique(y_true[mask]))
        if mask.sum() >= 2 and n_present == 2:
            try:
                auroc = float(roc_auc_score(y_true[mask], prob[mask]))
            except ValueError as exc:
                warnings.append(f"auroc unavailable: {exc}")
        elif n_present > 2:
            warnings.append(
                "auroc unavailable: multi-class predictions.csv does not carry "
                "per-class probabilities"
            )
        else:
            warnings.append("auroc unavailable: too few rows with valid probabilities")
    overall = {"accuracy": _as_float(overall_acc), "auroc": auroc}

    if is_multiclass:
        warnings.append(
            "multiclass target: per-group recall, precision, and fpr are "
            "one-vs-rest macro averages; demographic parity uses the largest "
            "per-class selection-rate gap"
        )

    groups: dict[str, dict] = {}
    per_class_sel: dict[str, dict[int, float]] = {}
    for group, df in preds.groupby("group", sort=True):
        g = str(group)
        n = int(len(df))
        yt = df["y_true"].astype(int)
        yp = df["y_pred"].astype(int)

        if not is_multiclass:
            tp = int(((yt == 1) & (yp == 1)).sum())
            fp = int(((yt == 0) & (yp == 1)).sum())
            fn = int(((yt == 1) & (yp == 0)).sum())
            tn = int(((yt == 0) & (yp == 0)).sum())

            accuracy = _as_float((tp + tn) / n) if n else None
            recall = _as_float(tp / (tp + fn)) if (tp + fn) else None
            precision = _as_float(tp / (tp + fp)) if (tp + fp) else None
            fpr = _as_float(fp / (fp + tn)) if (fp + tn) else None
            selection_rate = _as_float((tp + fp) / n) if n else None

            if n < min_n:
                warnings.append(f"unreliable_group: group {g!r} has n={n} (<{min_n})")
            if recall is None:
                warnings.append(f"group {g!r} has no positives; recall is null")
            if fpr is None:
                warnings.append(f"group {g!r} has no negatives; fpr is null")
        else:
            accuracy = _as_float((yt == yp).mean()) if n else None
            recalls: list[float] = []
            precisions: list[float] = []
            fprs: list[float] = []
            sels: dict[int, float] = {}
            for cls in classes:
                tp = int(((yt == cls) & (yp == cls)).sum())
                fp = int(((yt != cls) & (yp == cls)).sum())
                fn = int(((yt == cls) & (yp != cls)).sum())
                tn = int(((yt != cls) & (yp != cls)).sum())
                if (tp + fn) > 0:
                    recalls.append(tp / (tp + fn))
                if (tp + fp) > 0:
                    precisions.append(tp / (tp + fp))
                if (fp + tn) > 0:
                    fprs.append(fp / (fp + tn))
                if n > 0:
                    sels[cls] = (tp + fp) / n

            recall = _as_float(sum(recalls) / len(recalls)) if recalls else None
            precision = _as_float(sum(precisions) / len(precisions)) if precisions else None
            fpr = _as_float(sum(fprs) / len(fprs)) if fprs else None
            selection_rate = _as_float(max(sels.values())) if sels else None
            per_class_sel[g] = sels

            if n < min_n:
                warnings.append(f"unreliable_group: group {g!r} has n={n} (<{min_n})")
            if recall is None:
                warnings.append(f"group {g!r} has no positives; recall is null")
            if fpr is None:
                warnings.append(f"group {g!r} has no negatives; fpr is null")

        groups[g] = {
            "n": n,
            "accuracy": accuracy,
            "recall": recall,
            "precision": precision,
            "fpr": fpr,
            "selection_rate": selection_rate,
        }

    # Direction of "worse": for selection rate and recall, higher is better, so
    # worse = min side. For FPR, higher is worse, so worse = max side.
    _worse_is_higher = {"demographic_parity": False, "equal_opportunity": False, "fpr_difference": True}

    def _gap(key: str, label: str, worse_is_higher: bool) -> dict:
        vals = {g: m[key] for g, m in groups.items() if m[key] is not None}
        group_values = [
            {"group": group, "value": _as_float(value)}
            for group, value in sorted(
                vals.items(),
                key=lambda item: (
                    -item[1] if worse_is_higher else item[1],
                    item[0],
                ),
            )
        ]

        if len(vals) < 2:
            warnings.append(f"{label}: not computed ({len(vals)} usable group(s))")
            return {
                "gap": None,
                "worse_group": None,
                "better_group": None,
                "group_values": group_values,
            }

        higher = max(vals, key=vals.get)
        lower = min(vals, key=vals.get)
        if worse_is_higher:
            worse, better = higher, lower
        else:
            worse, better = lower, higher
        gap = vals[higher] - vals[lower]
        return {
            "gap": _as_float(gap),
            "worse_group": worse,
            "better_group": better,
            "group_values": group_values,
        }

    if not is_multiclass:
        dp_gap = _gap("selection_rate", "demographic parity (selection rate)",
                      _worse_is_higher["demographic_parity"])
    else:
        # Worst-case one-vs-rest selection-rate disparity across all classes.
        if len(per_class_sel) < 2:
            warnings.append(
                f"demographic parity (selection rate): not computed ({len(per_class_sel)} usable group(s))"
            )
            dp_gap = {"gap": None, "worse_group": None, "better_group": None,
                      "group_values": []}
        else:
            best_dp: tuple[float, str, str, dict[str, float]] | None = None
            for cls in classes:
                vals = {g: sels[cls] for g, sels in per_class_sel.items() if cls in sels}
                if len(vals) < 2:
                    continue
                higher = max(vals, key=vals.get)
                lower = min(vals, key=vals.get)
                g_val = vals[higher] - vals[lower]
                if best_dp is None or g_val > best_dp[0]:
                    best_dp = (g_val, lower, higher, vals)
            if best_dp is None:
                dp_gap = {"gap": None, "worse_group": None, "better_group": None,
                          "group_values": []}
            else:
                g_val, lower, higher, vals = best_dp
                group_values = [
                    {"group": group, "value": _as_float(value)}
                    for group, value in sorted(
                        vals.items(),
                        key=lambda item: (item[1], item[0]),
                    )
                ]
                dp_gap = {
                    "gap": _as_float(g_val),
                    "worse_group": lower,
                    "better_group": higher,
                    "group_values": group_values,
                }

    gaps = {
        "demographic_parity": dp_gap,
        "equal_opportunity": _gap("recall", "equal opportunity (recall)",
                                  _worse_is_higher["equal_opportunity"]),
        "fpr_difference": _gap("fpr", "false-positive rate",
                               _worse_is_higher["fpr_difference"]),
    }

    return {"overall": overall, "groups": groups, "gaps": gaps, "warnings": warnings}


def _load_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def main() -> None:
    config = _load_json("/data/config.json") or {}
    min_n = int(config.get("min_n", DEFAULTS["min_n"]) or DEFAULTS["min_n"])

    preds = pd.read_csv("/data/predictions.csv")
    metrics = compute_group_metrics(preds, min_n=min_n)

    # Model name is a label only: from model_metrics.json (Mode A) if present.
    model = "predictions"
    mm = _load_json("/data/model_metrics.json") or {}
    if isinstance(mm.get("best_model"), str) and mm["best_model"]:
        model = mm["best_model"]

    out = {"model": model, "overall": metrics["overall"], "groups": metrics["groups"],
           "gaps": metrics["gaps"], "warnings": metrics["warnings"]}
    with open("/outputs/group_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    n_groups = len(metrics["groups"])
    eq = metrics["gaps"]["equal_opportunity"]["gap"]
    print(f"group_metrics: {n_groups} groups, equal_opportunity gap={eq}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)