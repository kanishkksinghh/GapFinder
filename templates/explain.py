"""SHAP explainability + proxy-feature check for the baseline model.

Rebuilds the model exactly like baseline.py (same preprocessing, same 70/30
seed-42 split, same best-model rule) so the model being explained IS the one
that produced the audited predictions. SHAP runs on at most 500 seeded test
rows. If `shap` is not importable, falls back to scikit-learn permutation
importance and records the choice.

Contains functions for direct use in tests (sample index, association
measures); `/data`-mapped paths only appear inside main().
"""

from __future__ import annotations

import csv as _csv
import glob
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse as sp_sparse
from scipy import stats as sp_stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
EXPLAIN_SEED = 20250925
MAX_ROWS = 500
MAX_SHAP_FEATURES = 200
MAX_CARDINALITY = 50
MIN_FEATURES_FOR_SPARSITY_GUARD = 20
MAX_ZERO_FRACTION = 0.95

warnings: list[str] = []


def load_config():
    try:
        with open("/data/config.json", "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def safe_dtype(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return series.astype(str)


def to_binary_01(values, warn):
    uniq = pd.unique(values)
    if len(uniq) != 2:
        raise ValueError(f"target must be binary, found {len(uniq)} classes")
    uniq = sorted(pd.Series(uniq).astype(str).tolist())
    mapping = {v: 1 if i == 1 else 0 for i, v in enumerate(uniq)}
    if all(isinstance(v, str) for v in uniq):
        warn.append(f"target labels encoded as 0/1: {uniq[0]} -> 0, {uniq[1]} -> 1")
    return np.array([mapping[str(v)] for v in values], dtype=int)


def encode_target(values, warn):
    """Encode binary or multi-class target values as contiguous ints 0..K-1."""
    uniq = pd.unique(values)
    if len(uniq) < 2:
        raise ValueError(f"target must have at least 2 classes, found {len(uniq)}")
    if len(uniq) == 2:
        return to_binary_01(values, warn)
    labels = sorted(pd.Series(uniq).astype(str).tolist())
    mapping = {v: i for i, v in enumerate(labels)}
    warn.append(
        f"multiclass target ({len(labels)} classes) encoded as 0..{len(labels) - 1}: "
        + ", ".join(f"{lbl} -> {i}" for i, lbl in enumerate(labels))
    )
    return np.array([mapping[str(v)] for v in values], dtype=int)


def _resolve_sensitive_cols(raw) -> list[str]:
    if isinstance(raw, list):
        cols = [str(c).strip() for c in raw if str(c).strip()]
        if len(cols) > 2:
            raise ValueError("at most 2 sensitive columns are supported")
        return cols or ["group"]
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    return ["group"]


def build_model_and_data(data_path: str, config: dict):
    """Preprocess + split exactly like baseline.py; returns everything needed."""
    target_col = config.get("target_col", "target") or "target"
    sensitive_cols = _resolve_sensitive_cols(config.get("sensitive_col", "group"))
    exclude_extra = config.get("exclude_columns", []) or []

    df = pd.read_csv(data_path)
    with open(data_path, "r", encoding="utf-8", errors="replace") as fh:
        raw_header = next(_csv.reader(fh))
    dup_header = [c for c in raw_header if raw_header.count(c) > 1]
    if dup_header:
        raise ValueError(f"duplicate column names are not supported: {dup_header}")
    y = encode_target(df[target_col], warnings)
    missing_sens = [c for c in sensitive_cols if c not in df.columns]
    if missing_sens:
        if len(sensitive_cols) == 1:
            sensitive_cols = [df.select_dtypes(include="object").columns[0]]
        else:
            raise ValueError(f"missing sensitive column(s) {missing_sens!r} required by explain")
    if len(sensitive_cols) == 1:
        groups = df[sensitive_cols[0]].astype(str)
    else:
        groups = df[sensitive_cols[0]].astype(str) + " | " + df[sensitive_cols[1]].astype(str)
    sensitive_col = sensitive_cols[0] if len(sensitive_cols) == 1 else sensitive_cols

    exclude = {"target", "group", "row_id", "id", target_col}
    exclude = exclude | set(exclude_extra) | set(sensitive_cols)
    feature_cols = [c for c in df.columns if c not in exclude]

    miss_total = int(df[feature_cols].isna().sum().sum())
    if miss_total:
        warnings.append(
            f"imputed {miss_total} missing value(s) in numeric columns with the column median")

    # Track which original column each model column came from (one-hot prefix).
    col_source = {}
    X_all = pd.DataFrame(index=df.index)
    for c in feature_cols:
        s = safe_dtype(df[c])
        if s.dtype == object:
            dummies = pd.get_dummies(s, prefix=c).astype(float)
            for dc in dummies.columns:
                col_source[dc] = c
            X_all = pd.concat([X_all, dummies], axis=1)
        else:
            num = s.fillna(s.median()).astype(float)
            if num.isna().all():  # entirely-missing numeric column
                warnings.append(f"dropped column {c!r}: all values are missing")
                continue
            X_all[c] = num
            col_source[c] = c

    row_ids = df["row_id"].astype(str) if "row_id" in df.columns else df.index.astype(str)
    try:
        Xtr, Xte, ytr, yte, grp_tr, grp_te, rid_tr, rid_te = train_test_split(
            X_all, y, groups, row_ids, test_size=0.3, stratify=y, random_state=SEED
        )
    except ValueError as exc:
        warnings.append(f"stratified split failed ({exc}); using unstratified split")
        Xtr, Xte, ytr, yte, grp_tr, grp_te, rid_tr, rid_te = train_test_split(
            X_all, y, groups, row_ids, test_size=0.3, random_state=SEED
        )

    return {
        "X_train": Xtr, "X_test": Xte, "y_train": ytr, "y_test": yte,
        "groups_test": grp_te.astype(str).reset_index(drop=True),
        "col_source": col_source, "sensitive_col": sensitive_col,
    }


def fit_best_model(Xtr, ytr, Xte, yte):
    models = {}
    lr = Pipeline([("scale", StandardScaler()),
                   ("lr", LogisticRegression(max_iter=2000, random_state=SEED))]).fit(Xtr, ytr)
    gb = GradientBoostingClassifier(random_state=SEED).fit(Xtr, ytr)
    models["logistic_regression"] = lr
    models["gradient_boosting"] = gb
    accs = {n: accuracy_score(yte, m.predict(Xte)) for n, m in models.items()}
    is_multiclass = len(np.unique(ytr)) > 2
    aurocs = {}
    for n, m in models.items():
        try:
            probs = m.predict_proba(Xte)
            if is_multiclass:
                aurocs[n] = roc_auc_score(yte, probs, multi_class="ovr", average="macro")
            else:
                aurocs[n] = roc_auc_score(yte, probs[:, 1])
        except ValueError as exc:
            warnings.append(f"AUROC for {n} unavailable: {exc}")
            aurocs[n] = None

    def score_val(name):
        return aurocs[name] if aurocs[name] is not None else accs[name]

    best = max(models, key=score_val)
    return models[best], best


# --------------------------------------------------------------------------
# Association measures (neutral language; returned as a float, no causation)
# --------------------------------------------------------------------------

def association_numeric_categorical(values: np.ndarray, categories: np.ndarray) -> float:
    """Point-biserial-style |correlation| via ANOVA eta: treats numeric vs binary."""
    cats = pd.Series(categories)
    vals = pd.Series(np.asarray(values, dtype=float))
    if cats.nunique() < 2 or vals.nunique() < 2:
        return 0.0
    try:
        f, p = sp_stats.f_oneway(*[vals[cats == c] for c in cats.unique()])
        n = len(vals)
        k = cats.nunique()
        if f < 0:
            return 0.0
        eta_sq = f * (k - 1) / (f * (k - 1) + n - k) if n > k else 0.0
        return float(np.sqrt(max(0.0, eta_sq)))
    except Exception:
        return 0.0


def association_cat_cat(a: np.ndarray, b: np.ndarray) -> float:
    """Cramer's V between two categorical vectors."""
    table = pd.crosstab(pd.Series(a), pd.Series(b)).to_numpy()
    if table.shape[0] < 2 or table.shape[1] < 2 or table.sum() == 0:
        return 0.0
    n = table.sum()
    try:
        chi2 = sp_stats.chi2_contingency(table, correction=False)[0]
    except Exception:
        return 0.0
    k_min = min(table.shape) - 1
    if k_min == 0:
        return 0.0
    return float(np.sqrt(max(0.0, chi2 / (n * k_min))))


def association_numeric_numeric(a: np.ndarray, b: np.ndarray) -> float:
    m = ~(np.isnan(a) & np.isnan(b))
    a, b = np.asarray(a, float)[m], np.asarray(b, float)[m]
    if len(a) < 5:
        return 0.0
    r, _ = sp_stats.pearsonr(a, b)
    if np.isnan(r):
        return 0.0
    return float(abs(r))


def association_with_sensitive(feature_series, sensitive_series) -> float:
    feat = np.asarray(feature_series)
    sens = np.asarray(sensitive_series)
    if pd.api.types.is_numeric_dtype(feature_series) and pd.api.types.is_numeric_dtype(sensitive_series):
        return association_numeric_numeric(feat, sens)
    if pd.api.types.is_numeric_dtype(feature_series):
        return association_numeric_categorical(feat, sens.astype(str))
    if pd.api.types.is_numeric_dtype(sensitive_series):
        return association_numeric_categorical(sens.astype(float), feat.astype(str))
    return association_cat_cat(feat.astype(str), sens.astype(str))


def _high_cardinality_columns(
    columns, col_source: dict[str, str], max_cardinality: int
) -> dict[str, int]:
    """Return {source_column: encoded_count} for columns exceeding max_cardinality."""
    counts: dict[str, int] = {}
    for col in columns:
        src = col_source.get(col, col)
        counts[src] = counts.get(src, 0) + 1
    return {src: cnt for src, cnt in counts.items() if cnt > max_cardinality}


def _compute_shap_matrix(
    model,
    X_sample: pd.DataFrame,
    col_source: dict[str, str] | None = None,
    max_features: int = MAX_SHAP_FEATURES,
    max_cardinality: int = MAX_CARDINALITY,
):
    """Return 2D SHAP matrix (n_rows, n_features), or None if guarded out or unusable."""
    n_rows, n_features = X_sample.shape
    if n_rows == 0 or n_features == 0:
        warnings.append(
            f"skipped SHAP: empty feature matrix ({n_rows}x{n_features}); "
            "falling back to permutation importance"
        )
        return None
    if max_features is not None and n_features > max_features:
        warnings.append(
            f"skipped SHAP: encoded feature count ({n_features}) exceeds "
            f"max_features={max_features}; falling back to permutation importance"
        )
        return None
    if col_source and max_cardinality is not None:
        high_card = _high_cardinality_columns(X_sample.columns, col_source, max_cardinality)
        if high_card:
            detail = ", ".join(f"{k} ({v} categories)" for k, v in sorted(high_card.items()))
            warnings.append(
                f"skipped SHAP: high-cardinality one-hot column(s) exceed "
                f"max_cardinality={max_cardinality} [{detail}]; "
                "falling back to permutation importance"
            )
            return None
    if sp_sparse.issparse(X_sample):
        warnings.append(
            f"skipped SHAP: sparse input matrix ({n_rows}x{n_features}) is not "
            "supported safely; falling back to permutation importance"
        )
        return None
    try:
        samples = X_sample.to_numpy()
    except MemoryError as exc:
        warnings.append(
            f"SHAP input densification ran out of memory ({exc or 'MemoryError'}); "
            "falling back to permutation importance"
        )
        return None
    if n_features >= MIN_FEATURES_FOR_SPARSITY_GUARD:
        zero_fraction = float(np.mean(samples == 0))
        if zero_fraction >= MAX_ZERO_FRACTION:
            warnings.append(
                f"skipped SHAP: encoded matrix is too sparse ({zero_fraction:.0%} "
                f"zero values across {n_features} features); "
                "falling back to permutation importance"
            )
            return None
    try:
        import shap
    except Exception as exc:
        warnings.append(f"shap unavailable ({exc}); using permutation importance")
        return None
    try:
        if isinstance(model, Pipeline) and "lr" in model.named_steps:
            # Linear explainer works in the scaled space; column order is unchanged.
            scaled = model.named_steps["scale"].transform(samples)
            explainer = shap.LinearExplainer(model.named_steps["lr"], scaled)
            values = explainer(scaled)
        else:
            explainer = shap.TreeExplainer(model)
            values = explainer(samples)
        raw = np.asarray(values.values if hasattr(values, "values") else values)
        if raw.ndim == 3:
            if raw.shape[2] == 2:
                raw = raw[:, :, 1]
            elif raw.shape[2] == 1:
                raw = raw[:, :, 0]
            else:
                warnings.append(
                    f"SHAP returned unexpected 3D shape {raw.shape}; "
                    "falling back to permutation importance"
                )
                return None
        if raw.ndim != 2 or raw.shape != (n_rows, n_features):
            warnings.append(
                f"SHAP returned unexpected shape {raw.shape} for input "
                f"({n_rows}, {n_features}); falling back to permutation importance"
            )
            return None
        if not np.all(np.isfinite(raw)):
            warnings.append(
                "SHAP returned non-finite or misaligned importance values; "
                "falling back to permutation importance"
            )
            return None
    except MemoryError as exc:
        warnings.append(
            f"SHAP computation ran out of memory ({exc or 'MemoryError'}); "
            "falling back to permutation importance"
        )
        return None
    except (ValueError, IndexError, TypeError, AttributeError) as exc:
        warnings.append(
            f"SHAP computation failed due to shape or value error ({exc}); "
            "falling back to permutation importance"
        )
        return None
    except Exception as exc:
        warnings.append(f"shap computation failed ({exc}); using permutation importance")
        return None
    return raw


def _mean_abs_shap(
    model,
    X_sample: pd.DataFrame,
    col_source: dict[str, str] | None = None,
    max_features: int = MAX_SHAP_FEATURES,
    max_cardinality: int = MAX_CARDINALITY,
):
    """Return per-column mean |SHAP|, or None if shap is guarded out or unusable."""
    raw = _compute_shap_matrix(
        model,
        X_sample,
        col_source=col_source,
        max_features=max_features,
        max_cardinality=max_cardinality,
    )
    if raw is None:
        return None
    return np.abs(raw).mean(axis=0)


def permutation_importance_fallback(model, Xtr, ytr, Xte, yte, feature_names):
    try:
        scoring = "accuracy" if len(np.unique(yte)) > 2 else "roc_auc"
        res = permutation_importance(model, Xte, yte, n_repeats=5, random_state=EXPLAIN_SEED,
                                     scoring=scoring, n_jobs=1)
        return dict(zip(feature_names, res.importances_mean))
    except Exception as exc:
        warnings.append(f"permutation importance failed ({exc}); returning empty summary")
        return {}


def aggregate_importances(
    importance_map: dict[str, float], col_source: dict[str, str]
) -> dict[str, float]:
    """Aggregate one-hot encoded feature importances back to source column names."""
    aggregated: dict[str, float] = {}
    for col, val in importance_map.items():
        src = col_source.get(col, col)
        aggregated[src] = aggregated.get(src, 0.0) + float(val)
    return aggregated


def _reconstruct_category(x_sample: pd.DataFrame, dummy_cols: list[str]) -> pd.Series:
    """Reconstruct a single categorical Series from one-hot encoded columns."""
    sub = x_sample[dummy_cols]
    row_sums = sub.sum(axis=1)
    cats = sub.idxmax(axis=1).astype(str)
    if (row_sums == 0).any():
        cats = cats.where(row_sums != 0, "__other__")
    return cats


def compute_per_group_shap(
    shap_matrix: np.ndarray | None,
    x_sample: pd.DataFrame,
    sens_sample: pd.Series,
    col_source: dict[str, str] | None = None,
    *,
    top_k: int = 5,
) -> tuple[dict[str, list[dict]], list[dict]]:
    """Compute top-k SHAP drivers per group and cross-group importance differences."""
    if shap_matrix is None or len(x_sample) == 0 or shap_matrix.shape != x_sample.shape:
        return {}, []

    source_map = col_source or {}
    sens_vals = sens_sample.astype(str).to_numpy()
    unique_groups = sorted(set(sens_vals))
    if not unique_groups:
        return {}, []

    per_group_full: dict[str, dict[str, float]] = {}
    per_group_top: dict[str, list[dict]] = {}
    cols = list(x_sample.columns)

    for grp in unique_groups:
        mask = sens_vals == grp
        if not np.any(mask):
            continue
        mean_abs_grp = np.abs(shap_matrix[mask]).mean(axis=0)
        raw_map = dict(zip(cols, mean_abs_grp))
        agg = aggregate_importances(raw_map, source_map)
        clean_agg = {
            k: (float(v) if np.isfinite(v) else 0.0) for k, v in agg.items()
        }
        per_group_full[grp] = clean_agg
        ranked = sorted(clean_agg, key=lambda s: (-clean_agg[s], s))[:top_k]
        per_group_top[grp] = [
            {
                "feature": src,
                "source_column": src,
                "value": clean_agg[src],
            }
            for src in ranked
        ]

    cross_group_diff: list[dict] = []
    if len(per_group_full) >= 2:
        all_sources = sorted({src for g_map in per_group_full.values() for src in g_map})
        for src in all_sources:
            g_vals = {grp: per_group_full[grp].get(src, 0.0) for grp in unique_groups if grp in per_group_full}
            max_grp = max(g_vals, key=lambda g: (g_vals[g], g))
            min_grp = min(g_vals, key=lambda g: (g_vals[g], g))
            diff = float(g_vals[max_grp] - g_vals[min_grp])
            cross_group_diff.append(
                {
                    "feature": src,
                    "diff": diff,
                    "max_group": max_grp,
                    "max_value": g_vals[max_grp],
                    "min_group": min_grp,
                    "min_value": g_vals[min_grp],
                    "group_values": g_vals,
                }
            )
        cross_group_diff.sort(key=lambda item: (-item["diff"], item["feature"]))
        cross_group_diff = cross_group_diff[:10]

    return per_group_top, cross_group_diff


def make_summary(
    best,
    ctx,
    importance_map,
    x_sample: pd.DataFrame,
    sens_sample,
    shap_matrix: np.ndarray | None = None,
) -> dict:
    col_source = ctx.get("col_source", {})
    present_map = {c: importance_map[c] for c in x_sample.columns if c in importance_map}
    agg_importance = aggregate_importances(present_map, col_source)

    source_cols: dict[str, list[str]] = {}
    for c in x_sample.columns:
        if c in importance_map:
            src = col_source.get(c, c)
            source_cols.setdefault(src, []).append(c)

    top = sorted(agg_importance, key=lambda s: agg_importance[s], reverse=True)[:10]
    top_features = []
    for src in top:
        cols = source_cols[src]
        if len(cols) == 1 and cols[0] == src:
            series = x_sample[src]
        else:
            series = _reconstruct_category(x_sample, cols)
        assoc = association_with_sensitive(series, sens_sample)
        if not np.isfinite(assoc):
            assoc = 0.0
        val = float(agg_importance[src])
        if not np.isfinite(val):
            val = 0.0
        top_features.append({
            "feature": src,
            "source_column": src,
            "value": val,
            "association": round(float(assoc), 4),
            "possible_proxy": bool(assoc >= 0.3),
        })

    per_group, cross_group_diff = compute_per_group_shap(
        shap_matrix, x_sample, sens_sample, col_source=col_source, top_k=5
    )
    return {
        "model": best,
        "top_features": top_features,
        "per_group": per_group,
        "cross_group_diff": cross_group_diff,
        "warnings": warnings,
    }


OUT_PNG = "/outputs/shap_bar.png"


def save_bar_plot(top_features, method: str = "shap") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    feat = [f["feature"] for f in top_features][::-1]
    val = [f["value"] for f in top_features][::-1]
    colors = ["#c44e52" if f["possible_proxy"] else "#4c78a8" for f in top_features][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=110)
    ax.barh(feat, val, color=colors)
    ax.set_xlabel("Importance (mean |SHAP|)" if method == "shap" else "Importance (permutation)")
    ax.set_title("What most influences the model")
    ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(OUT_PNG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config = load_config()
    csvs = [p for p in glob.glob("/data/*.csv") if "predictions" not in p]
    if len(csvs) != 1:
        raise ValueError(f"expected exactly one dataset CSV in /data, found {csvs}")
    data_path = csvs[0]

    ctx = build_model_and_data(data_path, config)
    model, best = fit_best_model(ctx["X_train"], ctx["y_train"], ctx["X_test"], ctx["y_test"])

    # Sensitive column for proxy check: group labels for the same test rows.
    sens = ctx["groups_test"] if ctx.get("groups_test") is not None else pd.Series(
        np.repeat("?", len(ctx["X_test"])))
    n = len(ctx["X_test"])
    if n > MAX_ROWS:
        rng = np.random.default_rng(EXPLAIN_SEED)
        sample_idx = np.sort(rng.choice(n, size=MAX_ROWS, replace=False))
        X_sample = ctx["X_test"].iloc[sample_idx]
        sens_sample = sens.iloc[sample_idx]
    else:
        X_sample, sens_sample, sample_idx = ctx["X_test"], sens, np.arange(n)

    shap_matrix = _compute_shap_matrix(model, X_sample, col_source=ctx["col_source"])
    method = "shap"
    if shap_matrix is not None:
        mean_abs = np.abs(shap_matrix).mean(axis=0)
        importance_map = dict(zip(ctx["X_test"].columns, mean_abs))
    else:
        method = "permutation"
        importance_map = permutation_importance_fallback(
            model, ctx["X_train"], ctx["y_train"], ctx["X_test"], ctx["y_test"],
            list(ctx["X_test"].columns))
        if not importance_map:
            raise RuntimeError("explain failed: no importance values")

    summary = make_summary(
        best, ctx, importance_map, X_sample, sens_sample, shap_matrix=shap_matrix
    )
    with open("/outputs/shap_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    if summary["top_features"]:
        save_bar_plot(summary["top_features"], method=method)

    proxies = [f["feature"] for f in summary["top_features"] if f["possible_proxy"]]
    top_name = summary["top_features"][0]["feature"] if summary["top_features"] else "none"
    print(f"explain: model={best}, top={top_name}"
          f" proxies={proxies if proxies else 'none'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)