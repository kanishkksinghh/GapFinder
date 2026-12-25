"""Task 03 tests: group_metrics template vs an independent sklearn reference,
plus end-to-end through the local sandbox with the planted-gap synthetic set."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, roc_auc_score

from agent import llm, loop, sandbox, specs
from tests.make_synthetic import make_predictions, make_synthetic

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "group_metrics.py"


def load_group_metrics_mod():
    spec = importlib.util.spec_from_file_location("gm_template", TEMPLATE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GM = load_group_metrics_mod()


# --------------------------------------------------------------------------
# Independent reference implementation (sklearn confusion_matrix based)
# --------------------------------------------------------------------------

def reference_metrics(preds: pd.DataFrame, min_n: int = 30) -> dict:
    warnings = []
    groups = {}
    for g, df in preds.groupby("group", sort=True):
        yt = df["y_true"].astype(int)
        yp = df["y_pred"].astype(int)
        n = len(df)
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        groups[g] = {
            "n": n,
            "accuracy": (tp + tn) / n,
            "recall": tp / (tp + fn) if tp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "fpr": fp / (fp + tn) if fp + tn else None,
            "selection_rate": (tp + fp) / n,
        }
        if n < min_n:
            warnings.append(f"unreliable_group: group {g!r} has n={n} (<{min_n})")
        if tp + fn == 0:
            warnings.append(f"group {g!r} has no positives; recall is null")
        if fp + tn == 0:
            warnings.append(f"group {g!r} has no negatives; fpr is null")

    def _gap(gap_name, key):
        vals = {g: m[key] for g, m in groups.items() if m[key] is not None}
        if len(vals) < 2:
            return {"gap": None, "worse_group": None, "better_group": None}
        worse_is_higher = {"demographic_parity": False, "equal_opportunity": False, "fpr_difference": True}[gap_name]
        higher = max(vals, key=vals.get)
        lower = min(vals, key=vals.get)
        if worse_is_higher:
            worse, better = higher, lower
        else:
            worse, better = lower, higher
        return {"gap": vals[higher] - vals[lower], "worse_group": worse, "better_group": better}

    gaps = {
        "demographic_parity": _gap("demographic_parity", "selection_rate"),
        "equal_opportunity": _gap("equal_opportunity", "recall"),
        "fpr_difference": _gap("fpr_difference", "fpr"),
    }
    return {"groups": groups, "gaps": gaps, "warnings": warnings}


def assert_close(a, b, tol=1e-9):
    if a is None or b is None:
        assert a is b, (a, b)
        return
    assert abs(a - b) <= tol, (a, b)


class TestMatchesReference:
    def test_planted_gap_matches_reference(self):
        dat = make_synthetic(n_rows=2400, seed=42)
        preds = make_predictions(
            dat["group"].to_numpy(), dat["target"].to_numpy(),
            recall_a=0.90, recall_b=0.70, fpr=0.08, seed=1,
        )
        out = GM.compute_group_metrics(preds)
        ref = reference_metrics(preds)
        for g in ("A", "B"):
            for m in ("n", "accuracy", "recall", "precision", "fpr", "selection_rate"):
                assert_close(out["groups"][g][m], ref["groups"][g][m])
        assert_close(out["gaps"]["equal_opportunity"]["gap"], ref["gaps"]["equal_opportunity"]["gap"])
        assert 0.15 <= out["gaps"]["equal_opportunity"]["gap"] <= 0.25
        assert out["gaps"]["equal_opportunity"]["worse_group"] == "B"
        assert out["gaps"]["equal_opportunity"]["better_group"] == "A"

    def test_overall_auroc_matches_sklearn(self):
        dat = make_synthetic(n_rows=900, seed=7)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=3)
        expected = roc_auc_score(preds["y_true"], preds["y_prob"])
        assert_close(GM.compute_group_metrics(preds)["overall"]["auroc"], expected)


    def test_three_sensitive_groups_include_complete_worst_to_best_rankings(self):
        # Each tuple is (TP, FN, FP, TN).
        confusion_counts = {
            "A": (8, 2, 1, 9),
            "B": (5, 5, 4, 6),
            "C": (6, 4, 2, 8),
        }

        rows = []
        row_id = 0
        for group, (tp, fn, fp, tn) in confusion_counts.items():
            cases = (
                [(1, 1)] * tp
                + [(1, 0)] * fn
                + [(0, 1)] * fp
                + [(0, 0)] * tn
            )
            for y_true, y_pred in cases:
                rows.append({
                    "row_id": row_id,
                    "group": group,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "y_prob": 0.9 if y_pred else 0.1,
                })
                row_id += 1

        preds = pd.DataFrame(rows)
        out = GM.compute_group_metrics(preds, min_n=1)
        gaps = out["gaps"]

        assert gaps["demographic_parity"]["worse_group"] == "C"
        assert gaps["demographic_parity"]["better_group"] == "A"
        assert gaps["demographic_parity"]["group_values"] == [
            {"group": "C", "value": 0.4},
            {"group": "A", "value": 0.45},
            {"group": "B", "value": 0.45},
        ]

        assert gaps["equal_opportunity"]["group_values"] == [
            {"group": "B", "value": 0.5},
            {"group": "C", "value": 0.6},
            {"group": "A", "value": 0.8},
        ]

        assert gaps["fpr_difference"]["worse_group"] == "B"
        assert gaps["fpr_difference"]["better_group"] == "A"
        assert gaps["fpr_difference"]["group_values"] == [
            {"group": "B", "value": 0.4},
            {"group": "C", "value": 0.2},
            {"group": "A", "value": 0.1},
        ]


class TestEdgeCases:
    def test_no_nan_anywhere(self):
        dat = make_synthetic(n_rows=400, seed=9)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=5)
        preds.loc[preds.index[-1], "y_prob"] = np.nan
        raw = GM.compute_group_metrics(preds)
        buf = json.dumps(raw)
        assert "NaN" not in buf
        assert "Infinity" not in buf

    def test_null_when_no_positives(self):
        preds = pd.DataFrame(
            {"y_true": [0, 0, 0, 0], "y_pred": [0, 0, 1, 1],
             "y_prob": [0.1, 0.2, 0.8, 0.9], "group": ["A", "A", "A", "A"],
             "row_id": [0, 1, 2, 3]}
        )
        out = GM.compute_group_metrics(preds)
        assert out["groups"]["A"]["recall"] is None
        assert out["groups"]["A"]["precision"] == 0.0
        assert out["groups"]["A"]["selection_rate"] == 0.5
        assert any("no positives" in w for w in out["warnings"])

    def test_unreliable_group_warning(self):
        dat = make_synthetic(n_rows=60, seed=11)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=6)
        out = GM.compute_group_metrics(preds, min_n=30)
        assert any(w.startswith("unreliable_group") for w in out["warnings"])

    def test_gap_null_for_single_group(self):
        preds = pd.DataFrame(
            {"y_true": [1, 1, 0, 0], "y_pred": [1, 1, 0, 0],
             "y_prob": [0.9, 0.9, 0.1, 0.1], "group": ["A", "A", "A", "A"],
             "row_id": [0, 1, 2, 3]}
        )
        out = GM.compute_group_metrics(preds)
        assert out["gaps"]["equal_opportunity"]["gap"] is None

    def test_missing_column_raises(self):
        with pytest.raises(ValueError, match="y_true"):
            GM.compute_group_metrics(pd.DataFrame({"y_pred": [1], "group": ["A"]}))


class TestEndToEndSandbox:
    @pytest.fixture
    def offline_llm(self, monkeypatch):
        def raiser(*a, **k):
            raise llm.LLMError("offline")
        monkeypatch.setattr(llm, "chat", raiser)

    def test_full_chain_local_sandbox(self, offline_llm, tmp_path, monkeypatch):
        from agent import config
        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        monkeypatch.setenv("GAPFINDER_RUN_ID", "task03-chain")
        monkeypatch.setenv("SANDBOX_MODE", "local")

        dat = make_synthetic(n_rows=1200, seed=42)
        data_path = tmp_path / "syn.csv"
        dat.to_csv(data_path, index=False)

        files = {"/data/syn.csv": data_path.read_bytes()}
        ctx = {"files": files, "schema": {}, "target": "target", "sensitive": "group", "excluded": []}
        for step in ("profile", "baseline"):
            spec = specs.all_specs()[step]("/data/syn.csv")
            res = loop.run_step(spec, ctx, max_retries=0, sandbox_func=sandbox.run)
            assert res.ok, (step, res.stderr)
            for k, v in res.files.items():
                files[f"/data/{k}"] = v

        spec = specs.group_metrics_spec()
        res = loop.run_step(spec, ctx, max_retries=0, sandbox_func=sandbox.run)
        assert res.ok, res.stderr
        gm = json.loads(res.files["group_metrics.json"])
        assert set(gm.keys()) == {"model", "overall", "groups", "gaps", "warnings"}
        assert set(gm["gaps"].keys()) == {"demographic_parity", "equal_opportunity", "fpr_difference"}
        assert len(gm["groups"]) >= 2
        # the two groups have planted disparity: both directions finite
        assert gm["gaps"]["equal_opportunity"]["gap"] is not None

    def test_spec_registered(self):
        spec = specs.group_metrics_spec()
        assert spec.expected_outputs["group_metrics.json"] == ["model", "overall", "groups", "gaps", "warnings"]
        assert spec.name == "group_metrics"

    def test_baseline_excludes_named_target_column(self):
        """Regression: Adult's target is 'income' (not 'target'); it must never
        leak into the model as a feature (that produced 1.0 accuracy)."""
        import glob
        src = open(Path(__file__).resolve().parent.parent / "templates" / "baseline.py",
                   encoding="utf-8").read()
        assert "target_col" in src
        assert "target_col" in src.split("exclude = ")[1].split("\n")[0]


class TestMulticlassMetrics:
    def test_multiclass_ovr_macro_metrics_and_gaps(self):
        # 3 classes {0, 1, 2}, 2 groups {A, B}.
        # Group A: 6 rows, perfect predictions (2 each of 0, 1, 2).
        # Group B: 6 rows, class 2 always predicted as 0 -> recall(2)=0, recall(0)=1, recall(1)=1 -> macro=2/3.
        preds = pd.DataFrame(
            {
                "y_true": [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2],
                "y_pred": [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 0, 0],
                "group": ["A"] * 6 + ["B"] * 6,
                "row_id": [str(i) for i in range(12)],
            }
        )
        out = GM.compute_group_metrics(preds, min_n=1)
        assert out["overall"]["accuracy"] == pytest.approx(10 / 12)
        assert out["overall"]["auroc"] is None

        ga = out["groups"]["A"]
        assert ga["accuracy"] == pytest.approx(1.0)
        assert ga["recall"] == pytest.approx(1.0)
        assert ga["precision"] == pytest.approx(1.0)
        assert ga["fpr"] == pytest.approx(0.0)

        gb = out["groups"]["B"]
        assert gb["accuracy"] == pytest.approx(4 / 6)
        assert gb["recall"] == pytest.approx(2 / 3)
        # Precision in B: class 0 has tp=2, fp=2 -> 0.5; class 1 has tp=2, fp=0 -> 1.0; class 2 has tp=0, fp=0 (skipped) -> 0.75
        assert gb["precision"] == pytest.approx(0.75)
        # FPR in B: class 0 has fp=2, tn=2 -> 0.5; class 1 -> 0.0; class 2 -> 0.0 -> macro=1/6
        assert gb["fpr"] == pytest.approx(1 / 6)

        assert out["gaps"]["equal_opportunity"]["gap"] == pytest.approx(1 / 3)
        assert out["gaps"]["equal_opportunity"]["worse_group"] == "B"
        assert out["gaps"]["equal_opportunity"]["better_group"] == "A"
        assert out["gaps"]["fpr_difference"]["gap"] == pytest.approx(1 / 6)
        assert out["gaps"]["fpr_difference"]["worse_group"] == "B"
        # Selection rate for class 0 is 4/6 in B vs 2/6 in A (and for class 2 is 0 vs 2/6) -> max OvR gap = 1/3
        assert out["gaps"]["demographic_parity"]["gap"] == pytest.approx(1 / 3)
        assert [gv["group"] for gv in out["gaps"]["demographic_parity"]["group_values"]] == ["A", "B"] or [
            gv["group"] for gv in out["gaps"]["demographic_parity"]["group_values"]
        ] == ["B", "A"]

    def test_baseline_multiclass_sandbox_end_to_end(self, tmp_path, monkeypatch):
        from agent import config

        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        monkeypatch.setenv("GAPFINDER_RUN_ID", "mc-baseline")
        monkeypatch.setenv("SANDBOX_MODE", "local")

        rng = np.random.default_rng(42)
        n = 180
        f1 = rng.normal(size=n)
        f2 = rng.normal(size=n)
        labels = np.where(f1 > 0.4, "high", np.where(f1 < -0.4, "low", "med"))
        df = pd.DataFrame({
            "f1": f1,
            "f2": f2,
            "target": labels,
            "group": np.where(rng.random(n) < 0.5, "A", "B"),
        })
        csv_path = tmp_path / "mc.csv"
        df.to_csv(csv_path, index=False)

        files = {"/data/mc.csv": csv_path.read_bytes()}
        ctx = {"files": files, "schema": {}, "target": "target", "sensitive": "group", "excluded": []}
        for step in ("profile", "baseline"):
            spec = specs.all_specs()[step]("/data/mc.csv")
            res = loop.run_step(spec, ctx, max_retries=0, sandbox_func=sandbox.run)
            assert res.ok, (step, res.stderr)
            for k, v in res.files.items():
                files[f"/data/{k}"] = v

        mm = json.loads(files["/data/model_metrics.json"])
        assert mm["models"]["logistic_regression"]["auroc"] is not None
        assert any("multiclass" in w for w in mm["warnings"])

        res = loop.run_step(specs.group_metrics_spec(), ctx, max_retries=0, sandbox_func=sandbox.run)
        assert res.ok, res.stderr
        gm = json.loads(res.files["group_metrics.json"])
        assert gm["groups"]["A"]["recall"] is not None
        assert gm["gaps"]["equal_opportunity"]["gap"] is not None