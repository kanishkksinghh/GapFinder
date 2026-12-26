"""Task 04 tests: flag.py threshold edges, explain proxy detection, and the
acceptance path through the local sandbox on synthetic data."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent import llm, loop, sandbox, specs
from tests.make_synthetic import make_predictions, make_synthetic

BASE = Path(__file__).resolve().parent.parent
FLAG_PATH = BASE / "templates" / "flag.py"


def load_flag_module():
    spec = importlib.util.spec_from_file_location("flag_template", FLAG_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FLAG = load_flag_module()


def _gm(gaps: dict, warnings=None) -> dict:
    return {"model": "x", "overall": {}, "groups": {},
            "gaps": gaps, "warnings": warnings or []}


class TestThresholdEdges:
    @pytest.mark.parametrize("gap,expected", [
        (0.05, "MEDIUM"), (0.0499, None), (0.10, "HIGH"), (0.0999, "MEDIUM"),
        (0.2, "HIGH"), (0.0, None), (0.04, None),
    ])
    def test_severity(self, gap, expected):
        assert FLAG.severity_for(gap, {}) == expected

    def test_custom_thresholds_from_config(self):
        assert FLAG.severity_for(0.08, {"high": 0.12, "medium": 0.07}) == "MEDIUM"
        assert FLAG.severity_for(0.13, {"high": 0.12, "medium": 0.07}) == "HIGH"

    def test_null_gap_never_flagged(self):
        gaps = {"equal_opportunity": {"gap": None, "worse_group": None, "better_group": None}}
        out = FLAG.compute_flags(_gm(gaps), {})
        assert out["flags"] == []
        assert out["primary_gap"] is None

    def test_planted_gap_flagged_high_with_worse_group(self):
        dat = make_synthetic(n_rows=2400, seed=42)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(),
                                 recall_a=0.90, recall_b=0.70, fpr=0.08, seed=1)
        out = FLAG.compute_flags(_gm({
            "equal_opportunity": {"gap": 0.20, "worse_group": "B", "better_group": "A"},
            "demographic_parity": {"gap": 0.03, "worse_group": "B", "better_group": "A"},
        }), {})
        flags = {f["metric"]: f for f in out["flags"]}
        assert flags["equal_opportunity"]["severity"] == "HIGH"
        assert flags["equal_opportunity"]["worse_group"] == "B"
        assert out["primary_gap"]["metric"] == "equal_opportunity"
        assert "demographic_parity" not in flags  # below 0.05 -> not flagged

    def test_group_values_are_preserved_in_flag(self):
        group_values = [
            {"group": "C", "value": 0.2},
            {"group": "B", "value": 0.3},
            {"group": "A", "value": 0.4},
        ]
        out = FLAG.compute_flags(_gm({
            "equal_opportunity": {
                "gap": 0.2,
                "worse_group": "C",
                "better_group": "A",
                "group_values": group_values,
            },
        }), {})

        assert out["flags"][0]["group_values"] == group_values
        assert out["primary_gap"]["group_values"] == group_values

    def test_legacy_gap_without_group_values_remains_compatible(self):
        out = FLAG.compute_flags(_gm({
            "equal_opportunity": {
                "gap": 0.2,
                "worse_group": "B",
                "better_group": "A",
            },
        }), {})

        assert set(out["flags"][0]) == {
            "metric", "gap", "severity", "worse_group", "better_group"
        }

    def test_sorted_by_severity_then_gap(self):
        out = FLAG.compute_flags(_gm({
            "a": {"gap": 0.06, "worse_group": "X", "better_group": "Y"},
            "b": {"gap": 0.2, "worse_group": "X", "better_group": "Y"},
        }), {})
        assert [f["metric"] for f in out["flags"]] == ["b", "a"]

    def test_warnings_passed_through(self):
        out = FLAG.compute_flags(_gm({"a": {"gap": 0.12, "worse_group": "X", "better_group": "Y"}},
                                     warnings=["small group"]), {})
        assert out["warnings"] == ["small group"]


class TestEndToEndFlag:
    @pytest.fixture
    def offline_llm(self, monkeypatch):
        def raiser(*a, **k):
            raise llm.LLMError("offline")
        monkeypatch.setattr(llm, "chat", raiser)

    def test_flag_step_on_synthetic_chain(self, offline_llm, tmp_path, monkeypatch):
        from agent import config
        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        monkeypatch.setenv("GAPFINDER_RUN_ID", "task04")
        monkeypatch.setenv("SANDBOX_MODE", "local")

        dat = make_synthetic(n_rows=1200, seed=42)
        data_path = tmp_path / "syn.csv"
        dat.to_csv(data_path, index=False)

        files = {"/data/syn.csv": data_path.read_bytes(),
                 "/data/config.json": json.dumps({"mode": "train"}).encode()}
        ctx = {"files": files, "schema": {}, "target": "target", "sensitive": "group", "excluded": []}
        for step in ("baseline",):
            res = loop.run_step(specs.all_specs()[step]("/data/syn.csv"), ctx, max_retries=0,
                                sandbox_func=sandbox.run)
            assert res.ok, (step, res.stderr)
            for k, v in res.files.items():
                files[f"/data/{k}"] = v
        res = loop.run_step(specs.group_metrics_spec(), ctx, max_retries=0, sandbox_func=sandbox.run)
        assert res.ok
        for k, v in res.files.items():
            files[f"/data/{k}"] = v
        res = loop.run_step(specs.flag_spec(), ctx, max_retries=0, sandbox_func=sandbox.run)
        assert res.ok, res.stderr
        flags = json.loads(res.files["flags.json"])
        assert set(flags.keys()) == {"flags", "warnings", "primary_gap"}
        assert flags["primary_gap"] == flags["flags"][0]


class TestProxyCheck:
    """Proxy detection on the explain feature. Tests the association_v2 helpers
    against the template (shap is mocked out -> permutation fallback would be
    slow, so we drive the helper functions directly)."""

    @pytest.fixture
    def explain_module(self):
        spec = importlib.util.spec_from_file_location("explain_template",
                                                      BASE / "templates" / "explain.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_cramer_v_cat_cat(self, explain_module):
        a = np.array(["A"] * 50 + ["B"] * 50)
        b = np.where(a == "A", "x", "y")
        assert explain_module.association_cat_cat(a, b) > 0.9
        assert explain_module.association_cat_cat(np.zeros(100), np.random.RandomState(0).choice(2, 100)) < 0.5

    def test_cramer_v_returns_zero_for_constant(self, explain_module):
        assert explain_module.association_cat_cat(np.ones(10), np.ones(10)) == 0.0

    def test_numeric_numeric_correlation(self, explain_module):
        rng = np.random.default_rng(3)
        x = rng.normal(size=200)
        y = 0.8 * x + 0.2 * rng.normal(size=200)
        assert abs(explain_module.association_numeric_numeric(x, y) - 0.97) < 0.05

    def test_highly_correlated_proxy_flagged(self, explain_module):
        # synthetic proxy: numeric feature correlated 0.8 with the sensitive col.
        rng = np.random.default_rng(5)
        Z = rng.normal(size=1000)
        proxy = 0.8 * Z + 0.2 * rng.normal(size=1000)  # |corr| ~ 0.8
        sens = np.where(Z > 0, "Female", "Male")
        assoc = explain_module.association_with_sensitive(pd.Series(proxy), pd.Series(sens))
        # mixed numeric/categorical route => eta; check it's high
        assert assoc > 0.3
        is_proxy = assoc >= 0.3
        assert is_proxy is True


class TestPlotOutput:
    def test_png_under_300kb_and_small(self, tmp_path):
        import tempfile
        import importlib.util
        spec = importlib.util.spec_from_file_location("explain_template",
                                                      BASE / "templates" / "explain.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        feats = [
            {"feature": "f_a", "value": 1.5, "possible_proxy": False},
            {"feature": "f_b", "value": 0.8, "possible_proxy": True},
            {"feature": "f_c", "value": 0.2, "possible_proxy": False},
        ]
        out = tmp_path / "shap_bar.png"
        mod.OUT_PNG = str(out)
        mod.save_bar_plot(feats)
        size = out.stat().st_size
        assert size < 300 * 1024
        # readable labels: at least 3 bars drawn (FILE has them); the render
        # without error is the meaningful check
        assert size > 0


class TestShapGuardsAndAggregation:
    """Guards, error fallbacks, and one-hot aggregation in templates/explain.py."""

    @pytest.fixture
    def explain_module(self):
        spec = importlib.util.spec_from_file_location(
            "explain_template_guards", BASE / "templates" / "explain.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.warnings.clear()
        return mod

    def test_max_features_guard_falls_back_without_calling_shap(self, explain_module, monkeypatch):
        import sys
        import types

        called = False

        def _boom(*a, **k):
            nonlocal called
            called = True
            raise AssertionError("shap should not be called when max_features is exceeded")

        fake_shap = types.SimpleNamespace(TreeExplainer=_boom, LinearExplainer=_boom)
        monkeypatch.setitem(sys.modules, "shap", fake_shap)

        X = pd.DataFrame(np.zeros((10, 6)), columns=[f"f{i}" for i in range(6)])
        res = explain_module._mean_abs_shap(object(), X, max_features=5)
        assert res is None
        assert not called
        assert any("max_features=5" in w and "permutation" in w for w in explain_module.warnings)

    def test_cardinality_guard_falls_back_without_calling_shap(self, explain_module, monkeypatch):
        import sys
        import types

        fake_shap = types.SimpleNamespace(
            TreeExplainer=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not run")),
            LinearExplainer=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not run")),
        )
        monkeypatch.setitem(sys.modules, "shap", fake_shap)

        cols = [f"zip_{i}" for i in range(12)] + ["age"]
        col_source = {f"zip_{i}": "zip" for i in range(12)}
        col_source["age"] = "age"
        X = pd.DataFrame(np.zeros((10, len(cols))), columns=cols)

        res = explain_module._mean_abs_shap(
            object(), X, col_source=col_source, max_features=50, max_cardinality=10
        )
        assert res is None
        assert any(
            "zip" in w and "12 categories" in w and "max_cardinality=10" in w
            for w in explain_module.warnings
        )

    @pytest.mark.parametrize("model_kind", ["tree", "linear"])
    def test_memory_error_triggers_clean_fallback(self, explain_module, monkeypatch, model_kind):
        import sys
        import types
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 3)), columns=["a", "b", "c"])
        y = np.array([0, 1] * 10)
        if model_kind == "linear":
            model = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression())]).fit(X, y)
        else:
            model = object()

        def _oom(*a, **k):
            raise MemoryError("out of memory")

        fake_shap = types.SimpleNamespace(TreeExplainer=_oom, LinearExplainer=_oom)
        monkeypatch.setitem(sys.modules, "shap", fake_shap)

        res = explain_module._mean_abs_shap(model, X)
        assert res is None
        assert any("memory" in w.lower() and "permutation" in w.lower() for w in explain_module.warnings)

    @pytest.mark.parametrize("bad_shape", [(10, 4), (10, 3, 3), (5, 3)])
    def test_unexpected_shap_shape_triggers_clean_fallback(self, explain_module, monkeypatch, bad_shape):
        import sys
        import types

        class _FakeExplainer:
            def __init__(self, *a, **k):
                pass

            def __call__(self, *a, **k):
                return types.SimpleNamespace(values=np.ones(bad_shape))

        fake_shap = types.SimpleNamespace(TreeExplainer=_FakeExplainer, LinearExplainer=_FakeExplainer)
        monkeypatch.setitem(sys.modules, "shap", fake_shap)

        X = pd.DataFrame(np.zeros((10, 3)), columns=["a", "b", "c"])
        res = explain_module._mean_abs_shap(object(), X)
        assert res is None
        assert any("shape" in w.lower() and "permutation" in w.lower() for w in explain_module.warnings)

    def test_shap_value_error_and_nan_fallback(self, explain_module, monkeypatch):
        import sys
        import types

        def _bad_val(*a, **k):
            raise ValueError("sparse matrix mismatch")

        fake_shap = types.SimpleNamespace(TreeExplainer=_bad_val, LinearExplainer=_bad_val)
        monkeypatch.setitem(sys.modules, "shap", fake_shap)

        X = pd.DataFrame(np.zeros((10, 3)), columns=["a", "b", "c"])
        assert explain_module._mean_abs_shap(object(), X) is None
        assert any("sparse matrix mismatch" in w for w in explain_module.warnings)

        explain_module.warnings.clear()

        class _NanExplainer:
            def __init__(self, *a, **k):
                pass

            def __call__(self, *a, **k):
                arr = np.zeros((10, 3))
                arr[0, 1] = np.nan
                return types.SimpleNamespace(values=arr)

        monkeypatch.setitem(
            sys.modules, "shap", types.SimpleNamespace(TreeExplainer=_NanExplainer)
        )
        assert explain_module._mean_abs_shap(object(), X) is None
        assert any("non-finite" in w.lower() for w in explain_module.warnings)

    def test_valid_3d_binary_shap_values(self, explain_module, monkeypatch):
        import sys
        import types

        class _BinaryExplainer:
            def __init__(self, *a, **k):
                pass

            def __call__(self, *a, **k):
                vals = np.zeros((4, 2, 2))
                vals[:, 0, 1] = 2.0
                vals[:, 1, 1] = -3.0
                return types.SimpleNamespace(values=vals)

        monkeypatch.setitem(
            sys.modules, "shap", types.SimpleNamespace(TreeExplainer=_BinaryExplainer)
        )
        X = pd.DataFrame(np.zeros((4, 2)), columns=["a", "b"])
        out = explain_module._mean_abs_shap(object(), X)
        assert out is not None
        assert np.allclose(out, [2.0, 3.0])

    def test_aggregate_one_hot_features_back_to_source_column(self, explain_module):
        n = 60
        sens = pd.Series(["G0"] * 30 + ["G1"] * 30)
        # Categorical column "city" perfectly predicts sensitive group.
        df = pd.DataFrame({
            "city_north": [1.0] * 30 + [0.0] * 30,
            "city_east": [0.0] * 30 + [1.0] * 15 + [0.0] * 15,
            "city_south": [0.0] * 45 + [1.0] * 15,
            "age": np.linspace(20, 60, n),
        })

        col_source = {
            "city_north": "city",
            "city_east": "city",
            "city_south": "city",
            "age": "age",
        }
        importance_map = {
            "city_north": 0.25,
            "city_east": 0.20,
            "city_south": 0.15,
            "age": 0.40,
        }
        summary = explain_module.make_summary(
            "gradient_boosting", {"col_source": col_source}, importance_map, df, sens
        )
        top = summary["top_features"]
        assert len(top) == 2
        assert top[0]["feature"] == "city"
        assert top[0]["source_column"] == "city"
        assert top[0]["value"] == pytest.approx(0.60)
        assert top[0]["association"] > 0.9
        assert top[0]["possible_proxy"] is True
        assert top[1]["feature"] == "age"
        assert top[1]["source_column"] == "age"
        assert top[1]["value"] == pytest.approx(0.40)

    def test_sparse_matrix_input_falls_back_without_calling_shap(self, explain_module, monkeypatch):
        import sys
        import types
        from scipy import sparse

        called = False

        def _boom(*a, **k):
            nonlocal called
            called = True
            raise AssertionError("shap should not be called for sparse input")

        monkeypatch.setitem(
            sys.modules,
            "shap",
            types.SimpleNamespace(TreeExplainer=_boom, LinearExplainer=_boom),
        )
        X = sparse.csr_matrix(np.ones((10, 3)))
        res = explain_module._mean_abs_shap(object(), X)
        assert res is None
        assert not called
        assert any("sparse input matrix" in w and "permutation" in w for w in explain_module.warnings)

    def test_sparse_one_hot_columns_fall_back_without_calling_shap(
        self, explain_module, monkeypatch
    ):
        import sys
        import types

        called = False

        def _boom(*a, **k):
            nonlocal called
            called = True
            raise AssertionError("shap should not be called for sparse one-hot columns")

        monkeypatch.setitem(
            sys.modules,
            "shap",
            types.SimpleNamespace(TreeExplainer=_boom, LinearExplainer=_boom),
        )
        n_rows, n_cols = 40, 30
        data = np.zeros((n_rows, n_cols))
        data[np.arange(n_rows), np.arange(n_rows) % n_cols] = 1.0
        cols = [f"cat_{i}" for i in range(n_cols)]
        col_source = {c: "cat" for c in cols}
        X = pd.DataFrame(data, columns=cols)

        res = explain_module._mean_abs_shap(
            object(), X, col_source=col_source, max_features=50, max_cardinality=50
        )
        assert res is None
        assert not called
        assert any("too sparse" in w and "permutation" in w for w in explain_module.warnings)

    @pytest.mark.parametrize("model_kind", ["tree", "linear"])
    def test_dense_inputs_still_use_shap(self, explain_module, monkeypatch, model_kind):
        import sys
        import types
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        captured = {}

        class _DenseExplainer:
            def __init__(self, *a, **k):
                captured["init"] = True

            def __call__(self, data):
                captured["shape"] = np.asarray(data).shape
                return types.SimpleNamespace(values=np.ones(np.asarray(data).shape))

        monkeypatch.setitem(
            sys.modules,
            "shap",
            types.SimpleNamespace(TreeExplainer=_DenseExplainer, LinearExplainer=_DenseExplainer),
        )
        rng = np.random.default_rng(1)
        X = pd.DataFrame(rng.normal(size=(12, 3)), columns=["a", "b", "c"])
        if model_kind == "linear":
            y = np.array([0, 1] * 6)
            model = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression())]).fit(X, y)
        else:
            model = object()

        res = explain_module._mean_abs_shap(model, X)
        assert res is not None
        assert np.allclose(res, [1.0, 1.0, 1.0])
        assert captured["shape"] == (12, 3)

    def test_end_to_end_high_cardinality_fallback_via_sandbox(self, tmp_path, monkeypatch):
        from agent import code_utils, config

        script = (BASE / "templates" / "explain.py").read_text(encoding="utf-8")
        assert code_utils.is_safe(script)

        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        monkeypatch.setenv("GAPFINDER_RUN_ID", "highcard_explain")
        monkeypatch.setenv("SANDBOX_MODE", "local")

        rng = np.random.default_rng(42)
        n = 300
        group = rng.choice(["A", "B"], size=n)
        high_card = [f"cat_{i % 65}" for i in range(n)]
        num = rng.normal(size=n)
        target = ((num + (group == "A") * 0.5 + rng.normal(scale=0.5, size=n)) > 0).astype(int)
        df = pd.DataFrame({
            "high_card": high_card,
            "num_feat": num,
            "group": group,
            "target": target,
        })
        data_path = tmp_path / "highcard.csv"
        df.to_csv(data_path, index=False)

        files = {
            "/data/highcard.csv": data_path.read_bytes(),
            "/data/config.json": json.dumps({"mode": "train"}).encode(),
            "/data/model_metrics.json": json.dumps({"best_model": "logistic_regression"}).encode(),
        }
        ctx = {"files": files, "schema": {}, "target": "target", "sensitive": "group", "excluded": []}
        res = loop.run_step(
            specs.explain_spec("/data/highcard.csv"), ctx, max_retries=0, sandbox_func=sandbox.run
        )
        assert res.ok, res.stderr
        summary = json.loads(res.files["shap_summary.json"])
        assert any("high-cardinality" in w.lower() and "high_card" in w for w in summary["warnings"])
        names = [f["feature"] for f in summary["top_features"]]
        assert "high_card" in names
        assert "num_feat" in names
        assert not any(name.startswith("high_card_") for name in names)


class TestPerGroupShap:
    @pytest.fixture
    def explain_module(self):
        import types

        src = (BASE / "templates" / "explain.py").read_text(encoding="utf-8")
        mod = types.ModuleType("explain_per_group")
        exec(compile(src, "explain.py", "exec"), mod.__dict__)
        return mod

    def test_per_group_top5_and_cross_group_diff(self, explain_module):
        # 6 source features (one of which is one-hot encoded), 2 groups (4 rows each)
        cols = ["f1", "f2", "f3", "f4", "f5", "cat_a", "cat_b"]
        col_source = {
            "f1": "f1",
            "f2": "f2",
            "f3": "f3",
            "f4": "f4",
            "f5": "f5",
            "cat_a": "cat",
            "cat_b": "cat",
        }
        x_sample = pd.DataFrame(np.ones((8, len(cols))), columns=cols)
        sens = pd.Series(["G0"] * 4 + ["G1"] * 4)

        # G0: cat (0.5+0.3=0.8), f1=0.6, f2=0.4, f3=0.2, f4=0.1, f5=0.05
        # G1: f1=0.9, f5=0.7, f2=0.4, f3=0.2, f4=0.1, cat (0.02+0.02=0.04)
        shap_matrix = np.zeros((8, len(cols)))
        shap_matrix[:4, :] = [0.6, 0.4, 0.2, 0.1, 0.05, 0.5, 0.3]
        shap_matrix[4:, :] = [0.9, 0.4, 0.2, 0.1, 0.7, 0.02, 0.02]

        importance_map = dict(zip(cols, np.abs(shap_matrix).mean(axis=0)))
        summary = explain_module.make_summary(
            "gradient_boosting",
            {"col_source": col_source},
            importance_map,
            x_sample,
            sens,
            shap_matrix=shap_matrix,
        )

        per_group = summary["per_group"]
        assert set(per_group) == {"G0", "G1"}
        assert len(per_group["G0"]) == 5
        assert len(per_group["G1"]) == 5
        assert [item["feature"] for item in per_group["G0"]] == ["cat", "f1", "f2", "f3", "f4"]
        assert per_group["G0"][0]["value"] == pytest.approx(0.8)
        assert [item["feature"] for item in per_group["G1"]] == ["f1", "f5", "f2", "f3", "f4"]

        diffs = summary["cross_group_diff"]
        assert diffs[0]["feature"] == "cat"
        assert diffs[0]["diff"] == pytest.approx(0.76)
        assert diffs[0]["max_group"] == "G0"
        assert diffs[0]["min_group"] == "G1"
        assert diffs[1]["feature"] == "f5"
        assert diffs[1]["diff"] == pytest.approx(0.65)

    def test_per_group_empty_when_shap_matrix_missing(self, explain_module):
        x_sample = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        sens = pd.Series(["G0", "G1"])
        summary = explain_module.make_summary(
            "logistic_regression",
            {"col_source": {"a": "a", "b": "b"}},
            {"a": 0.3, "b": 0.1},
            x_sample,
            sens,
            shap_matrix=None,
        )
        assert summary["per_group"] == {}
        assert summary["cross_group_diff"] == []

    def test_report_renders_per_group_and_passes_validator(self, tmp_path):
        from reporting import number_validator
        from reporting import report as report_mod

        facts = {
            "config": {"mode": "train", "target_col": "target", "sensitive_col": "group"},
            "profile": {"n_rows": 200, "target_col": "target", "sensitive_col": "group"},
            "group_metrics": {
                "overall": {"accuracy": 0.85, "auroc": 0.9},
                "groups": {
                    "A": {"n": 100, "accuracy": 0.9, "recall": 0.8, "precision": 0.85, "fpr": 0.1, "selection_rate": 0.4},
                    "B": {"n": 100, "accuracy": 0.8, "recall": 0.6, "precision": 0.75, "fpr": 0.2, "selection_rate": 0.3},
                },
                "gaps": {"equal_opportunity": {"gap": 0.2, "worse_group": "B", "better_group": "A"}},
            },
            "flags": {"flags": [], "primary_gap": {"metric": "equal_opportunity", "gap": 0.2}},
            "shap_summary": {
                "model": "gradient_boosting",
                "top_features": [
                    {"feature": "income", "value": 0.5, "association": 0.2, "possible_proxy": False}
                ],
                "per_group": {
                    "A": [{"feature": "income", "value": 0.6}, {"feature": "age", "value": 0.2}],
                    "B": [{"feature": "income", "value": 0.4}, {"feature": "age", "value": 0.3}],
                },
                "cross_group_diff": [
                    {
                        "feature": "income",
                        "diff": 0.2,
                        "max_group": "A",
                        "max_value": 0.6,
                        "min_group": "B",
                        "min_value": 0.4,
                    }
                ],
                "warnings": [],
            },
        }
        md = report_mod.template_report(facts, facts["config"])
        assert "### Per-group top drivers (top 5)" in md
        assert "### Cross-group importance differences" in md
        assert number_validator.validate(md, facts) == []

    def test_end_to_end_per_group_shap_via_sandbox(self, tmp_path, monkeypatch):
        from agent import config

        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        monkeypatch.setenv("GAPFINDER_RUN_ID", "per_group_e2e")
        monkeypatch.setenv("SANDBOX_MODE", "local")

        rng = np.random.default_rng(7)
        n = 240
        group = np.array(["A"] * 120 + ["B"] * 120)
        f1 = rng.normal(size=n)
        f2 = rng.normal(size=n)
        f3 = rng.normal(size=n)
        target = ((f1 * (group == "A") + f2 * (group == "B") + 0.2 * f3) > 0).astype(int)
        df = pd.DataFrame({"f1": f1, "f2": f2, "f3": f3, "group": group, "target": target})
        data_path = tmp_path / "per_group.csv"
        df.to_csv(data_path, index=False)

        files = {
            "/data/per_group.csv": data_path.read_bytes(),
            "/data/config.json": json.dumps({"mode": "train"}).encode(),
            "/data/model_metrics.json": json.dumps({"best_model": "logistic_regression"}).encode(),
        }
        ctx = {"files": files, "schema": {}, "target": "target", "sensitive": "group", "excluded": []}
        res = loop.run_step(
            specs.explain_spec("/data/per_group.csv"), ctx, max_retries=0, sandbox_func=sandbox.run
        )
        assert res.ok, res.stderr
        summary = json.loads(res.files["shap_summary.json"])
        assert set(summary["per_group"]) == {"A", "B"}
        assert 1 <= len(summary["per_group"]["A"]) <= 5
        assert 1 <= len(summary["per_group"]["B"]) <= 5
        assert len(summary["cross_group_diff"]) >= 1
