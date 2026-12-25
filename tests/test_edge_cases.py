"""Task 08 edge-case suite (docs/07-testing-demo.md table).

Each case is asserted through the pipeline or template so behaviour is proven,
not assumed: non-binary targets, single-group sensitive columns, tiny groups,
heavy missing values, odd column names, string labels, wide and duplicate
columns, and the Mode B validation matrix.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from agent import config, pipeline
from tests.make_synthetic import make_predictions, make_synthetic

BASE = None


@pytest.fixture
def offline_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path / "outputs")
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    monkeypatch.setenv("SANDBOX_MODE", "local")


def write_csv(tmp_path, df, name="data.csv"):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return p


def base_synthetic(n_rows=600, seed=42):
    return make_synthetic(n_rows=n_rows, seed=seed)


class TestTrainModeEdges:
    def test_non_binary_target_clear_error(self, offline_env, tmp_path):
        dat = base_synthetic()
        dat["target"] = 0
        res = pipeline.run_audit(write_csv(tmp_path, dat), {"mode": "train",
                                                           "target_col": "target",
                                                           "sensitive_col": "group"},
                                 run_id="edge_target")
        assert not res.ok
        assert "binary" in res.error.lower()

    def test_multiclass_target_train_mode_succeeds(self, offline_env, tmp_path):
        dat = base_synthetic()
        dat["target"] = np.where(dat["target"] == 1, np.arange(len(dat)) % 3, 0)
        res = pipeline.run_audit(write_csv(tmp_path, dat), {"mode": "train",
                                                           "target_col": "target",
                                                           "sensitive_col": "group"},
                                 run_id="edge_multiclass")
        assert res.ok, res.error
        executed = [s["step"] for s in res.steps]
        assert "mitigate" not in executed
        assert "explain" in executed
        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        assert "equal_opportunity" in gm["gaps"]
        assert len(gm["gaps"]["demographic_parity"]["group_values"]) == 2

    def test_multiclass_target_predictions_mode_succeeds(self, offline_env, tmp_path):
        df = pd.DataFrame({
            "y_true": ["low", "med", "high", "low", "med", "high"] * 12,
            "y_pred": (["low", "med", "high", "low", "med", "high"] * 6)
            + (["low", "med", "low", "low", "med", "low"] * 6),
            "group": ["A"] * 36 + ["B"] * 36,
        })
        res = pipeline.run_audit(
            write_csv(tmp_path, df, name="mc_preds.csv"),
            {"mode": "predictions", "target_col": "y_true",
             "pred_col": "y_pred", "sensitive_col": "group"},
            run_id="edge_multiclass_b",
        )
        assert res.ok, res.error
        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        assert gm["gaps"]["equal_opportunity"]["gap"] == pytest.approx(1 / 3)
        assert len(gm["gaps"]["demographic_parity"]["group_values"]) == 2

    def test_single_group_clear_error(self, offline_env, tmp_path):
        dat = base_synthetic()
        dat["group"] = "A"
        res = pipeline.run_audit(write_csv(tmp_path, dat), {"mode": "train",
                                                           "target_col": "target",
                                                           "sensitive_col": "group"},
                                 run_id="edge_single")
        assert not res.ok
        assert "two groups" in res.error.lower()

    def test_tiny_group_warns_unreliable(self, offline_env, tmp_path):
        dat = base_synthetic()
        dat.loc[dat.index[-10:], "group"] = "C"  # group C has n=10 < 30
        res = pipeline.run_audit(write_csv(tmp_path, dat), {"mode": "train",
                                                           "target_col": "target",
                                                           "sensitive_col": "group"},
                                 run_id="edge_tiny")
        assert res.ok, res.error
        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        assert any("unreliable_group" in w for w in gm["warnings"])

    def test_heavy_missing_values_imputed_and_noted(self, offline_env, tmp_path):
        dat = base_synthetic()
        rng = np.random.default_rng(1)
        for col in ("age", "income"):
            mask = rng.random(len(dat)) < 0.6
            dat.loc[mask, col] = np.nan
        res = pipeline.run_audit(write_csv(tmp_path, dat), {"mode": "train",
                                                           "target_col": "target",
                                                           "sensitive_col": "group"},
                                 run_id="edge_missing")
        assert res.ok, res.error
        mm = json.loads((res.run_dir / "model_metrics.json").read_text(encoding="utf-8"))
        assert mm["n_imputed"] > 0
        assert any("imputed" in w for w in mm["warnings"])
        assert "imputed" in res.report_md.lower()

    def test_column_names_with_spaces_handled(self, offline_env, tmp_path):
        dat = base_synthetic()
        dat = dat.rename(columns={"age": "age (years)", "income": "annual income"})
        res = pipeline.run_audit(write_csv(tmp_path, dat), {"mode": "train",
                                                           "target_col": "target",
                                                           "sensitive_col": "group"},
                                 run_id="edge_spaces")
        assert res.ok, res.error

    def test_string_target_labels_encoded(self, offline_env, tmp_path):
        dat = base_synthetic()
        dat["target"] = np.where(dat["target"] == 1, ">50K", "<=50K")
        res = pipeline.run_audit(write_csv(tmp_path, dat), {"mode": "train",
                                                           "target_col": "target",
                                                           "sensitive_col": "group"},
                                 run_id="edge_strings")
        assert res.ok, res.error
        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        assert gm["overall"]["accuracy"] is not None

    def test_very_wide_dataset_completes(self, offline_env, tmp_path):
        n = 400
        rng = np.random.default_rng(2)
        cols = {f"f_{i:03d}": rng.normal(size=n) for i in range(200)}
        dat = pd.DataFrame(cols)
        dat["target"] = (dat["f_000"] + dat["f_001"] > 0).astype(int)
        dat["group"] = np.where(rng.random(n) < 0.5, "A", "B")
        res = pipeline.run_audit(write_csv(tmp_path, dat), {"mode": "train",
                                                           "target_col": "target",
                                                           "sensitive_col": "group"},
                                 run_id="edge_wide")
        assert res.ok, res.error

    def test_duplicate_columns_rejected_clearly(self, offline_env, tmp_path):
        dat = base_synthetic()
        dat["dup"] = dat["age"]
        dat.columns = list(dat.columns[:-1]) + ["age"]
        res = pipeline.run_audit(write_csv(tmp_path, dat), {"mode": "train",
                                                           "target_col": "target",
                                                           "sensitive_col": "group"},
                                 run_id="edge_dup")
        assert not res.ok
        assert "duplicate" in res.error.lower()


class TestModeBEdges:
    def _mode_b_csv(self, tmp_path, pred, score=None, target=None, name="preds.csv"):
        dat = base_synthetic()
        p = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=3)
        p = p.rename(columns={"y_true": "truth", "y_pred": "pred"})
        if pred is not None:
            p["pred"] = pred
        if score is not None:
            p["score"] = score
        if target is not None:
            p["truth"] = target
        p = p.drop(columns=["y_prob"])
        return write_csv(tmp_path, p, name)

    def _cfg(self, score=False):
        cfg = {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
               "sensitive_col": "group"}
        if score:
            cfg["score_col"] = "score"
        return cfg

    def test_prediction_not_binary(self, offline_env, tmp_path):
        bad = np.arange(600) % 3  # three distinct labels {0, 1, 2}
        res = pipeline.run_audit(self._mode_b_csv(tmp_path, bad), self._cfg(),
                                 run_id="mb_notbinary")
        assert not res.ok
        assert "binary" in res.error.lower()

    def test_prediction_labels_differ_from_target(self, offline_env, tmp_path):
        target = np.where(np.arange(600) % 2 == 0, 0, 2)  # target has labels {0, 2}
        res = pipeline.run_audit(self._mode_b_csv(tmp_path, None, target=target), self._cfg(),
                                 run_id="mb_mismatch")
        assert not res.ok

    def test_scores_out_of_range_rejected(self, offline_env, tmp_path):
        score = np.clip(np.linspace(-0.2, 1.2, 600), -0.2, 1.2)
        res = pipeline.run_audit(self._mode_b_csv(tmp_path, None, score=score),
                                 self._cfg(score=True), run_id="mb_scores")
        assert not res.ok
        assert "0" in res.error.lower()  # [0, 1] is mentioned

    def test_constant_predictions_warn_not_crash(self, offline_env, tmp_path):
        # np.zeros defaults to float 0.0; the ingest layer must normalize it
        res = pipeline.run_audit(self._mode_b_csv(tmp_path, np.zeros(600)), self._cfg(),
                                 run_id="mb_const")
        assert res.ok, res.error
        ingest = json.loads((res.run_dir / "ingest_report.json").read_text(encoding="utf-8"))
        assert any("constant" in w for w in ingest["warnings"])

    def test_no_score_column_skips_threshold_and_auroc(self, offline_env, tmp_path):
        res = pipeline.run_audit(self._mode_b_csv(tmp_path, None), self._cfg(),
                                 run_id="mb_noscore")
        assert res.ok, res.error
        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        assert gm["overall"]["auroc"] is None
        assert not (res.run_dir / "mitigation_results.json").exists()
        assert "no score column" in res.report_md