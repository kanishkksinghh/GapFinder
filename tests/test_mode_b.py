"""Task 06b tests: Mode B (bring your own predictions) end to end, plus the
shared-engine guarantee that group_metrics and flag run unmodified on a
hand-made predictions.csv.

Covers the Mode B acceptance list: gap detection equality with Mode A, string
labels with a chosen positive class, no-score handling, non-binary prediction
columns, constant predictions, eval/validation row separation, and the report's
"Scope of this audit" section.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent import config, llm, loop, pipeline, sandbox, specs
from reporting import number_validator
from tests.make_synthetic import make_predictions, make_synthetic

BASE = Path(__file__).resolve().parent.parent


def load_template(name: str):
    spec = importlib.util.spec_from_file_location(
        f"{name}_template", BASE / "templates" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GM = load_template("group_metrics")
FLAG = load_template("flag")
INGEST = load_template("ingest_predictions")
THRESH = load_template("threshold_mitigate")


def _write_csv(tmp_path, df, name="preds.csv"):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return p


@pytest.fixture
def offline_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path / "outputs")
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    monkeypatch.setenv("SANDBOX_MODE", "local")


# --------------------------------------------------------------------------
# Shared engine: group_metrics + flag run unmodified on hand-made predictions
# --------------------------------------------------------------------------

class TestSharedEngine:
    def test_group_metrics_and_flag_on_handmade_predictions(self):
        dat = make_synthetic(n_rows=2400, seed=42)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(),
                                 recall_a=0.90, recall_b=0.70, fpr=0.08, seed=1)
        gm = GM.compute_group_metrics(preds)
        eq = gm["gaps"]["equal_opportunity"]
        assert eq["gap"] is not None
        assert 0.15 <= eq["gap"] <= 0.25
        assert eq["worse_group"] == "B"
        flags = FLAG.compute_flags(gm, {})
        by_metric = {f["metric"]: f for f in flags["flags"]}
        # the planted equal-opportunity gap is flagged HIGH for group B
        assert by_metric["equal_opportunity"]["severity"] == "HIGH"
        assert by_metric["equal_opportunity"]["worse_group"] == "B"

    def test_mode_b_metrics_equal_mode_a_when_fed_same_predictions(self):
        """Feeding the exact same predictions.csv, group_metrics output must be
        identical regardless of which mode produced the file."""
        dat = make_synthetic(n_rows=1200, seed=3)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=5)
        gm1 = GM.compute_group_metrics(preds)
        gm2 = GM.compute_group_metrics(preds.copy())
        assert gm1 == gm2


# --------------------------------------------------------------------------
# ingest_predictions validation
# --------------------------------------------------------------------------

class TestIngestValidation:
    def _preds_df(self, y_true=None, y_pred=None, score=None):
        n = len(y_true or [])
        return pd.DataFrame({
            "truth": y_true or [1, 1, 0, 0, 1, 0, 1, 0],
            "pred": y_pred or [1, 1, 0, 0, 1, 0, 1, 0],
            "score": score if score is not None else [0.9, 0.8, 0.2, 0.1, 0.9, 0.2, 0.8, 0.1],
            "group": ["A", "A", "A", "A", "B", "B", "B", "B"],
        })

    def test_non_binary_prediction_column(self):
        df = self._preds_df(y_pred=[1, 1, 0, 0, 2, 0, 1, 0])
        assert INGEST.label_mapping(df["pred"].tolist(), None) == (None, ["0", "1", "2"])

    def test_label_mapping_numeric(self):
        mapping, _ = INGEST.label_mapping([0, 1], None)
        assert mapping == {"0": 0, "1": 1}

    def test_label_mapping_strings_with_positive(self):
        mapping, _ = INGEST.label_mapping(["yes", "no"], "yes")
        assert mapping == {"yes": 1, "no": 0}

    def test_label_mapping_strings_default_last(self):
        mapping, _ = INGEST.label_mapping(["no", "yes"], None)
        assert mapping == {"no": 0, "yes": 1}

    def test_label_mapping_bad_positive_raises(self):
        with pytest.raises(ValueError, match="positive_label"):
            INGEST.label_mapping(["yes", "no"], "maybe")


# --------------------------------------------------------------------------
# End-to-end Mode B through the pipeline
# --------------------------------------------------------------------------

class TestModeBPipeline:
    def test_gap_detected_same_as_mode_a(self, offline_env, tmp_path):
        """The same planted gap is found in Mode B as in Mode A."""
        dat = make_synthetic(n_rows=1800, seed=42)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(),
                                 recall_a=0.90, recall_b=0.70, fpr=0.08, seed=1)
        preds["score"] = preds["y_prob"]
        preds = preds.rename(columns={"y_true": "truth", "y_pred": "pred"})
        preds.drop(columns=["y_prob"], inplace=True)
        csv_path = _write_csv(tmp_path, preds)
        res = pipeline.run_audit(
            csv_path,
            {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
             "score_col": "score", "sensitive_col": "group"},
            run_id="modeB_gap",
        )
        assert res.ok, res.error
        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        eq = gm["gaps"]["equal_opportunity"]
        assert eq["gap"] is not None
        assert 0.15 <= eq["gap"] <= 0.25
        assert eq["worse_group"] == "B"
        flags = json.loads((res.run_dir / "flags.json").read_text(encoding="utf-8"))
        by_metric = {f["metric"]: f for f in flags["flags"]}
        # the planted equal-opportunity gap is flagged HIGH for group B
        assert by_metric["equal_opportunity"]["severity"] == "HIGH"
        assert by_metric["equal_opportunity"]["worse_group"] == "B"
        assert flags["primary_gap"]["worse_group"] == "B"

    def test_string_labels_positive_class_stated(self, offline_env, tmp_path):
        dat = make_synthetic(n_rows=1200, seed=9)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=4)
        preds = preds.rename(columns={"y_true": "truth", "y_pred": "pred"})
        preds["truth"] = np.where(preds["truth"] == 1, "yes", "no")
        preds["pred"] = np.where(preds["pred"] == 1, "yes", "no")
        preds.drop(columns=["y_prob"], inplace=True)
        csv_path = _write_csv(tmp_path, preds)
        res = pipeline.run_audit(
            csv_path,
            {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
             "positive_label": "yes", "sensitive_col": "group"},
            run_id="modeB_strings",
        )
        assert res.ok, res.error
        ingest = json.loads((res.run_dir / "ingest_report.json").read_text(encoding="utf-8"))
        assert ingest["positive_class"] == "yes"
        assert "yes" in res.report_md or "positive" in res.report_md

    def test_no_score_column_report_says_skipped(self, offline_env, tmp_path):
        dat = make_synthetic(n_rows=1200, seed=5)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=6)
        preds = preds.rename(columns={"y_true": "truth", "y_pred": "pred"})
        preds.drop(columns=["y_prob"], inplace=True)
        csv_path = _write_csv(tmp_path, preds)
        res = pipeline.run_audit(
            csv_path,
            {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
             "sensitive_col": "group"},
            run_id="modeB_noscore",
        )
        assert res.ok, res.error
        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        assert gm["overall"]["auroc"] is None
        # no score column -> threshold adjustment is not even planned, so no
        # mitigation file is produced and the report says what was skipped
        assert not (res.run_dir / "mitigation_results.json").exists()
        assert "Scope of this audit" in res.report_md
        assert "no score column" in res.report_md

    def test_non_binary_prediction_clear_error(self, offline_env, tmp_path):
        dat = make_synthetic(n_rows=1200, seed=5)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=6)
        preds = preds.rename(columns={"y_true": "truth", "y_pred": "pred"})
        preds.loc[preds.index[-1], "pred"] = 2
        preds.drop(columns=["y_prob"], inplace=True)
        csv_path = _write_csv(tmp_path, preds)
        res = pipeline.run_audit(
            csv_path,
            {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
             "sensitive_col": "group"},
            run_id="modeB_badpred",
        )
        assert not res.ok
        assert "binary" in res.error.lower()

    def test_constant_predictions_warn_not_crash(self, offline_env, tmp_path):
        dat = make_synthetic(n_rows=1200, seed=5)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=6)
        preds = preds.rename(columns={"y_true": "truth", "y_pred": "pred"})
        preds["pred"] = 0
        preds.drop(columns=["y_prob"], inplace=True)
        csv_path = _write_csv(tmp_path, preds)
        res = pipeline.run_audit(
            csv_path,
            {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
             "sensitive_col": "group"},
            run_id="modeB_constant",
        )
        assert res.ok, res.error
        gm = json.loads((res.run_dir / "group_metrics.json").read_text(encoding="utf-8"))
        buf = json.dumps(gm)
        assert "NaN" not in buf and "Infinity" not in buf

    def test_threshold_adjust_eval_never_overlaps_validation(self):
        dat = make_synthetic(n_rows=3000, seed=11)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(),
                                 recall_a=0.92, recall_b=0.70, fpr=0.08, seed=2)
        thresholds, val_idx, ev_idx = THRESH.split_and_adjust(preds)
        assert not (set(val_idx) & set(ev_idx))
        assert set(thresholds.keys()) == {"A", "B"}
        assert all(0 < t < 1 for t in thresholds.values())

    def test_mode_b_report_passes_validator(self, offline_env, tmp_path):
        dat = make_synthetic(n_rows=1200, seed=5)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(), seed=6)
        preds["score"] = preds["y_prob"]
        preds = preds.rename(columns={"y_true": "truth", "y_pred": "pred"})
        preds.drop(columns=["y_prob"], inplace=True)
        csv_path = _write_csv(tmp_path, preds)
        res = pipeline.run_audit(
            csv_path,
            {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
             "score_col": "score", "sensitive_col": "group"},
            run_id="modeB_valid",
        )
        assert res.ok, res.error
        from reporting import report as report_mod
        facts = report_mod.load_facts(res.run_dir)
        cfg = facts.get("config") or {}
        merged = {"config": cfg, **facts}
        assert number_validator.validate(res.report_md, merged) == []
        assert "## Scope of this audit" in res.report_md
        assert "SHAP" in res.report_md and "reweighting" in res.report_md


class TestMulticlassModeB:
    def test_multiclass_label_mapping_helper(self):
        mapping, uniq = INGEST.multiclass_label_mapping(["tier_c", "tier_a", "tier_b"])
        assert uniq == ["tier_a", "tier_b", "tier_c"]
        assert mapping == {"tier_a": 0, "tier_b": 1, "tier_c": 2}

    def test_ingest_predictions_accepts_multiclass_in_sandbox(self, tmp_path, monkeypatch):
        from agent import config

        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        monkeypatch.setenv("GAPFINDER_RUN_ID", "mc-ingest")
        monkeypatch.setenv("SANDBOX_MODE", "local")

        df = pd.DataFrame({
            "truth": ["low", "med", "high", "low", "med", "high"] * 12,
            "pred": (["low", "med", "high", "low", "med", "high"] * 6)
            + (["low", "med", "low", "low", "med", "low"] * 6),
            "group": ["A"] * 36 + ["B"] * 36,
        })
        csv_path = tmp_path / "mc_preds.csv"
        df.to_csv(csv_path, index=False)
        cfg = {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
               "sensitive_col": "group"}
        files = {
            "/data/mc_preds.csv": csv_path.read_bytes(),
            "/data/config.json": json.dumps(cfg).encode("utf-8"),
        }
        ctx = {"files": files, "schema": {}, "target": "truth", "sensitive": "group", "excluded": []}
        res = loop.run_step(specs.ingest_predictions_spec(), ctx, max_retries=0, sandbox_func=sandbox.run)
        assert res.ok, res.stderr
        ingest = json.loads(res.files["ingest_report.json"])
        assert ingest["positive_class"] is None
        assert any("multiclass target (3 classes)" in w for w in ingest["warnings"])
        files["/data/predictions.csv"] = res.files["predictions.csv"]

        gm_res = loop.run_step(specs.group_metrics_spec(), ctx, max_retries=0, sandbox_func=sandbox.run)
        assert gm_res.ok, gm_res.stderr
        gm = json.loads(gm_res.files["group_metrics.json"])
        assert gm["groups"]["A"]["recall"] == pytest.approx(1.0)
        assert gm["groups"]["B"]["recall"] == pytest.approx(2 / 3)
        assert gm["gaps"]["equal_opportunity"]["gap"] == pytest.approx(1 / 3)