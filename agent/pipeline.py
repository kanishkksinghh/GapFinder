"""Pipeline orchestrator: profile -> plan -> steps -> report, with progress
events for the UI and hard guarantees that the run always produces a report.

`run_audit` executes the planner's step plan through the agent loop, stages
every produced file back into the sandbox inputs for the next step, writes all
outputs under outputs/<run_id>/, and finishes by generating a number-validated
report.

Mode B (bring your own predictions) is handled by the planner: the plan swaps
`baseline` for `ingest_predictions`, skips `explain`/`mitigate`, and adds
`threshold_mitigate` only when scores are present.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import config, llm, loop, planner, sandbox, specs
from reporting import report as report_mod

log = logging.getLogger(__name__)

# Default: run steps from their known-good templates (fast, deterministic,
# zero codegen tokens). Set GAPFINDER_TEMPLATE_MODE=0 to restore the agentic
# generate -> repair -> template loop for every step.
_TEMPLATE_MODE_DEFAULT = os.getenv("GAPFINDER_TEMPLATE_MODE", "1").strip().lower() not in ("0", "false", "no")

# Data dependencies between plan steps, for safe parallel scheduling. A step
# may only start once every step it depends on has produced its outputs.
_STEP_DEPS = {
    "baseline": set(),
    "ingest_predictions": set(),
    "group_metrics": {"baseline", "ingest_predictions"},
    "explain": {"baseline"},
    "flag": {"group_metrics"},
    "mitigate": {"group_metrics", "flag"},
    "threshold_mitigate": {"ingest_predictions", "flag"},
}


def _plan_levels(steps: list[str]) -> list[list[str]]:
    """Partition `steps` into sequential levels of independent steps.

    Steps in the same level have no dependency on each other and can run
    concurrently; steps in later levels depend on earlier ones. This never
    reorders a step before something it consumes, so correctness is preserved.
    """
    remaining = {s: (set(_STEP_DEPS.get(s, set())) & set(steps)) for s in steps}
    done: set[str] = set()
    levels: list[list[str]] = []
    while done != set(steps):
        level = [s for s in steps
                 if s not in done and not (remaining[s] - done)]
        if not level:
            # Defensive: a dependency cycle or missing node — just run in order.
            level = [s for s in steps if s not in done][:1]
        done.update(level)
        levels.append(level)
    return levels

_ERROR_MESSAGES = {
    "target_not_binary": (
        "The target column must have at least two distinct classes "
        "(binary or multi-class). Please choose another target column and try again."
    ),
    "single_group": (
        "The sensitive column must contain at least two groups to compare. "
        "Please choose a different sensitive column."
    ),
    "prediction_not_binary": (
        "The prediction column must be binary (two distinct labels such as 0/1 "
        "or yes/no). Please check the uploaded predictions and try again."
    ),
    "label_mismatch": (
        "The prediction labels do not match the target labels. Please check the "
        "uploaded predictions (and provide a positive-class label if they are "
        "strings) and try again."
    ),
    "scores_out_of_range": (
        "The score column must be numeric and contain values in the range 0 to 1. "
        "Please check the uploaded scores and try again."
    ),
    "missing_columns": (
        "A required column is missing from the uploaded CSV. Please check the "
        "target, prediction, and sensitive column selections and try again."
    ),
    "no_score_but_threshold": "Threshold adjustment requires a score column.",
}


@dataclass
class RunResult:
    run_id: str
    ok: bool = False
    error: str | None = None
    run_dir: Path | None = None
    steps: list[dict] = field(default_factory=list)
    duration_s: float = 0.0
    report_md: str = ""
    report_source: str = ""
    token_usage: dict = field(default_factory=dict)


def _friendly_error(key: str, profile: dict | None = None) -> str:
    if key == "target_not_binary" and profile:
        counts = profile.get("target_counts") or {}
        return _ERROR_MESSAGES[key] + f" Found classes: {', '.join(str(k) for k in counts)}."
    if key == "single_group" and profile:
        counts = profile.get("group_counts") or {}
        return _ERROR_MESSAGES[key] + f" Found groups: {', '.join(str(k) for k in counts)}."
    return _ERROR_MESSAGES.get(key, key)


def _step_error_key(stderr: str) -> str | None:
    """Extract a GAPFINDER_ERROR: <key> code from step stderr, if present."""
    for line in (stderr or "").splitlines():
        if line.startswith("GAPFINDER_ERROR:"):
            return line.split(":", 1)[1].strip()
    return None


def _next_run_id() -> str:
    return datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")[:-3]


def _build_spec(step: str, data_ref: str):
    if step == "profile":
        return specs.profile_spec(data_ref)
    if step == "baseline":
        return specs.baseline_spec(data_ref)
    if step == "group_metrics":
        return specs.group_metrics_spec()
    if step == "explain":
        return specs.explain_spec(data_ref)
    if step == "flag":
        return specs.flag_spec()
    if step == "mitigate":
        return specs.mitigate_spec()
    if step == "ingest_predictions":
        return specs.ingest_predictions_spec()
    if step == "threshold_mitigate":
        return specs.threshold_mitigate_spec()
    raise ValueError(f"unknown step {step!r}")


def _read_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _run_one_step(step: str, data_ref: str, context: dict, sandbox_func,
                  template_mode: bool, on_attempt=None):
    """Execute a single plan step through the agent loop (or its template)."""
    spec = _build_spec(step, data_ref)
    try:
        return loop.run_step(spec, context, max_retries=3, sandbox_func=sandbox_func,
                             use_template=template_mode, on_attempt=on_attempt)
    except Exception as exc:  # loop must not raise, but guard anyway
        return loop.StepResult(step, False, "template", stderr=str(exc))


def run_audit(
    csv_path: str | Path,
    cfg: dict,
    *,
    run_id: str | None = None,
    on_event=None,
    sandbox_func=None,
    chat=None,
    save_inputs: bool = True,
    template_mode: bool | None = None,
) -> RunResult:
    """Run a full audit on `csv_path` with `cfg`, writing to outputs/<run_id>/.

    `on_event(dict)` is an optional callback for UI progress (step start/end).
    `sandbox_func` and `chat` are injectable for offline tests.

    `template_mode` selects how steps execute:
      - True  (default, or GAPFINDER_TEMPLATE_MODE=1): each step runs its
        known-good template directly — no LLM codegen, no repair loop. Fast,
        deterministic, ~zero codegen tokens.
      - False: the agentic generate -> repair -> template loop.
    """
    csv_path = Path(csv_path)
    started = time.monotonic()
    rid = run_id or _next_run_id()
    os.environ["GAPFINDER_RUN_ID"] = rid
    run_dir = config.ensure_output_dir(rid)
    run_dir.mkdir(parents=True, exist_ok=True)

    if template_mode is None:
        template_mode = _TEMPLATE_MODE_DEFAULT

    def emit(event: dict) -> None:
        if on_event:
            try:
                on_event({"run_id": rid, **event})
            except Exception:  # pragma: no cover - event must never break the run
                log.warning("on_event callback raised", exc_info=True)

    def emit_attempt(entry: dict) -> None:
        emit({"type": "attempt", "step": entry.get("step"), "entry": entry})

    emit({"type": "start"})

    data_bytes = _read_bytes(csv_path)
    data_name = csv_path.name
    data_ref = f"/data/{data_name}"
    config_bytes = json.dumps(cfg, indent=2).encode("utf-8")

    if save_inputs:
        shutil.copy2(csv_path, run_dir / f"input_{data_name}")
        (run_dir / "config.json").write_bytes(config_bytes)

    files = {data_ref: data_bytes, "/data/config.json": config_bytes}
    steps_run: list[dict] = []
    result = RunResult(run_id=rid, run_dir=run_dir, steps=steps_run)

    # Derive the column schema up front so the coder/repair models see the real
    # column names even for the first (profile) step.
    try:
        import pandas as pd  # noqa: PLC0415 - local import keeps startup fast

        initial_schema = {col: str(dtype) for col, dtype in
                          pd.read_csv(csv_path, nrows=50).dtypes.items()}
    except Exception:  # pragma: no cover - schema is a hint, never fatal
        initial_schema = {}

    # ---- Step 1: profile ----
    emit({"type": "step_start", "step": "profile"})
    profile_res = loop.run_step(
        specs.profile_spec(data_ref),
        {"run_id": rid, "files": files, "schema": initial_schema, "target": cfg.get("target_col", "?"),
         "sensitive": cfg.get("sensitive_col", "?"), "excluded": []},
        max_retries=3, sandbox_func=sandbox_func, use_template=template_mode,
        on_attempt=emit_attempt,
    )
    emit({"type": "step_end", "step": "profile", "ok": profile_res.ok})
    steps_run.append({"step": "profile", "ok": profile_res.ok, "source": profile_res.source})
    if not profile_res.ok or "profile.json" not in profile_res.files:
        result.ok = False
        result.error = f"The profile step failed: {profile_res.stderr[:500]}"
        result.duration_s = time.monotonic() - started
        return result
    for k, v in profile_res.files.items():
        files[f"/data/{k}"] = v
        (run_dir / k).write_bytes(v)
    profile = json.loads(profile_res.files["profile.json"])

    # ---- Step 2: plan ----
    with llm.usage_scope("plan", rid) as usage:
        plan_started = time.monotonic()
        plan = planner.plan_for(profile, cfg, chat=chat)
        loop.record_stage("plan", "generated" if usage else "template",
                          time.monotonic() - plan_started, usage, ok=not bool(plan.get("error")))
    if plan.get("error"):
        result.ok = False
        result.error = _friendly_error(plan["error"], profile)
        result.duration_s = time.monotonic() - started
        return result
    emit({"type": "plan", "steps": plan["steps"]})

    schema = profile.get("columns") or {}
    context = {
        "run_id": rid,
        "files": files,
        "schema": schema,
        "target": cfg.get("target_col", "?"),
        "sensitive": cfg.get("sensitive_col", "?"),
        "excluded": list(plan.get("exclude_columns") or []),
    }

    # ---- Steps 3..n: execute the plan ----
    # Steps that share no data dependency run concurrently (e.g. group_metrics
    # and explain after baseline; flag and then mitigate after that). Each
    # level's results are merged back into the shared `files`/run_dir on the
    # main thread, so `files` is never mutated from worker threads.
    for level in _plan_levels(list(plan["steps"])):
        emit({"type": "level_start", "steps": level})
        results: dict[str, loop.StepResult] = {}
        if len(level) == 1:
            step = level[0]
            emit({"type": "step_start", "step": step})
            results[step] = _run_one_step(step, data_ref, context, sandbox_func,
                                          template_mode, emit_attempt)
        else:
            def _work(s):
                emit({"type": "step_start", "step": s})
                return s, _run_one_step(s, data_ref, context, sandbox_func,
                                        template_mode, emit_attempt)
            with ThreadPoolExecutor(max_workers=len(level)) as pool:
                futures = [pool.submit(_work, s) for s in level]
                for fut in futures:
                    s, res = fut.result()
                    results[s] = res

        for step, res in results.items():
            emit({"type": "step_end", "step": step, "ok": res.ok, "source": res.source})
            steps_run.append({"step": step, "ok": res.ok, "source": res.source,
                              "attempts": res.attempts})
            if not res.ok:
                err_key = _step_error_key(res.stderr)
                if err_key:
                    result.error = _friendly_error(err_key, profile)
                else:
                    result.error = f"Step '{step}' failed after repairs and the fallback template: {res.stderr[:500]}"
                result.ok = False
                result.duration_s = time.monotonic() - started
                return result
            for k, v in res.files.items():
                files[f"/data/{k}"] = v
                (run_dir / k).write_bytes(v)
        emit({"type": "level_end", "steps": level})

    # ---- Report ----
    facts = report_mod.load_facts(run_dir)
    emit({"type": "report_start"})
    with llm.usage_scope("report", rid) as usage:
        report_started = time.monotonic()
        report_md, source = report_mod.generate_report(facts, cfg, chat=chat)
        loop.record_stage("report", "generated" if source == "llm" else "template",
                          time.monotonic() - report_started, usage)
    # Refresh after reporter calls have finished, so the table includes its own
    # retries, tokens and generation latency without another model request.
    facts = report_mod.load_facts(run_dir)
    report_md = report_mod.with_cost_table(report_md, facts)
    if report_mod.number_validator.validate(report_md, {"config": cfg, **facts}):
        report_md = report_mod.template_report(facts, cfg)
        source = "template"
    (run_dir / "report.md").write_text(report_md, encoding="utf-8")
    emit({"type": "report_end", "source": source})

    # ---- Charts (phone-readable PNGs) ----
    _render_charts(run_dir, facts)

    result.ok = True
    result.report_md = report_md
    result.report_source = source
    result.token_usage = _token_usage(rid)
    result.duration_s = time.monotonic() - started
    emit({"type": "done", "ok": True, "duration_s": result.duration_s})
    return result


def _token_usage(run_id: str) -> dict:
    entries = llm.load_usage(run_id)
    prompt = sum(int((e.get("usage") or {}).get("prompt_tokens") or 0) for e in entries)
    completion = sum(int((e.get("usage") or {}).get("completion_tokens") or 0) for e in entries)
    return {"calls": len(entries), "prompt_tokens": prompt,
            "completion_tokens": completion, "total_tokens": prompt + completion}


def _render_charts(run_dir: Path, facts: dict) -> None:
    """Render the per-group and before/after charts into the run directory."""
    from reporting.charts import before_after_chart, group_metrics_chart

    try:
        gm = facts.get("group_metrics")
        if gm and gm.get("groups"):
            group_metrics_chart(gm, str(run_dir / "group_metrics.png"))
        mr = facts.get("mitigation_results")
        if mr and mr.get("before"):
            before_after_chart(mr, str(run_dir / "mitigation.png"))
    except Exception as exc:  # pragma: no cover - charts must never break a run
        log.warning("chart rendering failed: %s", exc)
