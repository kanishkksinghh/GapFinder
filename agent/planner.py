"""Planner: turn profile.json + config.json into a validated ordered step plan.

The planner model (Super/Ultra) never sees raw data rows — only the profile
summary. On any failure (bad JSON, missing key, empty plan) it falls back to a
deterministic default plan so the pipeline always proceeds. Step names are
validated against a fixed allowlist.

Error cases return `{"error": ...}` which the pipeline surfaces to the UI:
  - target_not_binary  (legacy key: profile target has < 2 classes)
  - single_group       (sensitive column has < 2 groups)
  - prediction_not_binary (Mode B prediction column not binary for a binary target)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import llm

ALLOWED_STEPS = {
    "profile", "baseline", "group_metrics", "explain", "flag", "mitigate",
    "ingest_predictions", "threshold_mitigate",
}

# Steps that are the *default* plan per mode, excluding profile (already run).
DEFAULT_PLAN_TRAIN = ["baseline", "group_metrics", "explain", "flag", "mitigate"]
DEFAULT_PLAN_PREDICTIONS = ["ingest_predictions", "group_metrics", "flag"]


MULTICLASS_UNSUPPORTED_STEPS = ("mitigate", "threshold_mitigate")


def _is_multiclass(profile: dict) -> bool:
    return len(profile.get("target_counts") or {}) > 2


def _apply_multiclass_plan_rules(plan: dict, multiclass: bool) -> dict:
    """Drop binary-only mitigation steps for multi-class audits."""
    if not multiclass:
        return plan
    steps = list(plan.get("steps") or [])
    skipped = [s for s in steps if s in MULTICLASS_UNSUPPORTED_STEPS]
    if not skipped:
        return plan
    adjusted = dict(plan)
    adjusted["steps"] = [s for s in steps if s not in MULTICLASS_UNSUPPORTED_STEPS]
    adjusted["warnings"] = list(plan.get("warnings") or []) + [
        "multi-class target: skipped binary-only mitigation step(s): "
        + ", ".join(skipped)
    ]
    return adjusted


def default_plan(config: dict) -> dict:
    """Deterministic plan for a mode; used on LLM failure or no API key."""
    mode = (config.get("mode") or "train").strip().lower()
    warnings = []
    if mode == "predictions":
        steps = list(DEFAULT_PLAN_PREDICTIONS)
        if config.get("score_col"):
            steps.append("threshold_mitigate")
        else:
            warnings.append("no score column: AUROC and threshold adjustment are skipped")
        if not config.get("pred_col"):
            warnings.append("missing prediction column (pred_col)")
    else:
        mode = "train"
        steps = list(DEFAULT_PLAN_TRAIN)
    return {
        "steps": steps,
        "exclude_columns": list(config.get("exclude_columns") or []),
        "warnings": warnings,
        "notes": "deterministic default plan",
    }


def check_profile_errors(profile: dict, config: dict) -> str | None:
    """Return an error key if the profile forbids an audit, else None."""
    target_counts = profile.get("target_counts") or {}
    if len(target_counts) < 2:
        return "target_not_binary"
    group_counts = profile.get("group_counts") or {}
    if len(group_counts) < 2:
        return "single_group"
    mode = (config.get("mode") or "train").strip().lower()
    if mode == "predictions":
        # prediction binary-ness is validated by the ingest step; but if the
        # profile already knows the column we can catch it early.
        pred_col = config.get("pred_col")
        if pred_col and pred_col in profile.get("columns", {}):
            # dtype-based early check is not reliable for label encoding;
            # real validation happens in ingest_predictions.
            pass
    return None


def _extract_json(text: str) -> str | None:
    """Pull the first balanced JSON object out of raw model output."""
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _sanitize_plan(plan: dict) -> dict | None:
    """Validate a candidate plan: steps all allowed, must contain at least one
    executable step after profile. Returns None if unusable."""
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        return None
    if not all(isinstance(s, str) and s in ALLOWED_STEPS for s in steps):
        return None
    cleaned = []
    for s in steps:
        if s != "profile" and s not in cleaned:
            cleaned.append(s)
    if not cleaned:
        return None
    return {
        "steps": cleaned,
        "exclude_columns": plan.get("exclude_columns") or [],
        "warnings": plan.get("warnings") or [],
        "notes": plan.get("notes") or "",
    }


def plan_for(profile: dict, config: dict, *, chat=None, purpose: str = "planner") -> dict:
    """Return a validated plan dict, or {"error": key} for invalid inputs."""
    error = check_profile_errors(profile, config)
    if error:
        return {"error": error}

    multiclass = _is_multiclass(profile)
    fallback = _apply_multiclass_plan_rules(default_plan(config), multiclass)
    chat_fn = chat or llm.chat
    try:
        if chat is None and not llm.has_credentials():
            return fallback
        prompt = _planner_prompt(profile, config)
        for _attempt in range(2):  # one retry on invalid JSON
            raw = chat_fn("super", _PLANNER_SYSTEM, prompt, purpose=purpose, max_tokens=1024)
            body = _extract_json(raw)
            if body:
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    sanitized = _sanitize_plan(parsed)
                    if sanitized:
                        adjusted = _apply_multiclass_plan_rules(sanitized, multiclass)
                        if adjusted.get("steps"):
                            return adjusted
        return fallback
    except Exception:
        # any planner failure -> deterministic default plan
        return fallback


def _compact_profile(profile: dict, config: dict, *, max_cols: int = 40) -> dict:
    """Compact wide column maps in profile so planner prompts stay within budget."""
    cols = profile.get("columns")
    if not isinstance(cols, dict) or len(cols) <= max_cols:
        return profile
    priority = {
        str(c)
        for c in (
            config.get("target_col"),
            config.get("sensitive_col"),
            config.get("pred_col"),
            config.get("score_col"),
            *(config.get("exclude_columns") or []),
        )
        if c
    }
    kept = {k: v for k, v in cols.items() if k in priority}
    rest = [(k, v) for k, v in cols.items() if k not in priority]
    room = max(0, max_cols - len(kept))
    for k, v in rest[:room]:
        kept[k] = v
    omitted = rest[room:]
    by_dtype: dict[str, int] = {}
    for _, dt in omitted:
        by_dtype[str(dt)] = by_dtype.get(str(dt), 0) + 1
    compact = dict(profile)
    compact["columns"] = kept
    compact["columns_omitted"] = {"count": len(omitted), "by_dtype": by_dtype}
    return compact


def _planner_prompt(profile: dict, config: dict) -> str:
    compact_profile = _compact_profile(profile, config)
    return (
        "Data profile:\n"
        + json.dumps(compact_profile, indent=2, default=str)
        + "\n\nConfig:\n"
        + json.dumps(config, indent=2, default=str)
        + "\n\nReturn JSON in this shape:\n"
        '{"steps": [...], "exclude_columns": [], "warnings": [], "notes": ""}'
    )


_PLANNER_SYSTEM = (
    "You are the planning module of a fairness-audit agent for tabular binary or "
    "multi-class classifiers. "
    "You never see raw data rows; you see only a schema and summary statistics.\n"
    "Your job: produce an ordered audit plan as JSON. Do not write code.\n"
    "Rules:\n"
    "- Output ONLY valid JSON, no prose, no markdown fences.\n"
    "- Use only these step names: profile, baseline, ingest_predictions, group_metrics, "
    "explain, flag, mitigate, threshold_mitigate.\n"
    "- If config.mode is 'train': use baseline, group_metrics, explain, flag, mitigate.\n"
    "- If config.mode is 'predictions': use ingest_predictions instead of baseline; never "
    "include explain or mitigate; include threshold_mitigate ONLY if a score column is present. "
    "Add a warning listing each skipped analysis and why.\n"
    "- If profile.target_counts has more than 2 classes: omit mitigate and threshold_mitigate "
    "and add a warning because mitigation is binary-only.\n"
    "- If a group has fewer than 30 samples, add a warning; do not skip the audit.\n"
    "- Exclude the sensitive column from model features unless config says otherwise.\n"
    "- Suggest columns that look like identifiers (IDs, names) for exclusion.\n"
    'Return: {"steps": [...], "exclude_columns": [], "warnings": [], "notes": ""}'
)
