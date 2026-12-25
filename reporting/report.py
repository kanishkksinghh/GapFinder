"""Report generation with a hard traceability guarantee.

1. Load every JSON fact produced by the pipeline from the run directory.
2. Ask the reporter model (Super/Ultra) to write the report using ONLY those
   facts (prompts/reporter.md).
3. Run the number validator on the result. If any number is unmatched, retry
   once with the unmatched numbers listed as errors; if it still fails, fall
   back to `template_report`, a deterministic markdown report filled directly
   from JSON with no LLM at all.

The template report is the safety net: it always passes the validator because
every number it emits is literally read from the JSON facts.
"""

from __future__ import annotations

import base64
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from . import number_validator
from agent import llm

CHART_FILES = (
    ("group_metrics.png", "Subgroup Metrics"),
    ("mitigation.png", "Mitigation Before vs After"),
    ("shap_bar.png", "Feature Drivers (SHAP)"),
)

FACT_FILES = (
    "config", "profile", "model_metrics", "group_metrics", "shap_summary",
    "flags", "mitigation_results", "ingest_report", "run_log",
)


def load_facts(run_dir: Path) -> dict:
    """Read all JSON outputs present in the run directory.

    Returns {"file": <parsed dict>} for the files that exist, and a merged
    `_all` dict (deep-merged by top-level key) used by the number validator.
    """
    facts: dict = {}
    merged: dict = {}
    for name in FACT_FILES:
        path = run_dir / f"{name}.json"
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if name == "run_log" and isinstance(data, list):
            facts[name] = data
        elif isinstance(data, dict):
            facts[name] = data
            for k, v in data.items():
                merged[k] = v
    facts["_all"] = merged
    return facts


def _fmt(v, digits: int = 3) -> str:
    if v is None:
        return "not computed"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def _pct(v, digits: int = 1) -> str:
    if v is None:
        return "not computed"
    try:
        return f"{float(v) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return str(v)


def _gap_name(metric: str) -> str:
    return {
        "equal_opportunity": "equal opportunity (recall)",
        "demographic_parity": "demographic parity (selection rate)",
        "fpr_difference": "false-positive rate",
    }.get(metric, metric)


def template_report(facts: dict, config: dict | None = None) -> str:
    """Deterministic report built directly from JSON facts. No LLM involved.

    Every number printed comes from `facts` (or the structural allowlist), so
    the number validator always passes.
    """
    profile = facts.get("profile") or {}
    gm = facts.get("group_metrics") or {}
    flags = facts.get("flags") or {}
    shap = facts.get("shap_summary") or {}
    mit = facts.get("mitigation_results") or {}
    mm = facts.get("model_metrics") or {}
    mode = (config or {}).get("mode", "train")

    lines: list[str] = []
    lines.append("# Fairness Audit Report")
    lines.append("")

    overall = gm.get("overall") or {}
    acc = overall.get("accuracy")
    groups = gm.get("groups") or {}

    primary = None
    if isinstance(flags.get("primary_gap"), dict):
        primary = flags["primary_gap"]
    if primary is None and mit:
        pm = mit.get("primary_gap")
        if pm and pm in (mit.get("before") or {}):
            primary = {"metric": pm}

    headline_gap = ""
    if primary:
        metric = primary.get("metric", "")
        headline_gap = (
            f"The largest flagged gap is {_gap_name(metric)} at "
            f"{_fmt(primary.get('gap'))} (worse group: {primary.get('worse_group')})."
        )
    lines.append("## Headline")
    lines.append(
        f"The audited model reaches {_pct(acc)} overall accuracy "
        f"{'(AUROC ' + _pct(overall.get('auroc')) + ')' if overall.get('auroc') is not None else '(AUROC not computed)'} "
        f"on the test set ({len(groups)} group(s)). {headline_gap}"
    )
    lines.append("")

    lines.append("## 1. Model Performance")
    if mm and mm.get("models"):
        for name, m in (mm["models"] or {}).items():
            auroc = m.get("auroc")
            auroc_s = _pct(auroc) if auroc is not None else "not computed"
            best = " (best model, used for the audit)" if name == mm.get("best_model") else ""
            lines.append(f"- **{name}**{best}: accuracy {_pct(m.get('accuracy'))}, AUROC {auroc_s}")
    else:
        model = gm.get("model") or "predictions"
        lines.append(f"- Model: **{model}**. Accuracy {_pct(acc)}"
                     + (f", AUROC {_pct(overall.get('auroc'))}" if overall.get("auroc") is not None else ", AUROC not computed")
                     + ".")
    for w in (mm.get("warnings") or []):
        lines.append(f"- Warning: {w}")
    lines.append("")

    lines.append("## 2. Subgroup Results")
    lines.append("")
    lines.append(
        "| Group | n | Accuracy | Recall (TPR) | Recall 95% CI | Precision | FPR "
        "| Selection rate | Selection rate 95% CI |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for g, m in groups.items():
        rec_ci = m.get("recall_ci")
        rec_ci_s = (
            f"[{_pct(rec_ci['low'])}, {_pct(rec_ci['high'])}]"
            if isinstance(rec_ci, dict) and rec_ci.get("low") is not None and rec_ci.get("high") is not None
            else "—"
        )
        sel_ci = m.get("selection_rate_ci")
        sel_ci_s = (
            f"[{_pct(sel_ci['low'])}, {_pct(sel_ci['high'])}]"
            if isinstance(sel_ci, dict) and sel_ci.get("low") is not None and sel_ci.get("high") is not None
            else "—"
        )
        lines.append(
            f"| {g} | {m.get('n')} | {_pct(m.get('accuracy'))} | {_pct(m.get('recall'))} "
            f"| {rec_ci_s} | {_pct(m.get('precision'))} | {_pct(m.get('fpr'))} "
            f"| {_pct(m.get('selection_rate'))} | {sel_ci_s} |"
        )
    lines.append("")
    for w in (gm.get("warnings") or []):
        lines.append(f"- Warning: {w}")
    lines.append("")

    lines.append("## 3. Flagged Gaps")
    fl = flags.get("flags") or []
    if fl:
        lines.append(
            "| Metric | Gap | 95% CI | Severity | Worse group | Better group | "
            "Group ranking (worst → best) |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for f in fl:
            group_values = f.get("group_values")
            ranking = " → ".join(
                f"{item['group']} ({_pct(item['value'])})"
                for item in group_values
                if isinstance(item, dict)
                and item.get("group") is not None
                and item.get("value") is not None
            ) if isinstance(group_values, list) else ""
            if not ranking:
                ranking = "—"

            gap_ci = ((gm.get("gaps") or {}).get(f.get("metric")) or {}).get("gap_ci")
            gap_ci_s = (
                f"[{_fmt(gap_ci['low'])}, {_fmt(gap_ci['high'])}]"
                if isinstance(gap_ci, dict) and gap_ci.get("low") is not None and gap_ci.get("high") is not None
                else "—"
            )

            lines.append(
                f"| {_gap_name(f.get('metric'))} | {_fmt(f.get('gap'))} | {gap_ci_s} | {f.get('severity')} "
                f"| {f.get('worse_group')} | {f.get('better_group')} | {ranking} |"
            )
    else:
        lines.append("No gap met the flagging threshold.")
    for w in (flags.get("warnings") or []):
        lines.append(f"- Warning: {w}")
    lines.append("")

    lines.append("## 4. What Drives the Gap (SHAP)")
    top = shap.get("top_features") or []
    if top:
        for f in top[:10]:
            proxy = " — possible proxy for the sensitive column" if f.get("possible_proxy") else ""
            lines.append(
                f"- **{f.get('feature')}**: importance {_fmt(f.get('value'))}, "
                f"association with the sensitive column {_fmt(f.get('association'))}{proxy}"
            )
        per_group = shap.get("per_group") or {}
        if per_group:
            lines.append("")
            lines.append("### Per-group top drivers (top 5)")
            for grp in sorted(per_group):
                items = per_group[grp] or []
                summary_str = ", ".join(
                    f"{item.get('feature')} ({_fmt(item.get('value'))})"
                    for item in items[:5]
                )
                lines.append(f"- **{grp}**: {summary_str or 'none'}")
        cross_diff = shap.get("cross_group_diff") or []
        if cross_diff:
            lines.append("")
            lines.append("### Cross-group importance differences")
            lines.append("| Feature | Max diff | Highest group | Lowest group |")
            lines.append("|---|---|---|---|")
            for item in cross_diff[:5]:
                lines.append(
                    f"| {item.get('feature')} | {_fmt(item.get('diff'))} | "
                    f"{item.get('max_group')} ({_fmt(item.get('max_value'))}) | "
                    f"{item.get('min_group')} ({_fmt(item.get('min_value'))}) |"
                )
        lines.append("- Note: SHAP shows model behavior, not causation.")
    else:
        lines.append("SHAP was not computed for this audit.")
    lines.append("")

    lines.append("## 5. Mitigation: Before vs After")
    if mit:
        before = mit.get("before") or {}
        after = mit.get("after") or {}
        delta = mit.get("delta") or {}
        lines.append(f"Method: **{mit.get('method')}**. Verdict: **{mit.get('verdict')}**.")
        lines.append("")
        lines.append("| Metric | Before | After | Change |")
        lines.append("|---|---|---|---|")
        for metric in ("accuracy", "equal_opportunity", "demographic_parity", "fpr_difference"):
            lines.append(
                f"| {metric} | {_fmt(before.get(metric))} | {_fmt(after.get(metric))} "
                f"| {_fmt(delta.get(metric))} |"
            )
        lines.append("")
        lines.append(
            f"Accuracy cost of mitigation: {_fmt(mit.get('accuracy_cost'))} percentage points."
        )
        sr = mit.get("seed_range") or {}
        if sr.get("before") or sr.get("after"):
            lines.append(
                f"Seed range across runs (42, 43, 44) is reported in mitigation_results.json "
                "so a single lucky split cannot sell a win."
            )
        for w in (mit.get("warnings") or []):
            lines.append(f"- Warning: {w}")
    else:
        lines.append("No mitigation was run for this audit.")
    lines.append("")

    lines.append("## 6. Limitations and Caveats")
    lines.append(
        "- Fairness metrics can conflict; improving one can worsen another.\n"
        "- SHAP explains what the model relies on, not why the world works that way.\n"
        "- One dataset and one mitigation are not a general guarantee.\n"
        "- Small groups (n < 30) produce noisy estimates."
    )
    if mode == "predictions":
        lines.append(
            "- This audit inspected uploaded predictions only; the model itself was not examined."
        )
    lines.append("")

    lines.append("## 7. Reproducibility")
    lines.append(
        f"- Random seed: 42 (multi-seed runs 42, 43, 44 for mitigation).\n"
        f"- Split: 70/30 stratified on the target.\n"
        f"- Models: logistic regression and gradient boosting (scikit-learn).\n"
        f"- Sensitive column: {profile.get('sensitive_col') or 'unknown'}; "
        f"target column: {profile.get('target_col') or 'unknown'}.\n"
        f"- Run date: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}.\n"
        f"- Input mode: {'train for me' if mode != 'predictions' else 'bring your own predictions'}."
    )
    lines.append("")

    if mode == "predictions":
        lines.append("## Scope of this audit")
        ingest = facts.get("ingest_report") or {}
        skipped = [
            "SHAP explanation (the model was not available)",
            "reweighting mitigation (the model was not available)",
        ]
        if not ingest.get("has_scores"):
            skipped.append("AUROC and threshold adjustment (no score column supplied)")
        lines.append(
            "The following analyses were skipped: "
            + ("; ".join(skipped) if skipped else "none.")
            + " Each was skipped because the model itself was not available for "
            "inspection, so the audit covers the uploaded predictions only."
        )
        lines.append(
            "Results reflect only the uploaded predictions and assume they came from "
            "data the model was not trained on."
        )
        lines.append("")

    return with_cost_table("\n".join(lines), facts)


def with_cost_table(markdown: str, facts: dict) -> str:
    """Append deterministic telemetry to either reporter or template output."""
    heading = number_validator.COST_HEADING
    # Replace our previous table while preserving any following report sections.
    if heading in markdown:
        before, after = markdown.split(heading, 1)
        tail = after.split("\n## ", 1)
        markdown = before.rstrip() + ("\n## " + tail[1] if len(tail) == 2 else "")
    rows = number_validator.cost_rows(facts)
    if not rows:
        return markdown
    table = "\n".join([heading, "", number_validator.COST_HEADER,
                       "|---|---|---:|---:|---:|---:|", *rows])
    note = ("Estimates use configured per-model USD rates; unknown means pricing or usage "
            "was unavailable. Durations include generation/repair, sandbox and validation "
            "for audit stages, and generation for the report. Parallel stage durations "
            "overlap and are not total run wall time.")
    return markdown.rstrip() + "\n\n" + table + "\n\n" + note + "\n"


def _extract_section(heading: str, text: str) -> str | None:
    idx = text.find(f"## {heading}")
    if idx < 0:
        return None
    rest = text[idx:]
    m = re.search(r"```\n(.*?)\n```", rest, re.DOTALL)
    return m.group(1).strip() if m else None


def _load_reporter_prompts() -> tuple[str, str]:
    path = Path(__file__).resolve().parent.parent / "prompts" / "reporter.md"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        system = _extract_section("System Prompt", text)
        user = _extract_section("User Prompt Template", text)
        if system and user:
            return system, user
    system = (
        "You write fairness-audit reports for ML practitioners who are not fairness specialists.\n"
        "Hard rules:\n"
        "- Use ONLY numbers that appear in the provided JSON. Never compute new numbers.\n"
        "- If a value is null or missing, say it could not be computed.\n"
        "- Say 'the model performs worse for group X on metric Y'. Never say 'biased' or "
        "'discriminatory' as a conclusion.\n"
        "- Always state the accuracy cost of mitigation, any gap that got worse, and n per group.\n"
        "- Include a Limitations section: metrics can conflict, SHAP shows model behavior not "
        "causation, one dataset and one mitigation are not a general guarantee, small groups are noisy.\n"
        "- If the mitigation verdict is 'no_improvement' or 'mixed', say so plainly.\n"
        "- In predictions mode, never imply the tool inspected the user's model."
    )
    user = (
        "profile.json:\n{profile}\n\nmodel_metrics.json:\n{model_metrics}\n\n"
        "group_metrics.json:\n{group_metrics}\n\nshap_summary.json:\n{shap}\n\n"
        "flags.json:\n{flags}\n\nmitigation_results.json:\n{mitigation}\n\n"
        "Write the report with sections: # Fairness Audit Report, ## Headline, "
        "## 1. Model Performance, ## 2. Subgroup Results, ## 3. Flagged Gaps, "
        "## 4. What Drives the Gap (SHAP), ## 5. Mitigation: Before vs After, "
        "## 6. Limitations and Caveats, ## 7. Reproducibility."
    )
    return system, user


def _user_prompt(facts: dict, config: dict) -> str:
    _, user = _load_reporter_prompts()
    return user.format(
        profile=json.dumps(facts.get("profile") or {}, indent=2),
        model_metrics=json.dumps(facts.get("model_metrics") or {}, indent=2),
        group_metrics=json.dumps(facts.get("group_metrics") or {}, indent=2),
        shap=json.dumps(facts.get("shap_summary") or {}, indent=2),
        flags=json.dumps(facts.get("flags") or {}, indent=2),
        mitigation=json.dumps(facts.get("mitigation_results") or {}, indent=2),
    )


def generate_report(facts: dict, config: dict | None = None, *, chat=None) -> tuple[str, str]:
    """Return (report_markdown, source) where source is 'llm' or 'template'.

    If the LLM is unavailable (no API key, offline) it immediately falls back
    to the template report.
    """
    config = config or {}
    facts_for_validator = dict(facts.get("_all") or {})
    facts_for_validator.update(config)
    merged_data = {"config": config, **facts}

    if not chat and not _has_key():
        return template_report(facts, config), "template"

    chat_fn = chat or llm.chat
    system, _ = _load_reporter_prompts()
    for attempt in range(2):
        try:
            user = _user_prompt(facts, config)
            if attempt == 1:
                user += "\n\nEarlier draft had unmatched numbers; rewrite using ONLY the JSON values above."
            raw = chat_fn("super", system, user, purpose="reporter", max_tokens=4096)
        except Exception:
            return template_report(facts, config), "template"
        report = with_cost_table(raw.strip(), facts)
        unmatched = number_validator.validate(report, merged_data)
        if not unmatched:
            return report, "llm"
    return template_report(facts, config), "template"


def _has_key() -> bool:
    import os

    return bool(os.getenv("NEBIUS_API_KEY"))


def _inline_markdown(text: str) -> str:
    """Escape HTML first, then render safe inline bold and code spans."""
    escaped = html.escape(text, quote=True)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    return escaped


def _markdown_to_html(markdown_text: str) -> str:
    """Minimal dependency-free Markdown to HTML converter for audit reports."""
    lines = markdown_text.splitlines()
    out: list[str] = []
    i = 0

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped:
            i += 1
            continue

        # Headings
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            out.append(f"<h{level}>{_inline_markdown(heading.group(2))}</h{level}>")
            i += 1
            continue

        # Pipe tables
        if (
            stripped.startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1])
        ):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            out.append("<table><thead><tr>")
            out.extend(f"<th>{_inline_markdown(h)}</th>" for h in headers)
            out.append("</tr></thead><tbody>")
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                out.append("<tr>")
                out.extend(f"<td>{_inline_markdown(c)}</td>" for c in cells)
                out.append("</tr>")
                i += 1
            out.append("</tbody></table>")
            continue

        # Unordered lists
        if re.match(r"^[-*]\s+", stripped):
            out.append("<ul>")
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                out.append(f"<li>{_inline_markdown(item)}</li>")
                i += 1
            out.append("</ul>")
            continue

        # Paragraph
        para: list[str] = []
        while i < len(lines) and lines[i].strip():
            peek = lines[i].strip()
            if (
                re.match(r"^(#{1,6})\s+", peek)
                or re.match(r"^[-*]\s+", peek)
                or (
                    peek.startswith("|")
                    and i + 1 < len(lines)
                    and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1])
                )
            ):
                break
            para.append(peek)
            i += 1
        out.append(f"<p>{_inline_markdown(' '.join(para))}</p>")

    return "\n".join(out)


def _chart_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def export_html(
    run_dir: str | Path,
    markdown_text: str | None = None,
    *,
    output_path: str | Path | None = None,
    title: str = "GapFinder Fairness Audit Report",
) -> str:
    """Render a standalone, self-contained HTML report with base64-inlined charts.

    Inlines any present chart PNGs (group_metrics.png, mitigation.png, shap_bar.png)
    from ``run_dir`` as data URIs so the output requires no external assets.
    """
    rd = Path(run_dir)
    if markdown_text is None:
        report_path = rd / "report.md"
        markdown_text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""

    body_html = _markdown_to_html(markdown_text)

    figures: list[str] = []
    for filename, caption in CHART_FILES:
        chart_path = rd / filename
        if chart_path.is_file():
            uri = _chart_data_uri(chart_path)
            safe_caption = html.escape(caption, quote=True)
            figures.append(
                f'<figure><figcaption>{safe_caption}</figcaption>'
                f'<img src="{uri}" alt="{safe_caption}"></figure>'
            )
    charts_html = (
        '<section class="charts"><h2>Charts</h2>' + "\n".join(figures) + "</section>"
        if figures
        else ""
    )

    safe_title = html.escape(title, quote=True)
    document = (
        "<!doctype html>"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{safe_title}</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;"
        "line-height:1.55;color:#1f2937;background:#fff;max-width:920px;"
        "margin:0 auto;padding:2rem 1.25rem;}"
        "h1,h2,h3{color:#111827;margin-top:1.5rem;margin-bottom:0.5rem;}"
        "h1{border-bottom:2px solid #e5e7eb;padding-bottom:0.4rem;margin-top:0;}"
        "table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:0.95rem;}"
        "th,td{border:1px solid #d1d5db;padding:0.45rem 0.65rem;text-align:left;}"
        "th{background:#f3f4f6;font-weight:600;}"
        "code{background:#f3f4f6;padding:0.1rem 0.3rem;border-radius:4px;font-size:0.9em;}"
        "ul{padding-left:1.35rem;}"
        ".charts figure{margin:1.25rem 0;padding:0.75rem;border:1px solid #e5e7eb;"
        "border-radius:6px;page-break-inside:avoid;}"
        ".charts figcaption{font-weight:600;margin-bottom:0.5rem;color:#374151;}"
        ".charts img{max-width:100%;height:auto;display:block;}"
        "@media print{body{padding:0;max-width:none;}}"
        "</style></head><body>"
        f"<main>{body_html}{charts_html}</main>"
        "</body></html>\n"
    )

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(document, encoding="utf-8")
    return document


def export_pdf(
    run_dir: str | Path,
    output_path: str | Path | None = None,
    markdown_text: str | None = None,
) -> Path:
    """Export the standalone HTML report to PDF using optional ``weasyprint``.

    Raises RuntimeError with installation instructions when ``weasyprint`` is not
    installed in the current environment.
    """
    try:
        import weasyprint  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "PDF export requires optional dependency 'weasyprint'. "
            "Install it with: pip install weasyprint"
        ) from exc

    rd = Path(run_dir)
    target = Path(output_path) if output_path is not None else rd / "report.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    html_content = export_html(rd, markdown_text=markdown_text)
    weasyprint.HTML(string=html_content).write_pdf(str(target))
    return target
