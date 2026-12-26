"""Code-first dashboard layout, reconciliation, and confidence scoring. No LLM."""
from __future__ import annotations

import math
from typing import Any, Literal

from verity.analytics.premises import assess_premise, premise_check_fact
from verity.dashboard.spec import (
    ChartComparison,
    ChartSpec,
    DashboardSpec,
    Panel,
    validate_spec_metrics,
)
from verity.semantic.schema import SemanticLayer

ConfidenceLevel = Literal["low", "medium", "high"]
_MIN_SAMPLE_ROWS = 30


def _coerce_float(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _kpi_totals(raw_panels: list[dict[str, Any]]) -> dict[str, tuple[float, int]]:
    totals: dict[str, tuple[float, int]] = {}
    for panel in raw_panels:
        if panel.get("status") != "ok":
            continue
        if panel.get("type") != "kpi_row":
            continue
        for row in panel.get("rows") or []:
            if not isinstance(row, dict):
                continue
            metric = str(row.get("metric") or "")
            current = _coerce_float(row.get("current"))
            if metric and current is not None:
                totals[metric] = (current, int(panel["id"]))
    return totals


def _panel_metric_sum(panel: dict[str, Any], metric_name: str) -> float | None:
    rows = panel.get("rows") or []
    if not rows:
        return None
    if panel.get("full_breakdown") or "full_rows_sum" not in panel:
        # Sum the rendered rows directly so any planted row mismatch is detected.
        values: list[float] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw = row.get("current") if "current" in row else row.get(metric_name)
            num = _coerce_float(raw)
            if num is not None:
                values.append(num)
        return math.fsum(values) if values else None
    full_sum = _coerce_float(panel.get("full_rows_sum"))
    return full_sum


def reconcile_panels(
    raw_panels: list[dict[str, Any]],
    layer: SemanticLayer,
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Reconcile additive KPI totals against breakdown/waterfall row sums.

    Emits one reconciliation fact per ``(metric, by)`` panel group and flags
    whether the check was substantive (>= 2 segments). Returns
    ``(passed, facts, notes)``. Never silently ignores a mismatch.
    """
    active_panels = [p for p in raw_panels if not p.get("omitted")]
    kpi_totals = _kpi_totals(active_panels)
    if not kpi_totals:
        return True, [], []

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    notes: list[str] = []
    passed = True

    for metric_name, (kpi_val, kpi_panel_id) in kpi_totals.items():
        metric = layer.metric(metric_name)
        if metric is None or not metric.additive:
            continue
        for panel in active_panels:
            if panel.get("status") != "ok":
                continue
            if panel.get("type") not in {"bar", "waterfall", "table", "delta_table"}:
                continue
            if panel.get("mode") in {"fx_waterfall", "volume_basket"}:
                continue
            if metric_name not in (panel.get("metrics") or []):
                continue
            breakdown_sum = _panel_metric_sum(panel, metric_name)
            if breakdown_sum is None:
                continue
            panel_id = int(panel["id"])
            by_key = str(panel.get("by") or f"p{panel_id}")
            group_key = (metric_name, by_key)
            segment_count = int(
                panel.get("breakdown_segments")
                if panel.get("breakdown_segments") is not None
                else len(panel.get("rows") or [])
            )
            substantive = segment_count >= 2
            diff = breakdown_sum - kpi_val
            ok = math.isclose(kpi_val, breakdown_sum, rel_tol=1e-4, abs_tol=0.05)

            if not ok:
                passed = False
                msg = (
                    f"Reconciliation mismatch for {metric_name}: KPI panel {kpi_panel_id} "
                    f"total is {kpi_val:,.2f} but panel {panel_id} ({by_key}) "
                    f"sums to {breakdown_sum:,.2f} (diff {diff:+,.2f})."
                )
                notes.append(msg)
                fact = {
                    "id": f"reconciliation_mismatch_{metric_name}_{by_key}",
                    "label": msg,
                    "value": diff,
                    "unit": metric.unit,
                    "direction": "up" if diff > 0 else "down",
                    "evidence": {
                        "tool": "reconciliation",
                        "panel_id": panel_id,
                        "panel_ids": [panel_id],
                        "kpi_panel_id": kpi_panel_id,
                        "metric": metric_name,
                        "by": by_key,
                        "kpi_total": kpi_val,
                        "breakdown_sum": breakdown_sum,
                        "diff": diff,
                        "segment_count": segment_count,
                        "substantive": substantive,
                        "passed": False,
                    },
                }
            else:
                suffix = (
                    f" ({segment_count} segments)"
                    if substantive
                    else f" (trivial: {segment_count} segment)"
                )
                fact = {
                    "id": f"reconciliation_ok_{metric_name}_{by_key}",
                    "label": (
                        f"Reconciliation passed for {metric_name} by {by_key}: "
                        f"KPI ({kpi_val:,.2f}) matches sum ({breakdown_sum:,.2f}){suffix}."
                    ),
                    "value": diff,
                    "unit": metric.unit,
                    "direction": "flat",
                    "evidence": {
                        "tool": "reconciliation",
                        "panel_id": panel_id,
                        "panel_ids": [panel_id],
                        "kpi_panel_id": kpi_panel_id,
                        "metric": metric_name,
                        "by": by_key,
                        "kpi_total": kpi_val,
                        "breakdown_sum": breakdown_sum,
                        "diff": diff,
                        "segment_count": segment_count,
                        "substantive": substantive,
                        "passed": True,
                    },
                }

            existing = grouped.get(group_key)
            if existing is None:
                grouped[group_key] = fact
            else:
                ev = existing["evidence"]
                if panel_id not in ev["panel_ids"]:
                    ev["panel_ids"].append(panel_id)
                if (not ok and ev.get("passed")) or (
                    ok
                    and ev.get("passed")
                    and segment_count > int(ev.get("segment_count") or 0)
                ):
                    panel_ids = list(ev["panel_ids"])
                    fact["evidence"]["panel_ids"] = panel_ids
                    grouped[group_key] = fact

    return passed, list(grouped.values()), notes


def compute_confidence(
    raw_panels: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    *,
    reconciliation_passed: bool = True,
) -> tuple[ConfidenceLevel, list[str]]:
    """Compute confidence deterministically from explicit quality signals."""
    active_panels = [p for p in raw_panels if not p.get("omitted")]
    reasons: list[str] = []
    downgrades = 0

    failed = [int(p["id"]) for p in active_panels if p.get("status") == "failed"]
    if failed:
        downgrades += 1
        reasons.append(f"{len(failed)} panel(s) failed to execute (id: {failed}).")
    elif active_panels:
        reasons.append("All active panels executed successfully.")

    has_comparison = any(
        bool(p.get("has_comparison"))
        or (
            p.get("type") == "kpi_row"
            and any(r.get("previous") is not None for r in (p.get("rows") or []) if isinstance(r, dict))
        )
        for p in active_panels
        if p.get("status") == "ok"
    )
    if not has_comparison:
        downgrades += 1
        reasons.append("No comparison period was available.")
    else:
        reasons.append("Comparison period available.")

    sample_sizes = [
        len(p.get("rows") or [])
        for p in active_panels
        if p.get("status") == "ok"
        and p.get("type") in {"line", "bar", "waterfall", "table", "delta_table"}
    ]
    if sample_sizes and max(sample_sizes) < _MIN_SAMPLE_ROWS:
        downgrades += 1
        reasons.append(
            f"Small sample size: largest data panel has {max(sample_sizes)} row(s) (< {_MIN_SAMPLE_ROWS})."
        )
    elif sample_sizes:
        reasons.append(
            f"Sample size sufficient ({max(sample_sizes)} rows in largest data panel)."
        )

    kpi_pct: float | None = None
    for fact in facts:
        if str(fact.get("id") or "").startswith("kpi_"):
            ev = fact.get("evidence") or {}
            pct = _coerce_float(ev.get("pct_change"))
            if pct is not None:
                kpi_pct = pct
                break
    volatilities = [
        _coerce_float(p.get("volatility_pct"))
        for p in active_panels
        if p.get("status") == "ok" and p.get("volatility_pct") is not None
    ]
    volatilities = [v for v in volatilities if v is not None and v > 0]
    if kpi_pct is not None and volatilities:
        baseline_vol = volatilities[0]
        if abs(kpi_pct) < baseline_vol:
            downgrades += 1
            reasons.append(
                f"Observed change ({kpi_pct:+.1f}%) is smaller than normal trend variation ({baseline_vol:.1f}%)."
            )
        else:
            reasons.append(
                f"Change ({kpi_pct:+.1f}%) exceeds normal trend variation ({baseline_vol:.1f}%)."
            )

    broad_fact = next((f for f in facts if f.get("id") == "broad_based_change"), None)
    if broad_fact is not None:
        downgrades += 1
        reasons.append("No single segment explains the change.")

    recon_facts = [
        f for f in facts if (f.get("evidence") or {}).get("tool") == "reconciliation"
    ]
    if not reconciliation_passed:
        downgrades += 1
        reasons.append("Additive metric reconciliation check found a mismatch.")
    elif recon_facts:
        substantive_count = sum(
            1 for f in recon_facts if bool((f.get("evidence") or {}).get("substantive"))
        )
        if substantive_count == 0:
            downgrades += 1
            reasons.append(
                "Reconciliation was trivial (no breakdown panel had >= 2 segments)."
            )
        else:
            reasons.append(
                f"Additive reconciliation passed across {substantive_count} multi-segment group(s)."
            )

    if not reasons:
        reasons.append(
            "All panels succeeded, comparison period exists, and reconciliation passed."
        )

    if downgrades == 0:
        return "high", reasons
    if downgrades == 1:
        return "medium", reasons
    return "low", reasons


def _premise_scope_label(plan_meta: dict[str, Any]) -> str:
    values: list[str] = []
    for entry in plan_meta.get("filters") or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("kind") not in {"categorical", "entity"}:
            continue
        value = str(entry.get("value") or "").strip()
        if not value:
            label = str(entry.get("label") or "")
            if "=" in label:
                value = label.split("=", 1)[1].strip()
        if value and value not in values:
            values.append(value)
    return ", ".join(values)


def _dashboard_premise(
    plan_meta: dict[str, Any],
    facts: list[dict[str, Any]],
    raw_panels: list[dict[str, Any]],
    layer: SemanticLayer,
) -> dict[str, Any] | None:
    question = str(plan_meta.get("question") or "")
    if not question:
        return None
    primary_metric = str(plan_meta.get("primary_metric") or "")
    kpi_fact = next(
        (
            fact
            for fact in facts
            if fact.get("id") == f"kpi_{primary_metric}"
            and (fact.get("evidence") or {}).get("previous") is not None
        ),
        None,
    )
    if kpi_fact is None:
        kpi_fact = next(
            (
                fact
                for fact in facts
                if str(fact.get("id") or "").startswith("kpi_")
                and (fact.get("evidence") or {}).get("previous") is not None
            ),
            None,
        )
    if kpi_fact is None:
        return None
    evidence = kpi_fact.get("evidence") or {}
    metric_name = str(evidence.get("metric") or primary_metric)
    metric = layer.metric(metric_name)
    metric_label = (
        metric.label if metric is not None and metric.label
        else metric_name.replace("_", " ").title()
    )
    unit = metric.unit if metric is not None else str(kpi_fact.get("unit") or "")
    current = _coerce_float(evidence.get("current"))
    previous = _coerce_float(evidence.get("previous"))
    if current is None or previous is None:
        return None

    increases: list[dict[str, Any]] = []
    declines: list[dict[str, Any]] = []
    for raw in raw_panels:
        highlights = raw.get("premise_highlights")
        if not isinstance(highlights, dict):
            continue
        increase = highlights.get("largest_increase")
        decline = highlights.get("largest_decline")
        if isinstance(increase, dict):
            increases.append(increase)
        if isinstance(decline, dict):
            declines.append(decline)
    largest_increase = max(
        increases,
        key=lambda item: _coerce_float(item.get("change")) or float("-inf"),
        default=None,
    )
    largest_decline = min(
        declines,
        key=lambda item: _coerce_float(item.get("change")) or float("inf"),
        default=None,
    )
    actual = "up" if current > previous else "down" if current < previous else "flat"
    opposing = largest_decline if actual == "up" else largest_increase if actual == "down" else None
    opposing_segment = (
        str(opposing.get("segment")) if opposing is not None else None
    )
    opposing_change = (
        _coerce_float(opposing.get("change")) if opposing is not None else None
    )
    assessment = assess_premise(
        question,
        metric_label,
        current,
        previous,
        unit=unit,
        scope_label=_premise_scope_label(plan_meta),
        variation=evidence.get("variation"),
        opposing_segment=opposing_segment,
        opposing_change=opposing_change,
    )
    if assessment is None:
        return None
    assessment["_highlights"] = {
        "largest_increase": largest_increase,
        "largest_decline": largest_decline,
    }
    assessment["_actual_direction"] = actual
    return assessment


def _highlight_facts(
    assessment: dict[str, Any],
    facts: list[dict[str, Any]],
    metric_name: str,
    unit: str,
) -> list[dict[str, Any]]:
    highlights = assessment.get("_highlights") or {}
    actual = str(assessment.get("_actual_direction") or "")
    existing = {
        (
            str((fact.get("evidence") or {}).get("dimension") or ""),
            str((fact.get("evidence") or {}).get("segment") or ""),
        )
        for fact in facts
        if str(fact.get("id") or "").startswith("driver_")
    }
    added: list[dict[str, Any]] = []
    for key, role in (
        ("largest_increase", "actual" if actual == "up" else "opposing"),
        ("largest_decline", "actual" if actual == "down" else "opposing"),
    ):
        highlight = highlights.get(key)
        if not isinstance(highlight, dict):
            continue
        dimension = str(highlight.get("dimension") or highlight.get("column") or "")
        segment = str(highlight.get("segment") or "")
        if not segment or (dimension, segment) in existing:
            continue
        change = _coerce_float(highlight.get("change"))
        if change is None:
            continue
        direction_word = "increase" if change > 0 else "decline"
        label = (
            f"{segment} was the largest {direction_word} {dimension or 'segment'} "
            f"contributor ({change:+,.2f})"
        )
        added.append(
            {
                "id": f"premise_highlight_{key}",
                "label": label,
                "value": change,
                "unit": unit,
                "direction": "up" if change > 0 else "down",
                "evidence": {
                    "tool": "premise_highlight",
                    "metric": metric_name,
                    "premise_role": role,
                    "dimension": dimension,
                    "column": str(highlight.get("column") or dimension),
                    "segment": segment,
                    "change": change,
                    "current": highlight.get("current"),
                    "previous": highlight.get("previous"),
                    "explanatory_share_pct": highlight.get("explanatory_share_pct"),
                },
            }
        )
        existing.add((dimension, segment))
    return added


def _build_broad_based_headline(
    kpi_fact: dict[str, Any] | None,
    broad_fact: dict[str, Any],
    layer: SemanticLayer | None = None,
) -> str:
    ev = broad_fact.get("evidence") or {}
    mode = str(ev.get("headline_mode") or "")
    n_checked = int(
        ev.get("dimensions_checked_count")
        or len(ev.get("dimensions_checked") or [])
        or 0
    )
    if mode == "no_single_driver" or not ev.get("same_direction", True):
        return f"No single segment explains the change ({n_checked} dimensions checked)."

    if kpi_fact is not None:
        kev = kpi_fact.get("evidence") or {}
        metric_name = str(kev.get("metric") or "")
        metric_obj = layer.metric(metric_name) if layer is not None and metric_name else None
        metric_label = (
            metric_obj.label
            if metric_obj is not None and metric_obj.label
            else metric_name.replace("_", " ").title() or "Metric"
        )
        unit = str(kpi_fact.get("unit") or (metric_obj.unit if metric_obj else "")).strip()
        abs_chg = _coerce_float(kev.get("abs_change"))
        pct_chg = _coerce_float(kev.get("pct_change"))
        if abs_chg is not None and pct_chg is not None:
            verb = "fell" if abs_chg < 0 else "rose" if abs_chg > 0 else "moved"
            noun = "decline" if abs_chg < 0 else "increase" if abs_chg > 0 else "change"
            unit_suffix = f" {unit}" if unit else ""
            if mode == "broad_based_uniform":
                dim_label = str(ev.get("best_dimension_label") or "segment")
                return (
                    f"{metric_label} {verb} {abs(pct_chg):.1f}% ({abs_chg:+,.2f}{unit_suffix}) "
                    f"across all {n_checked} dimensions checked; every {dim_label} segment "
                    "moved in the same direction by similar proportions."
                )
            return (
                f"{metric_label} {verb} {abs(pct_chg):.1f}% ({abs_chg:+,.2f}{unit_suffix}) "
                f"across all {n_checked} dimensions checked; no segment stood out from "
                f"the overall {noun}."
            )
    return str(broad_fact.get("label") or "").strip()


def _build_headline(
    plan_meta: dict[str, Any],
    facts: list[dict[str, Any]],
    panels: list[Panel],
    layer: SemanticLayer | None = None,
) -> str:
    premise_fact = next(
        (
            f
            for f in facts
            if f.get("id") == "premise_check"
            and bool((f.get("evidence") or {}).get("premise_false"))
        ),
        None,
    )
    if premise_fact is not None:
        statement = str(premise_fact.get("label") or "").strip()
        if statement:
            return statement
    primary_metric = str(plan_meta.get("primary_metric") or "")
    kpi_fact = next(
        (f for f in facts if f.get("id") == f"kpi_{primary_metric}"),
        next((f for f in facts if str(f.get("id") or "").startswith("kpi_")), None),
    )
    broad_fact = next((f for f in facts if f.get("id") == "broad_based_change"), None)
    if broad_fact is not None:
        statement = _build_broad_based_headline(kpi_fact, broad_fact, layer)
        if statement:
            return statement
    driver_fact = next(
        (
            f
            for f in facts
            if str(f.get("id") or "").startswith("driver_")
            and not str(f.get("id") or "").startswith("driver_total_")
        ),
        None,
    )
    parts: list[str] = []
    if kpi_fact is not None:
        parts.append(str(kpi_fact.get("label") or "").rstrip("."))
    if driver_fact is not None:
        ev = driver_fact.get("evidence") or {}
        seg = ev.get("segment")
        dim_label = str(
            ev.get("dimension_label")
            or str(ev.get("dimension") or "segment").replace("_", " ")
        ).lower()
        if seg:
            direction = "negative" if float(driver_fact.get("value") or 0) < 0 else "positive"
            parts.append(f"{seg} was the largest {direction} {dim_label} driver")
    if parts:
        return "; ".join(parts) + "."
    for panel in panels:
        if panel.status == "ok" and panel.takeaway:
            return panel.takeaway
    return str(plan_meta.get("title") or "Dashboard summary.")


def assemble_dashboard(
    plan_meta: dict[str, Any],
    panel_results: list[dict[str, Any]],
    layer: SemanticLayer,
) -> tuple[DashboardSpec | None, str | None]:
    """Assemble and validate a DashboardSpec from parallel panel results.

    Returns ``(spec, error_message)``. If more than half of the panels failed,
    returns ``(None, error_message)``.
    """
    plan_id = plan_meta.get("plan_id")
    filtered = [
        p
        for p in panel_results
        if isinstance(p, dict)
        and (plan_id is None or p.get("plan_id") == plan_id)
    ]
    # Deduplicate by panel id (keeping last occurrence) and sort deterministically.
    by_id: dict[int, dict[str, Any]] = {}
    for item in filtered:
        by_id[int(item["id"])] = item
    ordered_raw = [by_id[pid] for pid in sorted(by_id)]

    if not ordered_raw:
        return None, "No dashboard panels were executed."

    active_raw = [p for p in ordered_raw if not p.get("omitted")]
    if not active_raw:
        return None, "No qualifying dashboard panels remained after filtering."

    failed_count = sum(1 for p in active_raw if p.get("status") == "failed")
    if failed_count * 2 > len(active_raw):
        errors = [
            f"panel {p['id']}: {p.get('error')}"
            for p in active_raw
            if p.get("status") == "failed"
        ]
        return None, (
            f"Dashboard failed: {failed_count} of {len(active_raw)} panels failed "
            f"({'; '.join(errors)})."
        )

    facts: list[dict[str, Any]] = []
    notes: list[str] = [str(n) for n in (plan_meta.get("notes") or []) if n]
    for raw in ordered_raw:
        facts.extend(raw.get("facts") or [])
        notes.extend(str(n) for n in (raw.get("notes") or []))

    recon_passed, recon_facts, recon_notes = reconcile_panels(active_raw, layer)
    facts.extend(recon_facts)
    notes.extend(recon_notes)

    premise = _dashboard_premise(plan_meta, facts, ordered_raw, layer)
    if premise is not None:
        facts.append(
            premise_check_fact(premise, str(plan_meta.get("primary_metric") or ""))
        )
        if premise.get("premise_false"):
            statement = str(premise.get("statement") or "").strip()
            if statement:
                notes.append(statement)
            metric_name = str(plan_meta.get("primary_metric") or "")
            facts.extend(
                _highlight_facts(
                    premise,
                    facts,
                    metric_name,
                    str(premise.get("unit") or ""),
                )
            )

    confidence, confidence_reasons = compute_confidence(
        active_raw, facts, reconciliation_passed=recon_passed
    )

    panels: list[Panel] = []
    for raw in active_raw:
        panel_type = str(raw["type"])
        panel_metrics = list(raw.get("metrics") or [])
        metric_obj = layer.metric(panel_metrics[0]) if panel_metrics else None
        panel_unit = str(raw.get("unit") or (metric_obj.unit if metric_obj else ""))
        raw_mode = str(raw.get("mode") or "")
        variant = (
            "volume_basket"
            if raw_mode == "volume_basket"
            else "fx"
            if raw_mode == "fx_waterfall"
            else raw.get("variant")
        )
        chart_kind = (
            "line"
            if panel_type == "line"
            else "bar"
            if panel_type == "bar"
            else "waterfall"
            if panel_type == "waterfall"
            else "table"
            if panel_type in {"table", "delta_table"}
            else "none"
        )
        columns = list(raw.get("columns") or [])
        boundary_info = raw.get("boundary")
        boundary_date = raw.get("boundary_date")
        comparison_block: ChartComparison | None = None
        if isinstance(boundary_info, dict) and boundary_date:
            comparison_block = ChartComparison(
                label=str(boundary_info.get("label") or "Comparison to current"),
                boundary_date=str(boundary_date),
            )
        elif raw.get("windows") and len(raw.get("windows") or []) >= 2:
            comp_win = raw["windows"][0]
            if isinstance(comp_win, dict) and comp_win.get("label"):
                comparison_block = ChartComparison(
                    label=str(comp_win["label"]),
                    boundary_date=str(boundary_date) if boundary_date else None,
                )
        if chart_kind == "line":
            chart_x = str(raw.get("by") or (columns[0] if columns else "time"))
            chart_y = [m for m in panel_metrics if m in columns] or (
                [columns[1]] if len(columns) > 1 else panel_metrics[:1]
            )
            chart_series = list(chart_y)
        elif chart_kind == "bar":
            chart_x = columns[0] if columns else raw.get("by")
            chart_y = (
                ["current", "previous"]
                if "current" in columns and "previous" in columns
                else ([m for m in panel_metrics if m in columns] or (columns[1:2] if len(columns) > 1 else []))
            )
            chart_series = list(chart_y)
        elif chart_kind == "waterfall":
            chart_x = "component" if "component" in columns else ("segment" if "segment" in columns else (columns[0] if columns else None))
            chart_y = (
                ["effect"]
                if "effect" in columns
                else (["change"] if "change" in columns else columns[1:2])
            )
            chart_series = list(chart_y)
        elif chart_kind == "table":
            chart_x = columns[0] if columns else None
            chart_y = [c for c in columns[1:] if c != "unit"]
            chart_series = []
        else:
            chart_x = None
            chart_y = []
            chart_series = []

        chart_spec = ChartSpec(
            kind=chart_kind,
            x=chart_x,
            y=chart_y,
            series=chart_series,
            comparison=comparison_block,
            unit=panel_unit,
        )
        panels.append(
            Panel(
                id=int(raw["id"]),
                type=panel_type,
                title=str(raw.get("title") or ""),
                takeaway=str(raw.get("takeaway") or ""),
                metrics=panel_metrics,
                by=raw.get("by"),
                unit=panel_unit,
                variant=variant,
                chart=chart_spec,
                columns=columns,
                rows=list(raw.get("rows") or []),
                display_rows=list(raw.get("display_rows") or []),
                sql=str(raw.get("sql") or ""),
                executed_sql=str(raw.get("executed_sql") or ""),
                status="failed" if raw.get("status") == "failed" else "ok",
                error=raw.get("error"),
                windows=list(raw.get("windows") or []),
                boundary_date=boundary_date,
                boundary=boundary_info,
            )
        )

    headline = _build_headline(plan_meta, facts, panels, layer)
    spec = DashboardSpec(
        title=str(plan_meta.get("title") or "Dashboard"),
        headline=headline,
        panels=panels,
        confidence=confidence,
        confidence_reasons=confidence_reasons,
        facts=facts,
        filters=list(plan_meta.get("filters") or []),
        notes=list(dict.fromkeys(notes)),
        insights=[],
        recommendations=[],
    )
    validate_spec_metrics(spec, layer)
    return spec, None
