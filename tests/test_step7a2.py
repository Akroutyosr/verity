"""Focused tests for Step 7a2 dashboard quality fixes."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from verity.dashboard import execution
from verity.dashboard.layout import assemble_dashboard, compute_confidence
from verity.dashboard.planner import (
    build_dashboard_plan,
    parse_dashboard_request,
    select_template,
)
from verity.resolve.constraints import extract_time_constraints, resolve_constraints
from verity.resolve.index import build_entity_index
from verity.semantic.loader import load_semantic_layer

ROOT = Path(__file__).resolve().parents[1]
BIKE_DB = str(ROOT / "data" / "demo.duckdb")
LUX_DB = str(ROOT / "data" / "luxury.duckdb")


@pytest.fixture(scope="module")
def layers():
    return {
        "bikeshare": load_semantic_layer(ROOT / "src/verity/semantic/datasets/bikeshare.yaml"),
        "luxury": load_semantic_layer(ROOT / "src/verity/semantic/datasets/luxury.yaml"),
    }


def _run_plan(plan: dict, layer, db_path: str):
    results = []
    for panel in plan["panels"]:
        res = execution.execute_single_panel(
            {
                **panel,
                "plan_id": plan["plan_id"],
                "panel_timeout_s": plan["panel_timeout_s"],
                "direction_preference": plan["direction_preference"],
            },
            layer,
            db_path=db_path,
        )
        assert res["status"] == "ok", res.get("error")
        results.append(res)
    spec, err = assemble_dashboard(
        {k: v for k, v in plan.items() if k != "panels"},
        results,
        layer,
    )
    assert err is None and spec is not None
    return spec, results


def test_luxury_dubai_excludes_filtered_and_hierarchy_dimensions_and_checks_panels(layers):
    luxury = layers["luxury"]
    idx = build_entity_index(luxury, LUX_DB)
    q = "Why did net revenue drop in Dubai in July-August 2025?"
    parsed = parse_dashboard_request(q, luxury, db_path=LUX_DB)
    assert parsed is not None
    _, constraints, _ = resolve_constraints(q, {"Dubai": "Dubai"}, luxury, idx, parsed=parsed, db_path=LUX_DB)
    plan = build_dashboard_plan(q, luxury, parsed, constraints)
    spec, _results = _run_plan(plan, luxury, LUX_DB)

    # Filtered dimension (city) and hierarchy ancestors (region/country/currency) excluded.
    waterfalls = [p for p in spec.panels if p.type == "waterfall"]
    broad_fact = next((f for f in spec.facts if f["id"] == "broad_based_change"), None)
    if broad_fact is not None:
        assert not [p for p in waterfalls if "FX vs local" not in p.title]
        assert "no segment stood out" in spec.headline.lower()
        assert "broad-based" in broad_fact["label"].lower()
    else:
        assert waterfalls
        for wf in waterfalls:
            assert wf.by not in {"city", "country", "region", "currency"}
            assert len(wf.rows) >= 2
        assert "Dubai" not in spec.headline.split("driver")[0] or "driver" not in spec.headline

    # Delta table matches title, columns, and ascending sort by change.
    dt = next(p for p in spec.panels if p.type == "delta_table")
    assert dt.columns == ["segment", "current", "previous", "change", "change_pct"]
    assert dt.by in dt.title.lower() or (dt.by or "").replace("_", " ") in dt.title.lower()
    changes = [float(r["change"]) for r in dt.rows]
    assert changes == sorted(changes)

    # Trend includes both windows, boundary, level-shift takeaway, Aug 20 flagged, < 6 anomalies.
    trend = next(p for p in spec.panels if p.type == "line")
    assert {w["role"] for w in trend.windows} == {"comparison", "current"}
    assert trend.boundary_date == "2025-07-01"
    assert trend.boundary and trend.boundary["date"] == "2025-07-01"
    assert "averaged" in trend.takeaway and "comparison period" in trend.takeaway and "current period" in trend.takeaway
    assert "min" not in trend.takeaway.lower() and "max" not in trend.takeaway.lower()
    flagged = [r for r in trend.rows if r.get("is_anomaly")]
    assert any(str(r.get("day", "")).startswith("2025-08-20") for r in flagged)
    assert len(flagged) < 6
    assert all(isinstance(r.get("is_anomaly"), bool) for r in trend.display_rows)

    # Volume vs basket effects sum exactly to total change.
    vb = next(p for p in spec.panels if p.type == "table" and "Volume vs basket" in p.title)
    by_comp = {r["component"]: float(r["effect"]) for r in vb.rows}
    effect_sum = by_comp["Volume effect"] + by_comp["Basket effect"] + by_comp["Interaction effect"]
    assert math.isclose(effect_sum, by_comp["Total change"], rel_tol=1e-6, abs_tol=1e-2)

    # FX panel omitted below 5% share, replaced with negligible fact.
    fx_panels = [p for p in spec.panels if "FX vs local" in p.title]
    if not fx_panels:
        fx_fact = next(f for f in spec.facts if f["id"] == "fx_negligible")
        assert "FX effect is negligible" in fx_fact["label"]
        assert "(+0.00 EUR)" in fx_fact["label"]


def test_confidence_not_high_when_reconciliation_is_trivial():
    raw_panels = [
        {
            "id": 1,
            "type": "kpi_row",
            "status": "ok",
            "has_comparison": True,
            "rows": [{"metric": "trips", "current": 100.0, "previous": 90.0}] * 30,
        },
        {
            "id": 2,
            "type": "bar",
            "status": "ok",
            "rows": [{"segment": "only_one", "current": 100.0}] * 30,
        },
    ]
    facts = [
        {
            "id": "reconciliation_ok_trips_city",
            "label": "Reconciliation passed (trivial: 1 segment).",
            "value": 0.0,
            "evidence": {"tool": "reconciliation", "substantive": False, "passed": True},
        }
    ]
    level, reasons = compute_confidence(raw_panels, facts, reconciliation_passed=True)
    assert level != "high"
    assert any("trivial" in r.lower() for r in reasons)


@pytest.mark.parametrize(
    ("dataset", "question", "expected_template", "expected_metric_present", "expect_default_period"),
    [
        ("bikeshare", "Show me a dashboard overview of trips in 2025.", "overview", True, False),
        ("bikeshare", "How are we doing?", "overview", True, True),
        ("bikeshare", "Show me how we are doing.", "overview", True, True),
        ("bikeshare", "Show me bike usage performance.", "overview", True, True),
        ("bikeshare", "What should we do about trips in 2025?", "diagnose", True, False),
        ("bikeshare", "Why did trips drop in May 5-18, 2025?", "diagnose", True, False),
        ("bikeshare", "Why did trips drop in Q2 2025?", "diagnose", True, False),
        ("bikeshare", "Monitor trips in April 2025.", "overview", True, False),
        ("bikeshare", "Compare trips by user type in 2024 vs 2025.", "compare", True, False),
        ("bikeshare", "Overview of trips in 2024.", "overview", True, False),
        ("luxury", "Show me a dashboard overview of net revenue in 2025.", "overview", True, False),
        ("luxury", "How are we doing?", "overview", True, True),
        ("luxury", "How is sales performance?", "overview", True, True),
        ("luxury", "What should we do about net revenue in Q3 2025?", "diagnose", True, False),
        ("luxury", "Why did net revenue drop in Dubai in July-August 2025?", "diagnose", True, False),
        ("luxury", "Compare net revenue by region in 2024 vs 2025.", "compare", True, False),
    ],
)
def test_parse_dashboard_request_phrasings(
    layers, dataset, question, expected_template, expected_metric_present, expect_default_period
):
    layer = layers[dataset]
    db_path = BIKE_DB if dataset == "bikeshare" else LUX_DB
    parsed = parse_dashboard_request(question, layer, db_path=db_path)
    assert select_template(question) == expected_template
    assert (parsed is not None) == expected_metric_present
    if parsed is not None:
        assert parsed["metrics"]
        constraints = extract_time_constraints(question, layer, parsed, db_path=db_path)
        plan = build_dashboard_plan(question, layer, parsed, constraints, db_path=db_path)
        assert not plan["needs_clarification"]
        if expect_default_period:
            assert any("No period given; using " in n for n in plan["notes"])
        else:
            assert not any("No period given; using " in n for n in plan["notes"])
