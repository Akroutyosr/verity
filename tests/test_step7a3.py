"""Tests for Step 7a3 proportional-baseline dispersion ranking and broad-based mode."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from verity.analytics.drivers import driver_dispersion
from verity.config import settings
from verity.dashboard import execution
from verity.dashboard.layout import assemble_dashboard
from verity.dashboard.planner import build_dashboard_plan, parse_dashboard_request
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
    return spec


def test_driver_dispersion_properties():
    # Exactly proportional change -> dispersion is 0.0 and same_direction is True.
    proportional = [
        {"segment": f"s{i}", "previous": 100.0 * (i + 1), "current": 50.0 * (i + 1), "change": -50.0 * (i + 1)}
        for i in range(5)
    ]
    res = driver_dispersion(proportional)
    assert math.isclose(res["dispersion"], 0.0, abs_tol=1e-12)
    assert res["same_direction"] is True
    assert res["min_pct_change"] == pytest.approx(-50.0)
    assert res["max_pct_change"] == pytest.approx(-50.0)

    # Scale-free: multiplying all amounts by 1000 yields the exact same score.
    scaled = [
        {k: (v * 1000.0 if isinstance(v, float) else v) for k, v in row.items()}
        for row in proportional
    ]
    assert driver_dispersion(scaled)["dispersion"] == pytest.approx(res["dispersion"])

    # Stability when total change is zero (Simpson's paradox: offsetting moves).
    offsetting = [
        {"segment": "a", "previous": 100.0, "current": 200.0, "change": 100.0},
        {"segment": "b", "previous": 100.0, "current": 0.0, "change": -100.0},
    ]
    off_res = driver_dispersion(offsetting)
    assert 0.45 <= off_res["dispersion"] < 1.0
    assert off_res["same_direction"] is False

    # A 3-segment dimension with mild noise must NOT beat a 12-segment dimension with an outlier.
    three_mild = [
        {"segment": "a", "previous": 100.0, "current": 52.0, "change": -48.0},
        {"segment": "b", "previous": 100.0, "current": 50.0, "change": -50.0},
        {"segment": "c", "previous": 100.0, "current": 48.0, "change": -52.0},
    ]
    twelve_outlier = [
        {"segment": "outlier", "previous": 100.0, "current": 0.0, "change": -100.0}
    ] + [
        {"segment": f"s{i}", "previous": 100.0, "current": 95.0, "change": -5.0}
        for i in range(11)
    ]
    d3 = driver_dispersion(three_mild)["dispersion"]
    d12 = driver_dispersion(twelve_outlier)["dispersion"]
    assert d3 < settings.dashboard_min_dispersion
    assert d12 > settings.dashboard_min_dispersion
    assert d12 > d3


def test_real_db_dispersion_bikeshare_and_luxury(layers):
    # 1. Bikeshare May 5-18, 2025 -> W 34 St & 8 Ave still ranks first.
    bs = layers["bikeshare"]
    q_bs = "Why did trips drop in May 5-18, 2025?"
    p_bs = parse_dashboard_request(q_bs, bs, db_path=BIKE_DB)
    assert p_bs is not None
    c_bs = extract_time_constraints(q_bs, bs, p_bs, db_path=BIKE_DB)
    pl_bs = build_dashboard_plan(q_bs, bs, p_bs, c_bs, db_path=BIKE_DB)
    spec_bs = _run_plan(pl_bs, bs, BIKE_DB)
    wf_bs = next(p for p in spec_bs.panels if p.type == "waterfall")
    assert wf_bs.rows[0]["segment"] == "W 34 St & 8 Ave"
    assert "W 34 St & 8 Ave" in spec_bs.headline

    # 2. Luxury unfiltered July-August 2025 -> Dubai is top negative city & Leather Goods declines.
    lx = layers["luxury"]
    q_un = "Why did net revenue drop in July-August 2025?"
    p_un = parse_dashboard_request(q_un, lx, db_path=LUX_DB)
    assert p_un is not None
    c_un = extract_time_constraints(q_un, lx, p_un, db_path=LUX_DB)
    pl_un = build_dashboard_plan(q_un, lx, p_un, c_un, db_path=LUX_DB)
    spec_un = _run_plan(pl_un, lx, LUX_DB)
    city_wf = next(p for p in spec_un.panels if p.type == "waterfall" and p.by == "city")
    neg_cities = [r for r in city_wf.rows if float(r["change"]) < 0]
    assert min(neg_cities, key=lambda r: float(r["change"]))["segment"] == "Dubai"
    assert "Leather Goods" in spec_un.headline or any(
        (f.get("evidence") or {}).get("segment") == "Leather Goods"
        and float(f.get("value") or 0) < 0
        for f in spec_un.facts
    )

    # 3. Luxury Dubai July-August 2025 -> broad-based mode (all qualified dims < threshold),
    # waterfalls omitted, delta_table kept, headline leads with scope & total change.
    idx = build_entity_index(lx, LUX_DB)
    q_db = "Why did net revenue drop in Dubai in July-August 2025?"
    p_db = parse_dashboard_request(q_db, lx, db_path=LUX_DB)
    assert p_db is not None
    _, c_db, _ = resolve_constraints(q_db, {"Dubai": "Dubai"}, lx, idx, parsed=p_db, db_path=LUX_DB)
    pl_db = build_dashboard_plan(q_db, lx, p_db, c_db, db_path=LUX_DB)
    assert pl_db["previous_window"]["label"] == "May-June 2025"
    spec_db = _run_plan(pl_db, lx, LUX_DB)
    broad_fact = next(f for f in spec_db.facts if f["id"] == "broad_based_change")
    ev = broad_fact["evidence"]
    assert ev["best_dispersion"] < settings.dashboard_min_dispersion
    assert all(d["dispersion"] < settings.dashboard_min_dispersion for d in ev["dimensions_checked"])
    assert "dimensions checked" in spec_db.headline.lower()
    assert "no segment stood out" in spec_db.headline.lower()
    assert "broad-based" in broad_fact["label"].lower()
    assert "driver" not in spec_db.headline.lower()
    assert spec_db.confidence == "medium"
    assert "No single segment explains the change." in spec_db.confidence_reasons
    assert any("exceeds normal trend variation" in r for r in spec_db.confidence_reasons)
    assert any(p.type == "delta_table" for p in spec_db.panels)
    assert not [p for p in spec_db.panels if p.type == "waterfall" and "FX vs local" not in p.title]
    assert any("broad-based" in n.lower() for n in spec_db.notes)
    # Waterfall takeaways on non-broad-based dashboards include unit and clean dimension labels.
    assert any("trips" in p.takeaway.lower() for p in spec_bs.panels if p.type == "waterfall")


def test_broad_based_wording_branches_and_window_labels():
    from datetime import date

    from verity.dashboard.execution import _broad_based_fact_text
    from verity.dashboard.layout import _build_broad_based_headline
    from verity.dashboard.planner import format_window_label

    # Branch 1: uniform (spread <= 15 pp) and same direction
    s1, m1, u1, _ = _broad_based_fact_text(
        dim_label="city",
        change_word="decline",
        total_change=-100.0,
        min_pct=-55.0,
        max_pct=-45.0,
        same_dir=True,
        n_checked=4,
        uniform_spread_pct=15.0,
    )
    assert m1 == "broad_based_uniform" and u1 is True
    assert "similar proportions (-55.0% to -45.0%)" in s1

    # Branch 2: non-uniform (spread > 15 pp) but all same direction
    s2, m2, u2, _ = _broad_based_fact_text(
        dim_label="home country",
        change_word="decline",
        total_change=-100.0,
        min_pct=-74.9,
        max_pct=-35.7,
        same_dir=True,
        n_checked=7,
        uniform_spread_pct=15.0,
    )
    assert m2 == "broad_based_same_dir" and u2 is False
    assert "every home country segment declined (from -74.9% to -35.7%)" in s2
    assert "similar proportions" not in s2

    # Branch 3: mixed directions -> NO broad-based wording
    s3, m3, u3, _ = _broad_based_fact_text(
        dim_label="channel",
        change_word="change",
        total_change=5.0,
        min_pct=-10.0,
        max_pct=12.0,
        same_dir=False,
        n_checked=5,
        uniform_spread_pct=15.0,
    )
    assert m3 == "no_single_driver" and u3 is False
    assert s3 == "No single segment explains the change (5 dimensions checked)."
    assert "broad-based" not in s3.lower()
    assert _build_broad_based_headline(
        None,
        {
            "label": s3,
            "evidence": {"headline_mode": m3, "same_direction": False, "dimensions_checked_count": 5},
        },
    ) == s3

    # Window labels
    assert format_window_label(date(2025, 5, 1), date(2025, 7, 1)) == "May-June 2025"
    assert format_window_label(date(2024, 1, 1), date(2024, 2, 1)) == "January 2024"
    assert format_window_label(date(2024, 1, 1), date(2025, 1, 1)) == "2024"
    assert format_window_label(date(2025, 4, 21), date(2025, 5, 5)) == "2025-04-21 to 2025-05-04"


def test_dispersion_calibration_meets_error_bounds():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "calibrate_dispersion", ROOT / "scripts" / "calibrate_dispersion.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    result = mod.run_calibration(seed=42, trials_per_k=300)
    row = next(
        r for r in result["rows"] if abs(r["threshold"] - settings.dashboard_min_dispersion) < 1e-9
    )
    assert row["false_driver_rate"] < 0.10
    assert row["false_broad_based_rate"] < 0.10
