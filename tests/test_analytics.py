"""Unit tests for the pure-code analytics toolkit (Step 6)."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from verity.analytics.anomalies import detect_anomalies, rolling_zscore
from verity.analytics.charts import choose_chart
from verity.analytics.distributions import (
    iqr_outliers,
    percentile_rank,
    summarize_distribution,
)
from verity.analytics.drivers import (
    driver_analysis,
    fx_decomposition,
    price_volume_mix,
    ratio_driver_analysis,
)
from verity.analytics.pareto import pareto_analysis
from verity.analytics.period import compare_series


def test_compare_series_prev_period_and_prev_year():
    df = pd.DataFrame(
        {
            "month": pd.date_range("2024-01-01", periods=14, freq="MS"),
            "trips": list(range(1, 15)),
        }
    )
    facts = compare_series(df, "month", "trips", grain="month")
    assert len(facts) == 13
    assert facts[0]["abs_change"] == 1
    assert facts[0]["pct_change"] == 100.0
    assert facts[0]["evidence"]["previous_period"] == "2024-01"

    year = compare_series(df, "month", "trips", grain="month", vs="prev_year")
    assert len(year) == 2
    assert year[0]["current"] == 13
    assert year[0]["previous"] == 1
    assert year[0]["pct_change"] == 1200.0


def test_compare_series_edge_cases():
    assert compare_series(pd.DataFrame(), "month", "trips") == []
    zero = pd.DataFrame(
        {"month": pd.to_datetime(["2025-01-01", "2025-02-01"]), "trips": [0, 5]}
    )
    facts = compare_series(zero, "month", "trips")
    assert facts[0]["pct_change"] is None
    single = pd.DataFrame({"month": ["2025-01-01"], "trips": [5]})
    assert compare_series(single, "month", "trips") == []
    with pytest.raises(ValueError):
        compare_series(zero, "month", "trips", vs="bad")
    with pytest.raises(ValueError):
        compare_series(zero, "month", "trips", grain="century")


def test_driver_analysis_sums_to_total_and_handles_new_disappeared():
    current = pd.DataFrame({"station": ["A", "B", "C"], "trips": [80, 20, 5]})
    previous = pd.DataFrame({"station": ["A", "B", "D"], "trips": [100, 10, 7]})
    result = driver_analysis(current, previous, "station", "trips")
    assert result["total_change"] == pytest.approx(-12)
    assert math.fsum(c["change"] for c in result["contributions"]) == pytest.approx(-12)
    by_segment = {c["segment"]: c for c in result["contributions"]}
    assert by_segment["C"]["is_new"] is True
    assert by_segment["D"]["is_disappeared"] is True
    assert by_segment["A"]["change"] == -20
    assert result["contributions"][0]["segment"] == "A"
    assert result["facts"][0]["id"].startswith("driver_")


def test_driver_analysis_empty_and_zero_previous():
    result = driver_analysis(pd.DataFrame(), pd.DataFrame(), "station", "trips")
    assert result["total_change"] == 0
    assert result["contributions"] == []
    current = pd.DataFrame({"station": ["A"], "trips": [10]})
    previous = pd.DataFrame({"station": ["A"], "trips": [0]})
    result = driver_analysis(current, previous, "station", "trips")
    assert result["total_change"] == 10
    assert result["contributions"][0]["change"] == 10


def test_ratio_price_volume_mix_decomposition_is_exact():
    current = pd.DataFrame(
        {"category": ["A", "B"], "price": [12.0, 6.0], "units": [5.0, 10.0]}
    )
    previous = pd.DataFrame(
        {"category": ["A", "B"], "price": [10.0, 5.0], "units": [4.0, 12.0]}
    )
    result = price_volume_mix(current, previous, "category", "price", "units")
    assert result["total_change"] == pytest.approx(120 - 100)
    assert math.fsum(c["change"] for c in result["contributions"]) == pytest.approx(20)
    assert math.fsum(c["price_effect"] for c in result["contributions"]) == pytest.approx(
        result["effects"]["price_effect"]
    )
    assert math.fsum(c["volume_effect"] for c in result["contributions"]) == pytest.approx(
        result["effects"]["volume_effect"]
    )

    ratio = driver_analysis(
        current.assign(revenue=[60.0, 60.0]),
        previous.assign(revenue=[40.0, 60.0]),
        "category",
        ("revenue", "units"),
    )
    assert math.fsum(c["change"] for c in ratio["contributions"]) == pytest.approx(
        ratio["total_change"]
    )


def test_fx_decomposition_exact_and_handles_new_segment():
    current = pd.DataFrame(
        {"currency": ["USD", "EUR"], "local": [100.0, 50.0], "fx": [0.75, 1.0]}
    )
    previous = pd.DataFrame(
        {"currency": ["USD"], "local": [100.0], "fx": [0.9]}
    )
    result = fx_decomposition(current, previous, "currency", "local", "fx")
    usd = next(c for c in result["contributions"] if c["segment"] == "USD")
    assert usd["local_effect"] == pytest.approx(0.0)
    assert usd["fx_effect"] == pytest.approx(-15.0)
    assert result["effects"]["local_effect"] + result["effects"]["fx_effect"] == pytest.approx(
        result["total_change"]
    )


def test_anomaly_detection_spike_dip_and_short_series():
    values = [100, 102, 98, 101, 99, 100, 101, 99, 100, 102, 98, 400]
    flagged = rolling_zscore(values, window=7, threshold=2.0)
    assert flagged and flagged[-1]["index"] == 11
    assert flagged[-1]["direction"] == "spike"
    frame = pd.DataFrame(
        {"day": pd.date_range("2025-01-01", periods=len(values)), "v": values}
    )
    points = detect_anomalies(frame, time_col="day", metric_col="v", window=7, threshold=2.0)
    assert points[-1]["time"] == pd.Timestamp("2025-01-12")
    robust = detect_anomalies(frame, time_col="day", metric_col="v", window=7, threshold=5, method="mad")
    assert robust and robust[-1]["method"] == "robust_zscore"
    assert rolling_zscore([]) == []
    assert rolling_zscore([1, 2]) == []
    assert detect_anomalies(pd.DataFrame()) == []


def test_distributions_and_percentile_rank():
    values = [1, 2, 2, 3, 4, 100]
    summary = summarize_distribution(values)
    assert summary["n"] == 6
    assert summary["mean"] == pytest.approx(112 / 6)
    assert summary["median"] == 2.5
    assert summary["low_sample"] is True
    assert summary["flags"] == ["n < 30"]
    assert summary["percentiles"]["p95"] >= 4
    assert 100 in summary["iqr_outliers"]
    assert percentile_rank(3, values) == pytest.approx(4 / 6 * 100)
    assert percentile_rank(3, []) is None
    empty = summarize_distribution([])
    assert empty["n"] == 0 and empty["mean"] is None
    assert iqr_outliers([1, 1, 1, 1]) == []
    assert summarize_distribution([1])["skew"] is None


def test_pareto_top_contributors_to_80_percent():
    df = pd.DataFrame({"city": ["A", "B", "C", "D"], "sales": [50, 30, 15, 5]})
    result = pareto_analysis(df, "city", "sales")
    assert [row["segment"] for row in result["contributors"]] == ["A", "B"]
    assert result["contributors"][-1]["cumulative_share_pct"] == pytest.approx(80)
    limited = pareto_analysis(df, "city", "sales", top_n=1)
    assert len(limited["contributors"]) == 1
    assert pareto_analysis(pd.DataFrame(), "city", "sales")["contributors"] == []


def test_choose_chart_rules_and_dataframe_and_rows_inputs():
    line = choose_chart(
        pd.DataFrame({"month": ["2025-01", "2025-02"], "trips": [7390, 7174]})
    )
    assert line and line["kind"] == "line" and line["mark"] == "line"
    assert line["encoding"]["x"]["type"] == "temporal"

    bar = choose_chart(
        ["user_type", "trips"],
        [{"user_type": "member", "trips": "1,000"}, {"user_type": "casual", "trips": "500"}],
    )
    assert bar and bar["kind"] == "bar"
    scatter = choose_chart(pd.DataFrame({"duration": [1, 2, 3], "trips": [4, 5, 6]}))
    assert scatter and scatter["kind"] == "scatter" and scatter["mark"] == "point"
    hist = choose_chart(pd.DataFrame({"duration": [1.0, 2.0, 2.5, 4.0]}))
    assert hist and hist["kind"] == "histogram"
    assert choose_chart(pd.DataFrame({"a": [1], "b": [2], "c": [3]})) is None
    assert choose_chart(pd.DataFrame({"label": ["a", "b"], "other": ["x", "y"]})) is None
    assert choose_chart(pd.DataFrame()) is None


def test_driver_single_row_new_disappeared_and_zero_previous_are_exact():
    single = driver_analysis(
        pd.DataFrame({"station": ["A"], "trips": [10]}),
        pd.DataFrame({"station": ["B"], "trips": [4]}),
        "station",
        "trips",
    )
    assert single["total_change"] == 6
    by_segment = {row["segment"]: row for row in single["contributions"]}
    assert by_segment["A"]["is_new"] is True
    assert by_segment["B"]["is_disappeared"] is True
    assert math.fsum(row["change"] for row in single["contributions"]) == 6


def test_ratio_driver_effects_are_exact_for_single_row_and_new_segment():
    current = pd.DataFrame({"category": ["A"], "revenue": [60.0], "units": [5.0]})
    previous = pd.DataFrame({"category": ["A"], "revenue": [0.0], "units": [5.0]})
    result = ratio_driver_analysis(current, previous, "category", "revenue", "units")
    assert result["total_change"] == pytest.approx(12.0)
    assert math.fsum(c["change"] for c in result["contributions"]) == pytest.approx(12.0)
    effects = result["effects"]
    assert (
        effects["rate_effect"] + effects["mix_effect"] + effects["interaction"]
    ) == pytest.approx(result["total_change"])
    assert effects["price_effect"] == pytest.approx(effects["rate_effect"])
    assert effects["volume_effect"] == pytest.approx(effects["mix_effect"])

    new = ratio_driver_analysis(
        pd.DataFrame(
            {"category": ["A", "B"], "revenue": [60.0, 10.0], "units": [5.0, 2.0]}
        ),
        pd.DataFrame({"category": ["A"], "revenue": [50.0], "units": [5.0]}),
        "category",
        "revenue",
        "units",
    )
    assert math.fsum(item["change"] for item in new["contributions"]) == pytest.approx(
        new["total_change"]
    )
    assert all(
        math.isclose(
            item["rate_effect"] + item["mix_effect"] + item["interaction"],
            item["change"],
            rel_tol=1e-8,
            abs_tol=1e-8,
        )
        for item in new["contributions"]
    )


def test_price_volume_mix_single_row_zero_previous_and_effects_exact():
    current = pd.DataFrame({"category": ["A"], "price": [12.0], "units": [5.0]})
    previous = pd.DataFrame({"category": ["A"], "price": [0.0], "units": [5.0]})
    result = price_volume_mix(current, previous, "category", "price", "units")
    assert result["total_change"] == pytest.approx(60.0)
    assert math.fsum(c["change"] for c in result["contributions"]) == pytest.approx(60.0)
    assert math.fsum(c["price_effect"] for c in result["contributions"]) == pytest.approx(
        result["effects"]["price_effect"]
    )
    assert sum(result["effects"].values()) == pytest.approx(result["total_change"])
    for contribution in result["contributions"]:
        assert (
            contribution["price_effect"]
            + contribution["volume_effect"]
            + contribution["mix_effect"]
        ) == pytest.approx(contribution["change"])

    appeared = price_volume_mix(
        pd.DataFrame({"category": ["A", "B"], "price": [10.0, 4.0], "units": [2.0, 3.0]}),
        pd.DataFrame({"category": ["A"], "price": [10.0], "units": [2.0]}),
        "category",
        "price",
        "units",
    )
    new_row = next(c for c in appeared["contributions"] if c["segment"] == "B")
    assert new_row["is_new"] is True
    assert new_row["price_effect"] == 0.0
    assert new_row["volume_effect"] == pytest.approx(12.0)


def test_fx_decomposition_single_disappeared_and_zero_previous_exact():
    current = pd.DataFrame({"currency": ["USD"], "local": [100.0], "fx": [0.75]})
    previous = pd.DataFrame({"currency": ["USD"], "local": [0.0], "fx": [0.0]})
    result = fx_decomposition(current, previous, "currency", "local", "fx")
    assert result["total_change"] == pytest.approx(75.0)
    assert result["effects"]["local_effect"] == pytest.approx(0.0)
    assert result["effects"]["fx_effect"] == pytest.approx(75.0)
    assert sum(result["effects"].values()) == pytest.approx(result["total_change"])

    disappeared = fx_decomposition(
        pd.DataFrame({"currency": ["USD"], "local": [100.0], "fx": [0.5]}),
        pd.DataFrame(
            {"currency": ["USD", "GBP"], "local": [100.0, 50.0], "fx": [0.5, 1.2]}
        ),
        "currency",
        "local",
        "fx",
    )
    gone = next(c for c in disappeared["contributions"] if c["segment"] == "GBP")
    assert gone["is_disappeared"] is True
    assert gone["local_effect"] == pytest.approx(-60.0)
    assert gone["fx_effect"] == 0.0
    assert math.fsum(c["local_effect"] for c in disappeared["contributions"]) == pytest.approx(
        disappeared["effects"]["local_effect"]
    )
    assert math.fsum(c["fx_effect"] for c in disappeared["contributions"]) == pytest.approx(
        disappeared["effects"]["fx_effect"]
    )
    assert gone["local_effect"] + gone["fx_effect"] == pytest.approx(gone["change"])
