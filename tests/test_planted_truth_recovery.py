"""Step 6b planted-truth recovery tests for all eight reported truths."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from verity.analytics.anomalies import detect_anomalies
from verity.analytics.drivers import driver_analysis, fx_decomposition, price_volume_mix
from verity.analytics.period import compare_series
from verity.db.connection import connect_readonly, execute_readonly


def _query(db_path: Path, sql: str) -> pd.DataFrame:
    con = connect_readonly(str(db_path))
    try:
        return pd.DataFrame(execute_readonly(con, sql))
    finally:
        con.close()


def _truths(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _next_day(value: str) -> str:
    return (date.fromisoformat(value) + timedelta(days=1)).isoformat()


def test_bikeshare_holiday_casual_spike_is_recovered_by_anomaly_detector(demo_paths):
    db_path, truths_path = demo_paths
    truth = _truths(truths_path)["holiday_casual_spike"]
    daily = _query(
        db_path,
        f"""
        SELECT CAST(t.started_at AS DATE) AS day, COUNT(*) AS casual
        FROM trips t
        JOIN stations s ON t.start_station_id = s.station_id
        WHERE s.neighborhood = '{truth["neighborhood"]}'
          AND t.user_type = 'casual'
          AND t.started_at >= DATE '{truth["start_date"]}' - INTERVAL 10 DAY
          AND t.started_at < DATE '{truth["end_date"]}' + INTERVAL 8 DAY
        GROUP BY 1
        ORDER BY 1
        """,
    )
    flagged = detect_anomalies(daily, time_col="day", metric_col="casual", window=7, threshold=1.5)
    start = pd.Timestamp(truth["start_date"]).date()
    end = pd.Timestamp(truth["end_date"]).date()
    spikes = [
        point
        for point in flagged
        if start <= point["time"] <= end and point["direction"] == "spike"
    ]
    assert spikes, "expected a casual-rider spike in the holiday window"
    ranked = sorted(
        [point for point in flagged if point["direction"] == "spike"],
        key=lambda point: -float(point["score"]),
    )
    top = ranked[0]
    assert top["time"] == start
    assert top["score"] > 1.5
    assert top in spikes


def test_luxury_dubai_revenue_drop_is_recovered_as_top_negative_city(luxury_paths):
    db_path, truths_path = luxury_paths
    truth = _truths(truths_path)["city_revenue_drop"]
    current = _query(
        db_path,
        f"""
        SELECT b.city, SUM(t.net_amount * t.fx_to_eur) AS net_revenue_eur
        FROM transactions t
        JOIN boutiques b ON t.boutique_id = b.boutique_id
        WHERE t.sold_at >= '{truth["start_date"]}' AND t.sold_at < '{_next_day(truth["end_date"])}'
        GROUP BY 1
        """,
    )
    previous = _query(
        db_path,
        f"""
        SELECT b.city, SUM(t.net_amount * t.fx_to_eur) AS net_revenue_eur
        FROM transactions t
        JOIN boutiques b ON t.boutique_id = b.boutique_id
        WHERE t.sold_at >= '{truth["prior_start_date"]}' AND t.sold_at < '{_next_day(truth["prior_end_date"])}'
        GROUP BY 1
        """,
    )
    result = driver_analysis(current, previous, "city", "net_revenue_eur")
    dubai = next(item for item in result["contributions"] if item["segment"] == truth["city"])
    negative = [item for item in result["contributions"] if item["change"] < 0]
    rank = next(
        index for index, item in enumerate(result["contributions"], start=1)
        if item["segment"] == truth["city"]
    )
    assert dubai["current"] == pytest.approx(truth["net_revenue_eur_during"])
    assert dubai["previous"] == pytest.approx(truth["net_revenue_eur_prior"])
    assert negative[0]["segment"] == truth["city"]
    assert rank <= 3
    assert dubai["explanatory_share_pct"] > 0


def test_luxury_leather_goods_price_and_volume_are_recovered_by_price_volume_mix(
    luxury_paths,
):
    db_path, truths_path = luxury_paths
    truth = _truths(truths_path)["category_price_volume"]
    pre = truth["pre_period"]
    post = truth["post_period"]
    current = _query(
        db_path,
        f"""
        SELECT p.category,
               SUM(t.net_amount * t.fx_to_eur) / NULLIF(SUM(t.quantity), 0) AS price,
               SUM(t.quantity) AS units
        FROM transactions t
        JOIN products p ON t.sku = p.sku
        WHERE p.category = '{truth["category"]}'
          AND t.sold_at >= '{post["start_date"]}' AND t.sold_at < '{_next_day(post["end_date"])}'
        GROUP BY 1
        """,
    )
    previous = _query(
        db_path,
        f"""
        SELECT p.category,
               SUM(t.net_amount * t.fx_to_eur) / NULLIF(SUM(t.quantity), 0) AS price,
               SUM(t.quantity) AS units
        FROM transactions t
        JOIN products p ON t.sku = p.sku
        WHERE p.category = '{truth["category"]}'
          AND t.sold_at >= '{pre["start_date"]}' AND t.sold_at < '{_next_day(pre["end_date"])}'
        GROUP BY 1
        """,
    )
    result = price_volume_mix(current, previous, "category", "price", "units")
    row = result["contributions"][0]
    assert row["current_volume"] == pytest.approx(truth["units_post"])
    assert row["previous_volume"] == pytest.approx(truth["units_pre"])
    price_change = (row["current_price"] / row["previous_price"] - 1) * 100
    volume_change = (row["current_volume"] / row["previous_volume"] - 1) * 100
    assert price_change == pytest.approx(truth["price_change_pct"], abs=0.1)
    assert volume_change == pytest.approx(truth["volume_change_pct"], abs=0.1)
    assert result["effects"]["price_effect"] > 0
    assert result["effects"]["volume_effect"] < 0
    assert sum(result["effects"].values()) == pytest.approx(result["total_change"])


def test_luxury_fx_swing_is_recovered_by_fx_decomposition(luxury_paths):
    db_path, truths_path = luxury_paths
    truth = _truths(truths_path)["fx_swing"]
    prior_month = truth["prior_month"]
    latest_month = truth["latest_month"]
    sql_template = """
        SELECT t.currency,
               SUM(t.net_amount) AS local,
               SUM(t.net_amount * t.fx_to_eur) AS eur,
               SUM(t.net_amount * t.fx_to_eur) / NULLIF(SUM(t.net_amount), 0) AS fx
        FROM transactions t
        WHERE t.currency = '{currency}'
          AND t.sold_at >= '{start}' AND t.sold_at < '{end}'
        GROUP BY 1
    """

    def month_query(month: str) -> str:
        start = f"{month}-01"
        year, month_num = (int(part) for part in month.split("-"))
        end = f"{year + 1}-01-01" if month_num == 12 else f"{year}-{month_num + 1:02d}-01"
        return sql_template.format(currency=truth["currency"], start=start, end=end)

    current = _query(db_path, month_query(latest_month))
    previous = _query(db_path, month_query(prior_month))
    result = fx_decomposition(current, previous, "currency", "local", "fx")
    row = result["contributions"][0]
    assert row["previous_fx"] == pytest.approx(truth["fx_before"])
    assert row["current_fx"] == pytest.approx(truth["fx_after"])
    assert result["effects"]["fx_effect"] < 0
    assert result["effects"]["local_effect"] > 0
    assert abs(result["effects"]["fx_effect"]) > abs(result["effects"]["local_effect"])
    assert row["current_local"] == pytest.approx(truth["local_net_sales_latest"])
    assert row["previous_local"] == pytest.approx(truth["local_net_sales_prior"])


def test_luxury_flagship_closure_is_recovered_as_top_boutique_driver(luxury_paths):
    db_path, truths_path = luxury_paths
    truth = _truths(truths_path)["flagship_closure"]
    current = _query(
        db_path,
        f"""
        SELECT b.name AS boutique, COUNT(*) AS transactions
        FROM transactions t
        JOIN boutiques b ON t.boutique_id = b.boutique_id
        WHERE t.sold_at >= '{truth["start_date"]}' AND t.sold_at < '{_next_day(truth["end_date"])}'
        GROUP BY 1
        """,
    )
    previous = _query(
        db_path,
        f"""
        SELECT b.name AS boutique, COUNT(*) AS transactions
        FROM transactions t
        JOIN boutiques b ON t.boutique_id = b.boutique_id
        WHERE t.sold_at >= '{truth["prior_start_date"]}' AND t.sold_at < '{_next_day(truth["prior_end_date"])}'
        GROUP BY 1
        """,
    )
    result = driver_analysis(current, previous, "boutique", "transactions")
    top = result["contributions"][0]
    assert top["segment"] == truth["boutique_name"]
    assert top["current"] == truth["transactions_during"]
    assert top["previous"] == truth["transactions_prior"]
    assert top["change"] == truth["transactions_during"] - truth["transactions_prior"]


def test_luxury_holiday_spike_is_recovered_as_top_month_over_month_change(luxury_paths):
    db_path, truths_path = luxury_paths
    truth = _truths(truths_path)["holiday_spike"]
    monthly = _query(
        db_path,
        """
        SELECT strftime(sold_at, '%Y-%m') AS month,
               SUM(net_amount * fx_to_eur) AS net_revenue_eur
        FROM transactions
        WHERE sold_at >= '2025-01-01' AND sold_at < '2026-01-01'
        GROUP BY 1
        ORDER BY 1
        """,
    )
    facts = compare_series(monthly, "month", "net_revenue_eur", grain="month")
    expected_month = truth["holiday_month"]
    fact = next(item for item in facts if item["period"] == expected_month)
    ranked = sorted(facts, key=lambda item: -float(item["pct_change"] or 0.0))
    assert ranked[0]["period"] == expected_month
    assert fact["current"] == pytest.approx(truth["net_revenue_eur_holiday"])
    assert fact["previous"] == pytest.approx(truth["net_revenue_eur_prior"])
    assert fact["pct_change"] == pytest.approx(truth["observed_spike_pct"], abs=0.1)
