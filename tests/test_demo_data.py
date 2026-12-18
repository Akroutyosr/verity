import json

import duckdb

from verity.semantic.loader import load_semantic_layer

LAYER_PATH = "src/verity/semantic/datasets/bikeshare.yaml"


def test_demo_database_matches_semantic_layer(demo_paths):
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert tables == {"stations", "trips", "weather_daily"}
        for table in layer.tables:
            actual = {
                r[1]
                for r in con.execute(f"PRAGMA table_info('{table.name}')").fetchall()
            }
            assert actual == {c.name for c in table.columns}
    finally:
        con.close()


def test_demo_stations_and_trips_shape(demo_paths):
    db_path, _ = demo_paths
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        n_stations = con.execute("SELECT COUNT(*) FROM stations").fetchone()[0]
        assert n_stations == 60
        neighborhoods = con.execute(
            "SELECT COUNT(DISTINCT neighborhood) FROM stations"
        ).fetchone()[0]
        assert neighborhoods == 8
        min_cap, max_cap = con.execute(
            "SELECT MIN(capacity), MAX(capacity) FROM stations"
        ).fetchone()
        assert min_cap >= 15 and max_cap <= 40

        messy_count = con.execute(
            """
            SELECT COUNT(*) FROM stations
            WHERE station_name LIKE '%&%' OR station_name LIKE '%/%'
               OR station_name LIKE '%Street%' OR station_name LIKE '%Avenue%'
            """
        ).fetchone()[0]
        assert messy_count >= 20

        n_trips = con.execute("SELECT COUNT(*) FROM trips").fetchone()[0]
        assert 280_000 <= n_trips <= 320_000

        min_ts, max_ts = con.execute(
            "SELECT MIN(started_at), MAX(started_at) FROM trips"
        ).fetchone()
        assert str(min_ts).startswith("2024-01-01")
        assert str(max_ts).startswith("2025-12-31")

        user_types = {
            r[0] for r in con.execute("SELECT DISTINCT user_type FROM trips").fetchall()
        }
        assert user_types == {"member", "casual"}

        false_starts = con.execute(
            "SELECT COUNT(*) FROM trips WHERE duration_min < 1"
        ).fetchone()[0]
        assert false_starts > 1000

        max_duration = con.execute("SELECT MAX(duration_min) FROM trips").fetchone()[0]
        assert max_duration > 90

        hour_counts = dict(
            con.execute(
                """
                SELECT EXTRACT(hour FROM started_at) AS h, COUNT(*) AS n
                FROM trips
                WHERE EXTRACT(isodow FROM started_at) BETWEEN 1 AND 5
                GROUP BY 1
                """
            ).fetchall()
        )
        assert hour_counts[8] > hour_counts[3] * 3
        assert max(hour_counts, key=hour_counts.get) in {8, 17, 18}

        summer = con.execute(
            """
            SELECT COUNT(*) * 1.0 / COUNT(DISTINCT CAST(started_at AS DATE))
            FROM trips
            WHERE started_at >= '2024-06-01' AND started_at < '2024-09-01'
            """
        ).fetchone()[0]
        winter = con.execute(
            """
            SELECT COUNT(*) * 1.0 / COUNT(DISTINCT CAST(started_at AS DATE))
            FROM trips
            WHERE started_at >= '2024-01-01' AND started_at < '2024-03-01'
            """
        ).fetchone()[0]
        assert summer > winter * 1.5
    finally:
        con.close()


def test_demo_weather_and_rain_correlation(demo_paths):
    db_path, _ = demo_paths
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        n_days, min_d, max_d = con.execute(
            "SELECT COUNT(*), MIN(date), MAX(date) FROM weather_daily"
        ).fetchone()
        assert n_days == 731
        assert str(min_d) == "2024-01-01"
        assert str(max_d) == "2025-12-31"
        bad = con.execute(
            """
            SELECT COUNT(*) FROM weather_daily
            WHERE precip_mm < 0 OR temp_c < -20 OR temp_c > 45
            """
        ).fetchone()[0]
        assert bad == 0

        daily = con.execute(
            """
            WITH d AS (
              SELECT CAST(started_at AS DATE) AS day, COUNT(*) AS n
              FROM trips GROUP BY 1
            )
            SELECT w.precip_mm, d.n
            FROM weather_daily w
            JOIN d ON w.date = d.day
            """
        ).fetchall()
        dry = [n for precip, n in daily if precip == 0]
        wet = [n for precip, n in daily if precip > 5]
        assert len(dry) > 50 and len(wet) > 10
        assert sum(dry) / len(dry) > sum(wet) / len(wet) * 1.4
    finally:
        con.close()


def test_planted_truths_exist_and_match_data(demo_paths):
    db_path, truths_path = demo_paths
    truths = json.loads(truths_path.read_text(encoding="utf-8"))
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        assert truths["n_trips"] == con.execute("SELECT COUNT(*) FROM trips").fetchone()[0]
        assert truths["n_stations"] == 60
        assert truths["n_weather_days"] == 731

        drop = truths["station_drop"]
        assert drop["station_id"] == "s001"
        assert drop["observed_drop_pct"] >= 35
        assert drop["trips_during_window"] < drop["trips_prior_14_days"]
        station_name = con.execute(
            "SELECT station_name FROM stations WHERE station_id = 's001'"
        ).fetchone()[0]
        assert station_name == drop["station_name"]

        holiday = truths["holiday_casual_spike"]
        assert holiday["neighborhood"] == "Williamsburg"
        assert holiday["casual_share_in_window"] > 0.7
        assert holiday["casual_share_in_window"] > holiday["baseline_summer_weekend_casual_share"] + 0.3

        rainy = truths["rainy_week_dip"]
        assert rainy["total_precip_mm"] > 100
        assert rainy["observed_dip_pct"] > 30
        assert rainy["avg_trips_per_day"] < rainy["prior_week_dry_avg_trips_per_day"] * 0.6
    finally:
        con.close()
