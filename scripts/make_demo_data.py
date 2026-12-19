"""Generate the synthetic bike-share demo database and planted truths.

Deterministic (fixed seed), reproducible, and matching the schema in
src/verity/semantic/datasets/bikeshare.yaml.
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "demo.duckdb"
DEFAULT_TRUTHS = ROOT / "data" / "planted_truths.json"

START_DATE = date(2024, 1, 1)
END_DATE = date(2025, 12, 31)
BASE_DAILY_TRIPS = 480.0

# Messy, unique station names grouped into 8 neighborhoods.
STATIONS_BY_NEIGHBORHOOD: dict[str, list[str]] = {
    "Midtown": [
        "W 34 St & 8 Ave",
        "West 34th Street / Eighth Avenue",
        "5 Ave & E 42 St",
        "Fifth Ave & 42nd St",
        "Grand Central - 42 St",
        "Grand Central Station (42nd)",
        "Times Sq-42 St",
        "W 42 St & Broadway",
    ],
    "Downtown": [
        "Wall St & Broad St",
        "Wall Street / Broad Street",
        "Fulton St & Broadway",
        "Fulton Street & Broadway",
        "Chambers St & W Broadway",
        "City Hall Pk / Centre St",
        "WTC Cortlandt St",
        "Cortlandt St & Church St",
    ],
    "East Village": [
        "E 14 St & 1 Ave",
        "East 14th Street & First Ave",
        "St Marks Pl & 2 Ave",
        "St. Marks Place / 2nd Avenue",
        "E 9 St & Ave A",
        "Avenue A & E 9th St",
        "W 4 St & 7 Ave",
        "E 7 St & 3 Ave",
    ],
    "West Side": [
        "Spring St & Broadway",
        "Spring Street & Broadway",
        "Prince St & Mercer St",
        "Houston St & Varick St",
        "W Broadway & Grand St",
        "Broadway & Grand Street",
        "Canal St & 6 Ave",
        "Canal Street / 6th Ave",
    ],
    "Upper West Side": [
        "W 72 St & Broadway",
        "West 72nd Street & Broadway",
        "W 79 St & Amsterdam Ave",
        "Amsterdam Ave & W 79th St",
        "Columbus Ave & W 86 St",
        "Central Park W & W 96 St",
        "W 96 St & Broadway",
        "Broadway & W 100th St",
    ],
    "Harlem": [
        "W 125 St & Lenox Ave",
        "125th St / Malcolm X Blvd",
        "W 135 St & Adam Clayton Powell Jr Blvd",
        "St Nicholas Ave & W 145 St",
        "Frederick Douglass Blvd & W 116 St",
        "W 116 St & 7 Ave",
        "Marcus Garvey Park",
    ],
    "Williamsburg": [
        "Bedford Ave & N 7 St",
        "Bedford Avenue & N 7th St",
        "Grand St & Havemeyer St",
        "Metropolitan Ave & Berry St",
        "N 6 St & Kent Ave",
        "Kent Ave & N 6th Street",
        "Driggs Ave & N 9 St",
    ],
    "Brooklyn Heights": [
        "Court St & Montague St",
        "Montague Street & Court St",
        "Clark St & Henry St",
        "Henry St & Pierpont St",
        "Cadman Plaza W & Tillary St",
        "Columbia Heights & Cranberry St",
    ],
}

NEIGHBORHOOD_POPULARITY: dict[str, float] = {
    "Midtown": 1.4,
    "Downtown": 1.3,
    "East Village": 1.1,
    "West Side": 1.1,
    "Upper West Side": 1.0,
    "Harlem": 0.8,
    "Williamsburg": 1.0,
    "Brooklyn Heights": 0.85,
}

# Planted truths (also used by the golden question set).
DROP_STATION_ID = "s001"
DROP_START = date(2025, 5, 5)
DROP_END = date(2025, 5, 18)
DROP_FACTOR = 0.5

HOLIDAY_NEIGHBORHOOD = "Williamsburg"
HOLIDAY_START = date(2025, 8, 30)  # Saturday
HOLIDAY_END = date(2025, 9, 1)  # Labor Day
HOLIDAY_CASUAL_PROB = 0.80
HOLIDAY_VOLUME_MULT = 1.8

RAINY_START = date(2024, 11, 11)
RAINY_END = date(2024, 11, 17)
RAINY_PRECIP_MM = [22.0, 38.5, 16.2, 29.0, 12.5, 24.0, 9.5]
DRY_COMPARE_START = date(2024, 11, 4)
DRY_COMPARE_END = date(2024, 11, 10)

WEEKDAY_HOUR_WEIGHTS = [
    0.5, 0.3, 0.2, 0.15, 0.2, 0.5, 1.5, 4.0, 6.5, 3.5, 1.8, 1.5,
    1.6, 1.5, 1.5, 2.0, 3.5, 6.0, 6.5, 4.0, 2.5, 1.8, 1.2, 0.8,
]
WEEKEND_HOUR_WEIGHTS = [
    0.6, 0.4, 0.2, 0.1, 0.1, 0.2, 0.5, 0.9, 1.3, 1.8, 2.5, 3.2,
    3.8, 4.0, 4.0, 3.8, 3.2, 2.8, 2.2, 1.7, 1.3, 1.0, 0.8, 0.6,
]


def _date_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def _norm_weights(weights: list[float]) -> np.ndarray:
    arr = np.asarray(weights, dtype=float)
    return arr / arr.sum()


def build_stations(rng: np.random.Generator) -> list[dict]:
    pairs: list[tuple[str, str]] = []
    for hood, names in STATIONS_BY_NEIGHBORHOOD.items():
        for name in names:
            pairs.append((hood, name))

    capacities = rng.integers(15, 41, size=len(pairs))
    stations = []
    for i, ((hood, name), cap) in enumerate(zip(pairs, capacities), start=1):
        station = {
            "station_id": f"s{i:03d}",
            "station_name": name,
            "neighborhood": hood,
            "capacity": int(cap),
        }
        # Keep the planted station busy enough for a stable 50% drop signal.
        if station["station_id"] == DROP_STATION_ID:
            station["capacity"] = max(station["capacity"], 32)
        stations.append(station)
    return stations


def build_weather(rng: np.random.Generator) -> list[dict]:
    rainy_map = {
        RAINY_START + timedelta(days=i): mm for i, mm in enumerate(RAINY_PRECIP_MM)
    }
    weather = []
    for day in _date_range(START_DATE, END_DATE):
        doy = day.timetuple().tm_yday
        mean_temp = 14.0 + 12.0 * math.cos(2.0 * math.pi * (doy - 200) / 365.25)
        temp_c = round(float(mean_temp + rng.normal(0.0, 3.5)), 1)

        if DRY_COMPARE_START <= day <= DRY_COMPARE_END:
            precip_mm = 0.0
        elif day in rainy_map:
            precip_mm = rainy_map[day]
        elif rng.random() < 0.28:
            precip_mm = min(65.0, round(float(rng.gamma(1.5, 5.0)) + 0.2, 1))
        else:
            precip_mm = 0.0

        weather.append({"date": day, "precip_mm": precip_mm, "temp_c": temp_c})
    return weather


def build_trips(
    rng: np.random.Generator, stations: list[dict], weather: list[dict]
) -> pd.DataFrame:
    station_ids = np.array([s["station_id"] for s in stations])
    hoods = np.array([s["neighborhood"] for s in stations])
    base_weights = np.array(
        [
            s["capacity"] * NEIGHBORHOOD_POPULARITY[s["neighborhood"]]
            for s in stations
        ],
        dtype=float,
    )
    drop_idx = int(np.where(station_ids == DROP_STATION_ID)[0][0])
    holiday_mask = hoods == HOLIDAY_NEIGHBORHOOD

    weekday_probs = _norm_weights(WEEKDAY_HOUR_WEIGHTS)
    weekend_probs = _norm_weights(WEEKEND_HOUR_WEIGHTS)
    weather_by_date = {w["date"]: w for w in weather}

    chunks: list[pd.DataFrame] = []
    for day in _date_range(START_DATE, END_DATE):
        day_weather = weather_by_date[day]
        doy = day.timetuple().tm_yday
        seasonal = 1.0 + 0.45 * math.cos(2.0 * math.pi * (doy - 200) / 365.25)
        is_weekend = day.weekday() >= 5
        weekend_factor = 0.85 if is_weekend else 1.0
        rain_factor = max(0.15, math.exp(-0.05 * day_weather["precip_mm"]))
        expected = BASE_DAILY_TRIPS * seasonal * weekend_factor * rain_factor
        n = int(rng.poisson(expected))
        if n == 0:
            continue

        start_weights = base_weights.copy()
        if DROP_START <= day <= DROP_END:
            start_weights[drop_idx] *= DROP_FACTOR
        if HOLIDAY_START <= day <= HOLIDAY_END:
            start_weights[holiday_mask] *= HOLIDAY_VOLUME_MULT
        start_weights /= start_weights.sum()

        end_weights = base_weights / base_weights.sum()

        start_idx = rng.choice(len(stations), size=n, p=start_weights)
        end_idx = rng.choice(len(stations), size=n, p=end_weights)
        same = end_idx == start_idx
        if same.any():
            k = int(same.sum())
            replacement = rng.integers(0, len(stations) - 1, size=k)
            end_idx[same] = replacement + (replacement >= start_idx[same])

        hour_probs = weekend_probs if is_weekend else weekday_probs
        hours = rng.choice(24, size=n, p=hour_probs)
        minutes = rng.integers(0, 60, size=n)
        seconds = rng.integers(0, 60, size=n)
        started_at = (
            pd.Timestamp(day)
            + pd.to_timedelta(hours, unit="h")
            + pd.to_timedelta(minutes, unit="m")
            + pd.to_timedelta(seconds, unit="s")
        )

        casual_prob = np.full(n, 0.36 if is_weekend else 0.24, dtype=float)
        if HOLIDAY_START <= day <= HOLIDAY_END:
            in_holiday_neighborhood = holiday_mask[start_idx]
            casual_prob[in_holiday_neighborhood] = HOLIDAY_CASUAL_PROB
        casual_mask = rng.random(n) < casual_prob

        durations = np.where(
            casual_mask,
            rng.lognormal(math.log(14.0), 0.75, size=n),
            rng.lognormal(math.log(9.0), 0.55, size=n),
        )
        durations = np.minimum(durations, 180.0)
        false_start = rng.random(n) < 0.02
        if false_start.any():
            durations[false_start] = rng.uniform(
                0.2, 0.95, size=int(false_start.sum())
            )
        durations = np.round(durations, 2)

        chunks.append(
            pd.DataFrame(
                {
                    "started_at": started_at.to_numpy(),
                    "duration_min": durations,
                    "start_station_id": station_ids[start_idx],
                    "end_station_id": station_ids[end_idx],
                    "user_type": np.where(casual_mask, "casual", "member"),
                }
            )
        )

    trips = pd.concat(chunks, ignore_index=True)
    trips.insert(0, "trip_id", [f"T{i:07d}" for i in range(1, len(trips) + 1)])
    return trips[
        [
            "trip_id",
            "started_at",
            "duration_min",
            "start_station_id",
            "end_station_id",
            "user_type",
        ]
    ]


def write_database(
    db_path: Path, stations: list[dict], trips: pd.DataFrame, weather: list[dict]
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE stations (
                station_id VARCHAR PRIMARY KEY,
                station_name VARCHAR NOT NULL,
                neighborhood VARCHAR NOT NULL,
                capacity INTEGER NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE trips (
                trip_id VARCHAR PRIMARY KEY,
                started_at TIMESTAMP NOT NULL,
                duration_min DOUBLE NOT NULL,
                start_station_id VARCHAR NOT NULL,
                end_station_id VARCHAR NOT NULL,
                user_type VARCHAR NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE weather_daily (
                date DATE PRIMARY KEY,
                precip_mm DOUBLE NOT NULL,
                temp_c DOUBLE NOT NULL
            )
            """
        )
        con.executemany(
            "INSERT INTO stations VALUES (?, ?, ?, ?)",
            [
                (s["station_id"], s["station_name"], s["neighborhood"], s["capacity"])
                for s in stations
            ],
        )
        con.register("trips_df", trips)
        con.execute(
            """
            INSERT INTO trips
            SELECT trip_id, started_at, duration_min, start_station_id,
                   end_station_id, user_type
            FROM trips_df
            """
        )
        con.unregister("trips_df")
        con.executemany(
            "INSERT INTO weather_daily VALUES (?, ?, ?)",
            [(w["date"], w["precip_mm"], w["temp_c"]) for w in weather],
        )
    finally:
        con.close()


def compute_planted_truths(db_path: Path, n_trips: int, n_weather_days: int) -> dict:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        drop_row = con.execute(
            """
            SELECT
                COUNT(*) FILTER (
                    WHERE started_at >= DATE '2025-05-05'
                      AND started_at < DATE '2025-05-19'
                ) AS during_window,
                COUNT(*) FILTER (
                    WHERE started_at >= DATE '2025-04-21'
                      AND started_at < DATE '2025-05-05'
                ) AS prior_window
            FROM trips t
            JOIN stations s ON t.start_station_id = s.station_id
            WHERE s.station_id = ?
            """,
            [DROP_STATION_ID],
        ).fetchone()
        drop_station = con.execute(
            "SELECT station_name, neighborhood FROM stations WHERE station_id = ?",
            [DROP_STATION_ID],
        ).fetchone()
        trips_during = int(drop_row[0])
        trips_before = int(drop_row[1])
        observed_drop_pct = (
            round((trips_before - trips_during) * 100.0 / trips_before, 1)
            if trips_before
            else None
        )

        holiday_row = con.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE user_type = 'casual') AS casual_trips,
                COUNT(*) AS total_trips
            FROM trips t
            JOIN stations s ON t.start_station_id = s.station_id
            WHERE s.neighborhood = ?
              AND t.started_at >= DATE '2025-08-30'
              AND t.started_at < DATE '2025-09-02'
            """,
            [HOLIDAY_NEIGHBORHOOD],
        ).fetchone()
        casual_trips, total_holiday_trips = int(holiday_row[0]), int(holiday_row[1])
        spike_casual_share = (
            round(casual_trips / total_holiday_trips, 3)
            if total_holiday_trips
            else None
        )

        baseline_row = con.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE user_type = 'casual') AS casual_trips,
                COUNT(*) AS total_trips
            FROM trips t
            JOIN stations s ON t.start_station_id = s.station_id
            WHERE s.neighborhood = ?
              AND t.started_at >= DATE '2025-06-01'
              AND t.started_at < DATE '2025-08-25'
              AND EXTRACT(isodow FROM t.started_at) IN (6, 7)
            """,
            [HOLIDAY_NEIGHBORHOOD],
        ).fetchone()
        baseline_casual_trips = int(baseline_row[0])
        baseline_total_trips = int(baseline_row[1])
        baseline_casual_share = (
            round(baseline_casual_trips / baseline_total_trips, 3)
            if baseline_total_trips
            else None
        )

        precip_avg, precip_total = con.execute(
            """
            SELECT AVG(precip_mm), SUM(precip_mm)
            FROM weather_daily
            WHERE date BETWEEN DATE '2024-11-11' AND DATE '2024-11-17'
            """
        ).fetchone()
        rainy_trips = int(
            con.execute(
                """
                SELECT COUNT(*) FROM trips
                WHERE CAST(started_at AS DATE)
                      BETWEEN DATE '2024-11-11' AND DATE '2024-11-17'
                """
            ).fetchone()[0]
        )
        baseline_trips = int(
            con.execute(
                """
                SELECT COUNT(*) FROM trips
                WHERE CAST(started_at AS DATE)
                      BETWEEN DATE '2024-11-04' AND DATE '2024-11-10'
                """
            ).fetchone()[0]
        )
        rainy_avg_per_day = round(rainy_trips / 7.0, 1)
        baseline_avg_per_day = round(baseline_trips / 7.0, 1)
        dip_pct = (
            round((baseline_avg_per_day - rainy_avg_per_day) * 100.0 / baseline_avg_per_day, 1)
            if baseline_avg_per_day
            else None
        )
    finally:
        con.close()

    drop_name, drop_hood = str(drop_station[0]), str(drop_station[1])
    return {
        "seed": SEED,
        "date_range": {
            "start": START_DATE.isoformat(),
            "end": END_DATE.isoformat(),
        },
        "n_stations": 60,
        "n_trips": int(n_trips),
        "n_weather_days": int(n_weather_days),
        "station_drop": {
            "station_id": DROP_STATION_ID,
            "station_name": drop_name,
            "neighborhood": drop_hood,
            "start_date": DROP_START.isoformat(),
            "end_date": DROP_END.isoformat(),
            "window_days": 14,
            "target_drop_pct": 50.0,
            "trips_during_window": trips_during,
            "trips_prior_14_days": trips_before,
            "observed_drop_pct": observed_drop_pct,
            "description": (
                f"Trips starting at {drop_name} ({DROP_STATION_ID}) were reduced "
                f"by ~50% during {DROP_START.isoformat()}..{DROP_END.isoformat()}."
            ),
        },
        "holiday_casual_spike": {
            "neighborhood": HOLIDAY_NEIGHBORHOOD,
            "holiday": "Labor Day weekend 2025",
            "start_date": HOLIDAY_START.isoformat(),
            "end_date": HOLIDAY_END.isoformat(),
            "casual_trips_in_window": casual_trips,
            "total_trips_in_window": total_holiday_trips,
            "casual_share_in_window": spike_casual_share,
            "baseline_summer_weekend_casual_share": baseline_casual_share,
            "description": (
                f"Casual riders spiked in {HOLIDAY_NEIGHBORHOOD} over "
                f"{HOLIDAY_START.isoformat()}..{HOLIDAY_END.isoformat()}."
            ),
        },
        "rainy_week_dip": {
            "start_date": RAINY_START.isoformat(),
            "end_date": RAINY_END.isoformat(),
            "total_precip_mm": round(float(precip_total), 1),
            "avg_precip_mm": round(float(precip_avg), 1),
            "trips_in_week": rainy_trips,
            "avg_trips_per_day": rainy_avg_per_day,
            "prior_week_dry_avg_trips_per_day": baseline_avg_per_day,
            "observed_dip_pct": dip_pct,
            "description": (
                f"Very rainy week {RAINY_START.isoformat()}..{RAINY_END.isoformat()} "
                f"caused a citywide ridership dip of ~{dip_pct}%."
            ),
        },
    }


def generate(db_path: Path = DEFAULT_DB, truths_path: Path = DEFAULT_TRUTHS) -> dict:
    rng = np.random.default_rng(SEED)
    stations = build_stations(rng)
    weather = build_weather(rng)
    trips = build_trips(rng, stations, weather)
    write_database(db_path, stations, trips, weather)
    truths = compute_planted_truths(db_path, len(trips), len(weather))
    truths_path.parent.mkdir(parents=True, exist_ok=True)
    truths_path.write_text(json.dumps(truths, indent=2) + "\n", encoding="utf-8")
    return truths


if __name__ == "__main__":
    result = generate()
    print(
        f"Wrote {DEFAULT_DB} ({result['n_trips']} trips, {result['n_stations']} stations) "
        f"and {DEFAULT_TRUTHS}"
    )
