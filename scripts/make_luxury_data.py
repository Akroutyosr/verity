"""Generate the synthetic luxury dataset and planted truths.

Deterministic (fixed seed), reproducible, and matching the schema in
src/verity/semantic/datasets/luxury.yaml. Every maison and brand is fictional.
"""
from __future__ import annotations

import json
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SEED = 5204
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "luxury.duckdb"
DEFAULT_TRUTHS = ROOT / "data" / "planted_truths_luxury.json"

START_DATE = date(2023, 1, 1)
END_DATE = date(2025, 12, 31)
BASE_DAILY_TRANSACTIONS = 340.0
N_CLIENTS = 65000

MAISONS = [
    ("m001", "Maison Vénus", "Lumen Maison Group", 1.25),
    ("m002", "Maison Lumière", "Lumen Maison Group", 1.15),
    ("m003", "Maison Étoile", "Aurelia Group", 1.10),
    ("m004", "Casa Sirena", "Aurelia Group", 1.05),
    ("m005", "Atelier Boréal", "Independent", 0.95),
    ("m006", "Maison Kiyomi", "Kiyomi Collective", 1.05),
    ("m007", "Sartoria Alba", "Independent", 0.90),
    ("m008", "Maison Néra", "Aurelia Group", 1.00),
]

CATEGORIES = [
    # name, base list price, demand share
    ("Leather Goods", 1850.0, 0.17),
    ("Watches", 6200.0, 0.08),
    ("Jewelry", 2450.0, 0.12),
    ("Ready-to-Wear", 2150.0, 0.18),
    ("Fragrance", 185.0, 0.26),
    ("Accessories", 640.0, 0.19),
]

CITIES = [
    # city, country, region, currency, city popularity
    ("Paris", "France", "Europe", "EUR", 1.20),
    ("Milan", "Italy", "Europe", "EUR", 1.05),
    ("Rome", "Italy", "Europe", "EUR", 0.95),
    ("London", "United Kingdom", "Europe", "GBP", 1.15),
    ("New York", "United States", "North America", "USD", 1.25),
    ("Beverly Hills", "United States", "North America", "USD", 1.00),
    ("Dubai", "United Arab Emirates", "Middle East", "AED", 1.00),
    ("Tokyo", "Japan", "Asia", "JPY", 1.10),
    ("Hong Kong", "Hong Kong", "Asia", "HKD", 1.00),
    ("Singapore", "Singapore", "Asia", "SGD", 0.95),
    ("Seoul", "South Korea", "Asia", "KRW", 0.95),
    ("Shanghai", "China", "Asia", "CNY", 1.00),
]

BOUTIQUE_NAMES = {
    "Paris": [
        "Paris - Champs-Élysées",
        "Paris - Place Vendôme",
        "Paris - Saint-Germain",
        "Paris - Le Marais",
    ],
    "Milan": [
        "Milan - Via della Spiga",
        "Milan - Galleria",
        "Milan - Brera",
        "Milan - Navigli",
    ],
    "Rome": [
        "Rome - Via Condotti",
        "Rome - Spanish Steps",
        "Rome - Via Veneto",
        "Rome - Trastevere",
    ],
    "London": [
        "London - New Bond Street",
        "London - Mayfair",
        "London - Sloane Street",
        "London - Chelsea",
    ],
    "New York": [
        "New York - Fifth Avenue",
        "New York - Madison Avenue",
        "New York - SoHo",
        "New York - Upper East Side",
    ],
    "Beverly Hills": [
        "Beverly Hills - Rodeo Drive",
        "Beverly Hills - Wilshire",
        "Beverly Hills - Canon Drive",
        "Beverly Hills - Melrose",
    ],
    "Dubai": [
        "Dubai - Downtown",
        "Dubai - Al Wasl",
        "Dubai - Marina",
        "Dubai - Palm",
    ],
    "Tokyo": [
        "Tokyo - Ginza",
        "Tokyo - Omotesando",
        "Tokyo - Roppongi",
        "Tokyo - Nihonbashi",
    ],
    "Hong Kong": [
        "Hong Kong - Central",
        "Hong Kong - Kowloon",
        "Hong Kong - Admiralty",
        "Hong Kong - Repulse Bay",
    ],
    "Singapore": [
        "Singapore - Orchard Road",
        "Singapore - Marina Bay",
        "Singapore - Raffles",
        "Singapore - Sentosa",
    ],
    "Seoul": [
        "Seoul - Cheongdam",
        "Seoul - Gangnam",
        "Seoul - Myeongdong",
        "Seoul - Samcheong",
    ],
    "Shanghai": [
        "Shanghai - Nanjing Road",
        "Shanghai - Bund",
        "Shanghai - Xintiandi",
        "Shanghai - Jing'an",
    ],
}

FX_RATES = {
    "EUR": 1.0,
    "GBP": 1.17,
    "USD": 0.92,
    "AED": 0.25,
    "JPY": 0.0062,
    "HKD": 0.118,
    "SGD": 0.69,
    "KRW": 0.00069,
    "CNY": 0.128,
}

LUNAR_NEW_YEAR = [date(2023, 1, 22), date(2024, 2, 10), date(2025, 1, 29)]

CITY_DROP_START = date(2025, 7, 1)
CITY_DROP_END = date(2025, 8, 31)
CITY_DROP_FACTOR = 0.40

LEATHER_PRICE_START = date(2025, 7, 1)
LEATHER_PRICE_MULT = 1.25
LEATHER_VOLUME_FACTOR = 0.60

FLAGSHIP_CLOSURE_START = date(2025, 5, 1)
FLAGSHIP_CLOSURE_END = date(2025, 6, 30)
FLAGSHIP_CLOSURE_FACTOR = 0.15

FX_SHIFT_START = date(2025, 9, 1)
USD_FX_AFTER_SHIFT = 0.74
US_SEPTEMBER_BOOST_START = date(2025, 9, 1)
US_SEPTEMBER_BOOST_END = date(2025, 9, 30)
US_SEPTEMBER_BOOST_FACTOR = 1.30

HOLIDAY_START = date(2025, 12, 1)
HOLIDAY_PRIOR_START = date(2025, 11, 1)

FIRST_NAMES = [
    "Élodie", "Julien", "Sofia", "Luca", "Amélie", "Hiroshi", "Aiko", "Noor",
    "Mateo", "Chloé", "Freya", "Dimitri", "Inès", "Rafael", "Mei", "Sora",
    "Léa", "Théo", "Zara", "Omar", "Giulia", "Lars", "Nadia", "Kofi",
    "Elena", "Ravi", "Yuna", "Hugo", "Camille", "Tariq", "Isabelle", "Lorenzo",
    "Anika", "Karim", "Mireille", "Daichi", "Selina", "Étienne", "Valentina",
    "Jae-won",
]
LAST_NAMES = [
    "Laurent", "Marchand", "Conti", "Bianchi", "Rousseau", "Tanaka", "Sato",
    "Al-Mansoori", "García", "Dubois", "Andersen", "Petrov", "Moreau", "Silva",
    "Chen", "Kim", "Lefèvre", "Bernard", "Haddad", "Rossi", "Nilsson", "Diallo",
    "Kowalski", "Patel", "Park", "Ferrand", "Castillo", "Rahman", "Beaumont",
    "Varga", "Nakamura", "Suzuki", "Mercier", "Lombardi", "Bouchard", "Fischer",
    "Alvarez", "Jensen", "Okafor", "Novák",
]
HOME_COUNTRIES = [
    "France", "Italy", "United Kingdom", "United States", "United Arab Emirates",
    "Japan", "Hong Kong", "Singapore", "South Korea", "China", "Germany",
    "Brazil", "Switzerland",
]
HOME_WEIGHTS = [0.12, 0.08, 0.10, 0.16, 0.07, 0.08, 0.06, 0.05, 0.05, 0.08, 0.06, 0.05, 0.04]
TIERS = ["VIP", "Established", "New"]
TIER_WEIGHTS = [0.08, 0.27, 0.65]

HOUR_WEIGHTS = np.array(
    [
        0.2, 0.1, 0.05, 0.03, 0.03, 0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 3.5,
        4.0, 4.2, 4.2, 4.0, 3.8, 3.6, 3.2, 2.8, 2.2, 1.6, 1.0, 0.5,
    ],
    dtype=float,
)
HOUR_WEIGHTS /= HOUR_WEIGHTS.sum()


def _date_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def _ascii_slug(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return ascii_text.casefold().replace(" ", ".").replace("-", "")


def build_maisons() -> list[dict]:
    return [
        {
            "maison_id": maison_id,
            "name": name,
            "business_group": group,
        }
        for maison_id, name, group, _ in MAISONS
    ]


def build_boutiques() -> list[dict]:
    boutiques: list[dict] = []
    index = 0
    channels = ["Flagship", "Retail", "Retail", "Outlet"]
    channel_weights = [1.6, 1.15, 1.0, 0.65]
    for city, country, region, currency, _ in CITIES:
        for name, channel, factor in zip(
            BOUTIQUE_NAMES[city], channels, channel_weights, strict=True
        ):
            index += 1
            boutiques.append(
                {
                    "boutique_id": f"b{index:03d}",
                    "name": name,
                    "city": city,
                    "country": country,
                    "region": region,
                    "channel": channel,
                    "currency": currency,
                    "weight_factor": factor,
                }
            )
    return boutiques


def build_products() -> tuple[list[dict], np.ndarray]:
    products: list[dict] = []
    weights: list[float] = []
    sku_index = 0
    for cat_index, (category, price, demand) in enumerate(CATEGORIES):
        for maison_index, (maison_id, _name, _group, popularity) in enumerate(MAISONS):
            for version in range(3):
                sku_index += 1
                price_factor = 0.92 + 0.06 * version + 0.03 * (maison_index % 4)
                products.append(
                    {
                        "sku": f"SKU{sku_index:04d}",
                        "maison_id": maison_id,
                        "category": category,
                        "list_price": round(price * price_factor, 2),
                        "category_index": cat_index,
                    }
                )
                weights.append(demand * popularity / 3.0)
    return products, np.asarray(weights, dtype=float)


def build_clients(rng: np.random.Generator) -> list[dict]:
    tiers = rng.choice(TIERS, size=N_CLIENTS, p=TIER_WEIGHTS)
    countries = rng.choice(HOME_COUNTRIES, size=N_CLIENTS, p=HOME_WEIGHTS)
    first_idx = rng.integers(0, len(FIRST_NAMES), size=N_CLIENTS)
    last_idx = rng.integers(0, len(LAST_NAMES), size=N_CLIENTS)
    clients: list[dict] = []
    for i in range(N_CLIENTS):
        first = FIRST_NAMES[int(first_idx[i])]
        last = LAST_NAMES[int(last_idx[i])]
        full_name = f"{first} {last}"
        email = f"{_ascii_slug(first)}.{_ascii_slug(last)}{i}@example.test"
        clients.append(
            {
                "client_id": f"c{i + 1:06d}",
                "tier": str(tiers[i]),
                "home_country": str(countries[i]),
                "full_name": full_name,
                "email": email,
            }
        )
    return clients


def generate_transactions(
    rng: np.random.Generator,
    boutiques: list[dict],
    products: list[dict],
    product_weights: np.ndarray,
) -> pd.DataFrame:
    boutique_ids = np.asarray([b["boutique_id"] for b in boutiques])
    boutique_cities = np.asarray([b["city"] for b in boutiques])
    boutique_regions = np.asarray([b["region"] for b in boutiques])
    boutique_channels = np.asarray([b["channel"] for b in boutiques])
    boutique_currencies = np.asarray([b["currency"] for b in boutiques])
    base_weights = np.asarray(
        [
            next(c[4] for c in CITIES if c[0] == b["city"]) * b["weight_factor"]
            for b in boutiques
        ],
        dtype=float,
    )
    base_fx = np.asarray([FX_RATES[c] for c in boutique_currencies], dtype=float)

    sku_ids = np.asarray([p["sku"] for p in products])
    sku_prices = np.asarray([p["list_price"] for p in products], dtype=float)
    sku_categories = np.asarray([p["category"] for p in products])

    client_ids = np.asarray([f"c{i:06d}" for i in range(1, N_CLIENTS + 1)])

    columns: dict[str, list[np.ndarray]] = {
        "boutique_idx": [],
        "client_idx": [],
        "product_idx": [],
        "quantity": [],
        "gross_amount": [],
        "discount": [],
        "net_amount": [],
        "returned": [],
        "hours": [],
        "minutes": [],
        "seconds": [],
        "fx_to_eur": [],
        "currency": [],
    }

    leather_mask = sku_categories == "Leather Goods"
    asia_mask = boutique_regions == "Asia"
    dubai_mask = boutique_cities == "Dubai"
    us_mask = boutique_regions == "North America"
    flagship_idx = int(np.where(boutique_ids == "b001")[0][0])

    for day in _date_range(START_DATE, END_DATE):
        trend = 1.0 + 0.03 * (day.year - START_DATE.year)
        if day.month == 12 and day.year == 2025:
            holiday = 2.15 if 15 <= day.day <= 24 else 1.45
        elif day.month == 12:
            holiday = 1.80 if 15 <= day.day <= 24 else 1.30
        else:
            holiday = 1.0
        expected = BASE_DAILY_TRANSACTIONS * trend * holiday
        n = int(rng.poisson(expected))
        if n == 0:
            continue

        boutique_weights = base_weights.copy()
        lny = any(abs((day - lny_day).days) <= 10 for lny_day in LUNAR_NEW_YEAR)
        if lny:
            boutique_weights[asia_mask] *= 1.55
        if CITY_DROP_START <= day <= CITY_DROP_END:
            boutique_weights[dubai_mask] *= CITY_DROP_FACTOR
        if FLAGSHIP_CLOSURE_START <= day <= FLAGSHIP_CLOSURE_END:
            boutique_weights[flagship_idx] *= FLAGSHIP_CLOSURE_FACTOR
        if US_SEPTEMBER_BOOST_START <= day <= US_SEPTEMBER_BOOST_END:
            boutique_weights[us_mask] *= US_SEPTEMBER_BOOST_FACTOR
        boutique_weights /= boutique_weights.sum()
        boutique_idx = rng.choice(len(boutiques), size=n, p=boutique_weights)

        product_probs = product_weights.copy()
        if day >= LEATHER_PRICE_START:
            product_probs[leather_mask] *= LEATHER_VOLUME_FACTOR
        product_probs /= product_probs.sum()
        product_idx = rng.choice(len(products), size=n, p=product_probs)

        quantity = rng.choice([1, 2, 3, 4], size=n, p=[0.77, 0.17, 0.05, 0.01])
        price = sku_prices[product_idx].copy()
        if day >= LEATHER_PRICE_START:
            price[leather_mask[product_idx]] *= LEATHER_PRICE_MULT
        price_noise = np.clip(1.0 + rng.normal(0.0, 0.025, size=n), 0.85, 1.20)
        gross = np.round(quantity * price * price_noise, 2)

        channel_add = np.where(boutique_channels[boutique_idx] == "Outlet", 0.12, 0.0)
        discount = np.round(
            np.clip(rng.beta(1.2, 6.5, size=n) + channel_add, 0.0, 0.45), 3
        )
        net = np.round(gross * (1.0 - discount), 2)

        currencies = boutique_currencies[boutique_idx]
        fx = base_fx[boutique_idx].copy()
        if day >= FX_SHIFT_START:
            fx = np.where(currencies == "USD", USD_FX_AFTER_SHIFT, fx)
        returned = rng.random(n) < np.where(
            boutique_channels[boutique_idx] == "Outlet", 0.09, 0.05
        )

        hours = rng.choice(24, size=n, p=HOUR_WEIGHTS)
        minutes = rng.integers(0, 60, size=n)
        seconds = rng.integers(0, 60, size=n)
        client_idx = rng.integers(0, N_CLIENTS, size=n)

        columns["boutique_idx"].append(boutique_idx.astype(int))
        columns["client_idx"].append(client_idx.astype(int))
        columns["product_idx"].append(product_idx.astype(int))
        columns["quantity"].append(quantity.astype(int))
        columns["gross_amount"].append(gross)
        columns["discount"].append(discount)
        columns["net_amount"].append(net)
        columns["returned"].append(returned)
        columns["hours"].append(hours.astype(int))
        columns["minutes"].append(minutes.astype(int))
        columns["seconds"].append(seconds.astype(int))
        columns["fx_to_eur"].append(fx.astype(float))
        columns["currency"].append(currencies)
        columns.setdefault("day_dates", []).append(np.full(n, day, dtype=object))

    def concat(name: str) -> np.ndarray:
        return np.concatenate(columns[name])

    boutique_idx = concat("boutique_idx")
    product_idx = concat("product_idx")
    client_idx = concat("client_idx")
    hours = concat("hours")
    minutes = concat("minutes")
    seconds = concat("seconds")
    day_dates = concat("day_dates")
    n_total = len(boutique_idx)

    sold_at = pd.to_datetime(day_dates) + pd.to_timedelta(
        pd.Series(hours, dtype="int64"), unit="h"
    )
    sold_at += pd.to_timedelta(pd.Series(minutes, dtype="int64"), unit="m")
    sold_at += pd.to_timedelta(pd.Series(seconds, dtype="int64"), unit="s")

    return pd.DataFrame(
        {
            "txn_id": [f"TX{i:08d}" for i in range(1, n_total + 1)],
            "boutique_id": boutique_ids[boutique_idx],
            "client_id": client_ids[client_idx],
            "sku": sku_ids[product_idx],
            "quantity": concat("quantity"),
            "gross_amount": concat("gross_amount"),
            "discount": concat("discount"),
            "net_amount": concat("net_amount"),
            "currency": concat("currency"),
            "fx_to_eur": concat("fx_to_eur"),
            "sold_at": sold_at.to_numpy(),
            "returned": concat("returned").astype(bool),
        }
    )


def write_database(
    db_path: Path,
    boutiques: list[dict],
    products: list[dict],
    clients: list[dict],
    transactions: pd.DataFrame,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    maisons = build_maisons()
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE maisons (
                maison_id VARCHAR PRIMARY KEY,
                name VARCHAR NOT NULL,
                business_group VARCHAR NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE boutiques (
                boutique_id VARCHAR PRIMARY KEY,
                name VARCHAR NOT NULL,
                city VARCHAR NOT NULL,
                country VARCHAR NOT NULL,
                region VARCHAR NOT NULL,
                channel VARCHAR NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE products (
                sku VARCHAR PRIMARY KEY,
                maison_id VARCHAR NOT NULL,
                category VARCHAR NOT NULL,
                list_price DOUBLE NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE clients (
                client_id VARCHAR PRIMARY KEY,
                tier VARCHAR NOT NULL,
                home_country VARCHAR NOT NULL,
                full_name VARCHAR NOT NULL,
                email VARCHAR NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE transactions (
                txn_id VARCHAR PRIMARY KEY,
                boutique_id VARCHAR NOT NULL,
                client_id VARCHAR NOT NULL,
                sku VARCHAR NOT NULL,
                quantity INTEGER NOT NULL,
                gross_amount DOUBLE NOT NULL,
                discount DOUBLE NOT NULL,
                net_amount DOUBLE NOT NULL,
                currency VARCHAR NOT NULL,
                fx_to_eur DOUBLE NOT NULL,
                sold_at TIMESTAMP NOT NULL,
                returned BOOLEAN NOT NULL
            )
            """
        )
        con.executemany(
            "INSERT INTO maisons VALUES (?, ?, ?)",
            [(m["maison_id"], m["name"], m["business_group"]) for m in maisons],
        )
        con.executemany(
            "INSERT INTO boutiques VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    b["boutique_id"],
                    b["name"],
                    b["city"],
                    b["country"],
                    b["region"],
                    b["channel"],
                )
                for b in boutiques
            ],
        )
        con.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?)",
            [
                (p["sku"], p["maison_id"], p["category"], p["list_price"])
                for p in products
            ],
        )
        con.register("clients_df", pd.DataFrame(clients))
        con.execute(
            """
            INSERT INTO clients
            SELECT client_id, tier, home_country, full_name, email FROM clients_df
            """
        )
        con.unregister("clients_df")
        con.register("transactions_df", transactions)
        con.execute(
            """
            INSERT INTO transactions
            SELECT txn_id, boutique_id, client_id, sku, quantity, gross_amount,
                   discount, net_amount, currency, fx_to_eur, sold_at, returned
            FROM transactions_df
            """
        )
        con.unregister("transactions_df")
    finally:
        con.close()


def _pct_change(prior: float, latest: float) -> float | None:
    if not prior:
        return None
    return round((latest - prior) * 100.0 / prior, 1)


def compute_planted_truths(db_path: Path) -> dict:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        n_transactions, n_boutiques, n_clients, n_products = con.execute(
            """
            SELECT
              (SELECT COUNT(*) FROM transactions),
              (SELECT COUNT(*) FROM boutiques),
              (SELECT COUNT(*) FROM clients),
              (SELECT COUNT(*) FROM products)
            """
        ).fetchone()

        city_prior, city_during = con.execute(
            """
            WITH r AS (
              SELECT
                SUM(t.net_amount * t.fx_to_eur) FILTER (
                  WHERE t.sold_at >= DATE '2025-05-01' AND t.sold_at < DATE '2025-07-01'
                ) AS prior,
                SUM(t.net_amount * t.fx_to_eur) FILTER (
                  WHERE t.sold_at >= DATE '2025-07-01' AND t.sold_at < DATE '2025-09-01'
                ) AS during
              FROM transactions t
              JOIN boutiques b ON t.boutique_id = b.boutique_id
              WHERE b.city = 'Dubai'
            )
            SELECT prior, during FROM r
            """
        ).fetchone()

        pre_units, pre_eur = con.execute(
            """
            SELECT SUM(t.quantity), SUM(t.net_amount * t.fx_to_eur)
            FROM transactions t
            JOIN products p ON t.sku = p.sku
            WHERE p.category = 'Leather Goods'
              AND t.sold_at >= DATE '2025-04-01' AND t.sold_at < DATE '2025-07-01'
            """
        ).fetchone()
        post_units, post_eur = con.execute(
            """
            SELECT SUM(t.quantity), SUM(t.net_amount * t.fx_to_eur)
            FROM transactions t
            JOIN products p ON t.sku = p.sku
            WHERE p.category = 'Leather Goods'
              AND t.sold_at >= DATE '2025-07-01' AND t.sold_at < DATE '2025-10-01'
            """
        ).fetchone()
        pre_price = float(pre_eur) / float(pre_units)
        post_price = float(post_eur) / float(post_units)

        flagship_prior, flagship_during = con.execute(
            """
            SELECT
              COUNT(*) FILTER (
                WHERE sold_at >= DATE '2025-03-01' AND sold_at < DATE '2025-05-01'
              ),
              COUNT(*) FILTER (
                WHERE sold_at >= DATE '2025-05-01' AND sold_at < DATE '2025-07-01'
              )
            FROM transactions
            WHERE boutique_id = 'b001'
            """
        ).fetchone()
        flagship_name = con.execute(
            "SELECT name FROM boutiques WHERE boutique_id = 'b001'"
        ).fetchone()[0]

        fx_local_prior, fx_eur_prior = con.execute(
            """
            SELECT SUM(net_amount), SUM(net_amount * fx_to_eur)
            FROM transactions
            WHERE currency = 'USD'
              AND sold_at >= DATE '2025-08-01' AND sold_at < DATE '2025-09-01'
            """
        ).fetchone()
        fx_local_during, fx_eur_during = con.execute(
            """
            SELECT SUM(net_amount), SUM(net_amount * fx_to_eur)
            FROM transactions
            WHERE currency = 'USD'
              AND sold_at >= DATE '2025-09-01' AND sold_at < DATE '2025-10-01'
            """
        ).fetchone()

        holiday_prior, holiday_during = con.execute(
            """
            WITH r AS (
              SELECT
                SUM(net_amount * fx_to_eur) FILTER (
                  WHERE sold_at >= DATE '2025-11-01' AND sold_at < DATE '2025-12-01'
                ) AS prior,
                SUM(net_amount * fx_to_eur) FILTER (
                  WHERE sold_at >= DATE '2025-12-01' AND sold_at < DATE '2026-01-01'
                ) AS during
              FROM transactions
            )
            SELECT prior, during FROM r
            """
        ).fetchone()

        lny_during, lny_baseline = con.execute(
            """
            WITH r AS (
              SELECT
                SUM(t.net_amount * t.fx_to_eur) FILTER (
                  WHERE t.sold_at >= DATE '2025-01-19' AND t.sold_at < DATE '2025-02-09'
                ) AS during,
                SUM(t.net_amount * t.fx_to_eur) FILTER (
                  WHERE t.sold_at >= DATE '2025-02-09' AND t.sold_at < DATE '2025-03-02'
                ) AS baseline
              FROM transactions t
              JOIN boutiques b ON t.boutique_id = b.boutique_id
              WHERE b.region = 'Asia'
            )
            SELECT during, baseline FROM r
            """
        ).fetchone()
    finally:
        con.close()

    return {
        "seed": SEED,
        "date_range": {"start": START_DATE.isoformat(), "end": END_DATE.isoformat()},
        "n_transactions": int(n_transactions),
        "n_boutiques": int(n_boutiques),
        "n_products": int(n_products),
        "n_clients": int(n_clients),
        "city_revenue_drop": {
            "city": "Dubai",
            "start_date": CITY_DROP_START.isoformat(),
            "end_date": CITY_DROP_END.isoformat(),
            "prior_start_date": "2025-05-01",
            "prior_end_date": "2025-06-30",
            "net_revenue_eur_prior": round(float(city_prior), 2),
            "net_revenue_eur_during": round(float(city_during), 2),
            "observed_drop_pct": _pct_change(float(city_prior), float(city_during)),
            "target_drop_factor": CITY_DROP_FACTOR,
        },
        "category_price_volume": {
            "category": "Leather Goods",
            "price_increase_start_date": LEATHER_PRICE_START.isoformat(),
            "pre_period": {"start_date": "2025-04-01", "end_date": "2025-06-30"},
            "post_period": {"start_date": "2025-07-01", "end_date": "2025-09-30"},
            "units_pre": int(pre_units),
            "units_post": int(post_units),
            "net_revenue_per_unit_eur_pre": round(pre_price, 2),
            "net_revenue_per_unit_eur_post": round(post_price, 2),
            "price_change_pct": _pct_change(pre_price, post_price),
            "volume_change_pct": _pct_change(float(pre_units), float(post_units)),
            "target_price_multiplier": LEATHER_PRICE_MULT,
            "target_volume_factor": LEATHER_VOLUME_FACTOR,
        },
        "flagship_closure": {
            "boutique_id": "b001",
            "boutique_name": str(flagship_name),
            "start_date": FLAGSHIP_CLOSURE_START.isoformat(),
            "end_date": FLAGSHIP_CLOSURE_END.isoformat(),
            "prior_start_date": "2025-03-01",
            "prior_end_date": "2025-04-30",
            "transactions_prior": int(flagship_prior),
            "transactions_during": int(flagship_during),
            "observed_drop_pct": _pct_change(float(flagship_prior), float(flagship_during)),
            "target_closure_factor": FLAGSHIP_CLOSURE_FACTOR,
        },
        "fx_swing": {
            "currency": "USD",
            "prior_month": "2025-08",
            "latest_month": "2025-09",
            "fx_before": 0.92,
            "fx_after": USD_FX_AFTER_SHIFT,
            "local_net_sales_prior": round(float(fx_local_prior), 2),
            "local_net_sales_latest": round(float(fx_local_during), 2),
            "local_sales_change_pct": _pct_change(float(fx_local_prior), float(fx_local_during)),
            "net_revenue_eur_prior": round(float(fx_eur_prior), 2),
            "net_revenue_eur_latest": round(float(fx_eur_during), 2),
            "eur_revenue_change_pct": _pct_change(float(fx_eur_prior), float(fx_eur_during)),
        },
        "holiday_spike": {
            "prior_month": "2025-11",
            "holiday_month": "2025-12",
            "net_revenue_eur_prior": round(float(holiday_prior), 2),
            "net_revenue_eur_holiday": round(float(holiday_during), 2),
            "observed_spike_pct": _pct_change(float(holiday_prior), float(holiday_during)),
        },
        "lunar_new_year_spike": {
            "region": "Asia",
            "window_start_date": "2025-01-19",
            "window_end_date": "2025-02-08",
            "net_revenue_eur_window": round(float(lny_during), 2),
            "net_revenue_eur_next_window": round(float(lny_baseline), 2),
            "observed_spike_pct": _pct_change(float(lny_baseline), float(lny_during)),
        },
    }


def generate(
    db_path: Path = DEFAULT_DB, truths_path: Path = DEFAULT_TRUTHS
) -> dict:
    rng = np.random.default_rng(SEED)
    boutiques = build_boutiques()
    products, product_weights = build_products()
    clients = build_clients(np.random.default_rng(SEED + 1))
    transactions = generate_transactions(rng, boutiques, products, product_weights)
    write_database(db_path, boutiques, products, clients, transactions)
    truths = compute_planted_truths(db_path)
    truths_path.parent.mkdir(parents=True, exist_ok=True)
    truths_path.write_text(json.dumps(truths, indent=2) + "\n", encoding="utf-8")
    return truths


if __name__ == "__main__":
    result = generate()
    print(
        f"Wrote {DEFAULT_DB} ({result['n_transactions']} transactions, "
        f"{result['n_boutiques']} boutiques, {result['n_clients']} clients) "
        f"and {DEFAULT_TRUTHS}"
    )
