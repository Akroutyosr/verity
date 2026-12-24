"""Pure-code distribution summaries, percentiles, skew, and outliers."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _numbers(values: Any) -> list[float]:
    if isinstance(values, pd.DataFrame):
        series = pd.to_numeric(values.iloc[:, -1], errors="coerce")
    elif isinstance(values, pd.Series):
        series = pd.to_numeric(values, errors="coerce")
    else:
        series = pd.to_numeric(pd.Series(list(values or [])), errors="coerce")
    return [float(value) for value in series.dropna().tolist() if math.isfinite(float(value))]


def percentile_rank(value: float, population: Any) -> float | None:
    """Empirical percentile rank (share of population <= value), 0-100."""
    numbers = _numbers(population)
    if not numbers:
        return None
    try:
        target = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(target):
        return None
    return sum(1 for item in numbers if item <= target) / len(numbers) * 100.0


def iqr_outliers(values: Any, multiplier: float = 1.5) -> list[float]:
    """Return values outside the Tukey fence ``Q1 - k*IQR`` / ``Q3 + k*IQR``."""
    numbers = sorted(_numbers(values))
    if len(numbers) < 4:
        return []
    series = pd.Series(numbers)
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    if iqr == 0:
        return []
    low = q1 - multiplier * iqr
    high = q3 + multiplier * iqr
    return [item for item in numbers if item < low or item > high]


def summarize_distribution(values: Any, min_sample: int = 30) -> dict[str, Any]:
    """Return percentiles, central tendency, skew, outliers, and confidence flags."""
    numbers = _numbers(values)
    n = len(numbers)
    low_sample = n < min_sample
    flags = [f"n < {min_sample}"] if low_sample else []
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "skew": None,
            "percentiles": {
                "p25": None,
                "p50": None,
                "p75": None,
                "p90": None,
                "p95": None,
            },
            "iqr_outliers": [],
            "low_sample": True,
            "confidence": "low",
            "flags": [f"n < {min_sample}"],
        }
    series = pd.Series(numbers, dtype=float)
    percentiles = {
        f"p{int(q * 100)}": float(series.quantile(q))
        for q in (0.25, 0.5, 0.75, 0.9, 0.95)
    }
    skew_value: float | None
    if n < 3 or series.std(ddof=0) == 0:
        skew_value = None
    else:
        skew_value = float(series.skew())
        if math.isnan(skew_value):
            skew_value = None
    return {
        "n": n,
        "mean": float(series.mean()),
        "median": float(series.median()),
        "min": float(series.min()),
        "max": float(series.max()),
        "skew": skew_value,
        "percentiles": percentiles,
        "iqr_outliers": iqr_outliers(numbers),
        "low_sample": low_sample,
        "confidence": "low" if low_sample else "normal",
        "flags": flags,
    }


summarize = summarize_distribution


def distribution_facts(values: Any, label: str, min_sample: int = 30) -> list[dict[str, Any]]:
    """Convert a distribution summary into JSON-serializable fact dicts."""
    summary = summarize_distribution(values, min_sample=min_sample)
    if summary["n"] == 0:
        return []
    facts = [
        {
            "id": f"distribution_{label}_center",
            "label": (
                f"{label}: mean {summary['mean']:,.2f}, median {summary['median']:,.2f} "
                f"(n={summary['n']})"
            ),
            "value": summary["mean"],
            "unit": "",
            "evidence": {"tool": "summarize_distribution", **summary},
        }
    ]
    if summary["flags"]:
        facts.append(
            {
                "id": f"distribution_{label}_sample",
                "label": f"{label}: low confidence ({', '.join(summary['flags'])})",
                "value": summary["n"],
                "unit": "rows",
                "evidence": {"tool": "summarize_distribution", "flags": summary["flags"]},
            }
        )
    return facts
