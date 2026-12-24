"""Pure-code period comparison analytics. No LLM here, ever."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Comparison:
    current: float
    previous: float
    abs_change: float
    pct_change: float | None  # None when previous == 0


def compare_periods(current: float, previous: float) -> Comparison:
    abs_change = current - previous
    pct = None if previous == 0 else abs_change / abs(previous) * 100
    return Comparison(current, previous, abs_change, pct)


_GRAIN_ALIASES = {
    "hour": "h",
    "day": "d",
    "week": "w",
    "month": "m",
    "quarter": "q",
    "year": "y",
}
_PERIOD_FREQ = {
    "h": "h",
    "d": "D",
    "w": "W",
    "m": "M",
    "q": "Q",
    "y": "Y",
}


def _normalize_grain(grain: str) -> str:
    key = str(grain or "month").strip().casefold()
    if key not in _GRAIN_ALIASES:
        raise ValueError(f"unsupported grain {grain!r}; expected one of {sorted(_GRAIN_ALIASES)}")
    return _GRAIN_ALIASES[key]


def _period_label(value: pd.Timestamp, grain: str) -> str:
    if grain == "h":
        return value.strftime("%Y-%m-%d %H:00")
    if grain == "d":
        return value.strftime("%Y-%m-%d")
    if grain == "w":
        return value.strftime("%Y-%m-%d")
    if grain == "m":
        return value.strftime("%Y-%m")
    if grain == "q":
        return f"{value.year}-Q{value.quarter}"
    return value.strftime("%Y")


def _previous_key(
    key: pd.Timestamp,
    grain: str,
    vs: str,
    available: pd.DatetimeIndex,
) -> pd.Timestamp | None:
    if vs == "prev_period":
        return None
    if vs != "prev_year":
        raise ValueError("vs must be 'prev_period' or 'prev_year'")
    if grain in {"h", "d", "w"}:
        candidate = key - pd.DateOffset(years=1)
        candidate = candidate.to_period(
            {"h": "h", "d": "D", "w": "W"}[grain]
        ).start_time
    else:
        candidate = key - pd.DateOffset(years=1)
        candidate = candidate.to_period(_PERIOD_FREQ[grain]).start_time
    return candidate if candidate in available else None


def compare_series(
    df: pd.DataFrame,
    time_col: str,
    metric_col: str,
    grain: str = "month",
    vs: str = "prev_period",
) -> list[dict[str, Any]]:
    """Compare each time bucket with the prior bucket or the same bucket last year.

    Returns JSON-serializable fact dicts. Empty/malformed frames and zero prior
    values are handled gracefully (`pct_change` is None when prior is zero).
    """
    if vs not in {"prev_period", "prev_year"}:
        raise ValueError("vs must be 'prev_period' or 'prev_year'")
    normalized_grain = _normalize_grain(grain)
    if df is None or df.empty:
        return []
    if time_col not in df.columns or metric_col not in df.columns:
        return []

    frame = df[[time_col, metric_col]].copy()
    raw_time = frame[time_col]
    if pd.api.types.is_numeric_dtype(raw_time) and not pd.api.types.is_datetime64_any_dtype(raw_time):
        numeric_time = pd.to_numeric(raw_time, errors="coerce")
        if normalized_grain == "y":
            parsed_time = pd.to_datetime(
                numeric_time.astype("Int64").astype(str) + "-01-01", errors="coerce"
            )
        elif normalized_grain == "h":
            parsed_time = pd.Timestamp("1970-01-01") + pd.to_timedelta(
                numeric_time, unit="h"
            )
        else:
            parsed_time = pd.to_datetime(numeric_time.astype("Int64").astype(str), errors="coerce")
    else:
        parsed_time = pd.to_datetime(raw_time, errors="coerce")
    frame[time_col] = parsed_time
    frame[metric_col] = pd.to_numeric(frame[metric_col], errors="coerce")
    frame = frame.dropna(subset=[time_col, metric_col])
    if frame.empty:
        return []

    periods = frame[time_col].dt.to_period(_PERIOD_FREQ[normalized_grain]).dt.start_time
    grouped = (
        frame.assign(_period=periods)
        .groupby("_period", as_index=True)[metric_col]
        .sum()
        .sort_index()
    )
    available = pd.DatetimeIndex(grouped.index)
    facts: list[dict[str, Any]] = []
    for idx, key in enumerate(available):
        current = float(grouped.loc[key])
        if vs == "prev_period":
            previous_key: pd.Timestamp | None = available[idx - 1] if idx > 0 else None
        else:
            previous_key = _previous_key(key, normalized_grain, vs, available)
        if previous_key is None:
            continue
        previous = float(grouped.loc[previous_key])
        comparison = compare_periods(current, previous)
        period_label = _period_label(key, normalized_grain)
        previous_label = _period_label(previous_key, normalized_grain)
        pct_text = (
            f"{comparison.pct_change:+.1f}%"
            if comparison.pct_change is not None
            else "n/a (prior is zero)"
        )
        facts.append(
            {
                "id": f"period_change_{period_label}",
                "label": (
                    f"{metric_col} moved from {previous_label} to {period_label}: "
                    f"{comparison.abs_change:+.2f} ({pct_text})"
                ),
                "value": current,
                "unit": "",
                "period": period_label,
                "previous_period": previous_label,
                "current": comparison.current,
                "previous": comparison.previous,
                "abs_change": comparison.abs_change,
                "pct_change": comparison.pct_change,
                "evidence": {
                    "tool": "compare_series",
                    "time_col": time_col,
                    "metric_col": metric_col,
                    "grain": normalized_grain,
                    "vs": vs,
                    "current_period": period_label,
                    "previous_period": previous_label,
                },
            }
        )
    return facts

compare_time_series = compare_series
