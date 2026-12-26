"""Pure-code anomaly detection with rolling z-score and robust MAD variants."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _numeric_series(values: Any, metric_col: str | None = None) -> pd.Series:
    if isinstance(values, pd.DataFrame):
        if values.empty:
            return pd.Series(dtype=float)
        if metric_col is not None and metric_col in values.columns:
            series = values[metric_col]
        else:
            numeric = [
                col
                for col in values.columns
                if pd.to_numeric(values[col], errors="coerce").notna().any()
            ]
            if not numeric:
                return pd.Series(dtype=float)
            series = values[numeric[-1]]
    elif isinstance(values, pd.Series):
        series = values
    else:
        materialized = list(values or [])
        if materialized and isinstance(materialized[0], dict):
            frame = pd.DataFrame(materialized)
            series = _numeric_series(frame, metric_col)
        else:
            series = pd.Series(materialized)
    return pd.to_numeric(series, errors="coerce").reset_index(drop=True)


def _rolling_scores(
    series: pd.Series,
    *,
    window: int,
    robust: bool = False,
) -> pd.Series:
    if len(series) < 4 or window < 2:
        return pd.Series([math.nan] * len(series), dtype=float)
    effective_window = min(int(window), len(series) - 1)
    min_periods = min(max(3, effective_window), len(series) - 1)
    # Exclude the current point from its baseline.
    history = series.shift(1)
    if not robust:
        baseline = history.rolling(window=effective_window, min_periods=min_periods).mean()
        spread = history.rolling(window=effective_window, min_periods=min_periods).std(ddof=0)
    else:
        baseline = history.rolling(window=effective_window, min_periods=min_periods).median()
        spread = (
            history.rolling(window=effective_window, min_periods=min_periods)
            .apply(lambda w: float((pd.Series(w) - pd.Series(w).median()).abs().median()), raw=False)
            * 1.4826
        )
    scores: list[float] = []
    for index, value in enumerate(series):
        center = baseline.iloc[index]
        dispersion = spread.iloc[index]
        if pd.isna(value) or pd.isna(center):
            scores.append(math.nan)
            continue
        value_f = float(value)
        center_f = float(center)
        if pd.isna(dispersion):
            scores.append(math.nan)
            continue
        dispersion_f = float(dispersion)
        if dispersion_f <= 1e-12:
            diff = value_f - center_f
            scores.append(0.0 if abs(diff) <= 1e-12 else math.copysign(999.0, diff))
        else:
            scores.append((value_f - center_f) / dispersion_f)
    return pd.Series(scores, dtype=float)


def _flagged_points(
    values: Any,
    *,
    window: int,
    threshold: float,
    robust: bool,
    metric_col: str | None = None,
    index_values: list[Any] | None = None,
) -> list[dict[str, Any]]:
    series = _numeric_series(values, metric_col)
    scores = _rolling_scores(series, window=window, robust=robust)
    flagged: list[dict[str, Any]] = []
    for index, score in enumerate(scores):
        if pd.isna(score) or abs(float(score)) < threshold:
            continue
        value = series.iloc[index]
        if pd.isna(value):
            continue
        direction = "spike" if float(score) > 0 else "dip"
        method = "robust_zscore" if robust else "rolling_zscore"
        point: dict[str, Any] = {
            "id": f"anomaly_{index}",
            "label": (
                f"{direction} at index {index}: {float(value):,.2f} "
                f"(score {round(float(score), 4)})"
            ),
            "index": index,
            "value": float(value),
            "score": round(float(score), 4),
            "is_anomaly": True,
            "method": method,
            "direction": direction,
        }
        if index_values is not None and index < len(index_values):
            point["time"] = index_values[index]
            point["label"] = (
                f"{direction} on {index_values[index]}: {float(value):,.2f} "
                f"(score {round(float(score), 4)})"
            )
        flagged.append(point)
    return flagged


def latest_rolling_zscore(values: Any, window: int = 7) -> float | None:
    """Return the rolling z-score of the final observation, using detector variability."""
    if window < 2:
        raise ValueError("window must be at least 2")
    series = _numeric_series(values)
    if len(series) < 4:
        return None
    scores = _rolling_scores(series, window=window)
    if scores.empty:
        return None
    score = scores.iloc[-1]
    if pd.isna(score) or not math.isfinite(float(score)):
        return None
    return float(score)


def rolling_zscore(
    values: Any,
    window: int = 7,
    threshold: float = 2.0,
    metric_col: str | None = None,
) -> list[dict[str, Any]]:
    """Return points whose rolling z-score exceeds ``threshold`` in magnitude.

    The baseline for each point uses only preceding observations. Short series
    return an empty list rather than raising.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    return _flagged_points(
        values, window=window, threshold=threshold, robust=False, metric_col=metric_col
    )


def median_mad_zscore(
    values: Any,
    window: int = 7,
    threshold: float = 3.5,
    metric_col: str | None = None,
) -> list[dict[str, Any]]:
    """Robust alternative using rolling median and MAD-based scale."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    return _flagged_points(
        values, window=window, threshold=threshold, robust=True, metric_col=metric_col
    )


robust_zscore = median_mad_zscore


def detect_anomalies(
    data: Any,
    *,
    time_col: str | None = None,
    metric_col: str | None = None,
    window: int = 7,
    threshold: float = 2.0,
    method: str = "rolling_zscore",
) -> list[dict[str, Any]]:
    """Detect anomalies in a Series, DataFrame, or sequence, returning flagged points.

    ``method`` accepts ``rolling_zscore``/``zscore`` or ``robust``/``mad``.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    robust = str(method).casefold() in {"robust", "mad", "median_mad", "robust_zscore"}
    index_values: list[Any] | None = None
    values: Any = data
    if isinstance(data, pd.DataFrame):
        if data.empty:
            return []
        if metric_col is None:
            numeric = [
                col
                for col in data.columns
                if pd.to_numeric(data[col], errors="coerce").notna().any()
            ]
            metric_col = numeric[-1] if numeric else None
        if metric_col is None or metric_col not in data.columns:
            return []
        values = data[metric_col]
        if time_col and time_col in data.columns:
            index_values = list(data[time_col])
    elif isinstance(data, pd.Series):
        index_values = list(data.index)
    result = _flagged_points(
        values,
        window=window,
        threshold=threshold,
        robust=robust,
        metric_col=metric_col if isinstance(data, pd.DataFrame) else None,
        index_values=index_values,
    )
    return result


rolling_z_score = rolling_zscore
mad_zscore = median_mad_zscore
anomaly_scan = detect_anomalies


def detect_level_shifts(
    data: Any,
    *,
    time_col: str | None = None,
    metric_col: str | None = None,
    threshold: float = 3.0,
    max_points: int = 5,
) -> list[dict[str, Any]]:
    """Return the strongest points relative to a robust global median/MAD baseline."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    limit = max(1, int(max_points))
    series = _numeric_series(data, metric_col)
    if len(series) < 4:
        return []
    finite = pd.to_numeric(series, errors="coerce")
    median = float(finite.median())
    mad = float((finite - median).abs().median()) * 1.4826
    if not math.isfinite(mad) or mad <= 1e-12:
        return []
    times: list[Any] | None = None
    if isinstance(data, pd.DataFrame) and time_col and time_col in data.columns:
        times = list(data[time_col])
    elif isinstance(data, pd.Series):
        times = list(data.index)
    points: list[dict[str, Any]] = []
    for index, raw_value in enumerate(finite):
        if pd.isna(raw_value):
            continue
        value = float(raw_value)
        score = (value - median) / mad
        if abs(score) < threshold:
            continue
        direction = "up" if score > 0 else "down"
        kind = "spike" if score > 0 else "dip"
        point: dict[str, Any] = {
            "id": f"level_shift_{index}",
            "index": index,
            "value": value,
            "score": round(score, 4),
            "direction": direction,
            "kind": kind,
            "is_anomaly": True,
            "method": "median_mad",
        }
        if times is not None and index < len(times):
            point["time"] = times[index]
            point["label"] = (
                f"level shift {direction} on {times[index]}: {value:,.2f} "
                f"(z={score:+.4f})"
            )
        points.append(point)
    points.sort(key=lambda item: (-abs(float(item["score"])), int(item["index"])))
    selected = points[:limit]
    selected.sort(key=lambda item: int(item["index"]))
    return selected
