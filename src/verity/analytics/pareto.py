"""Pure-code Pareto / top-contributor analysis."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd


def pareto_analysis(
    df: pd.DataFrame,
    dimension: str,
    metric: str,
    *,
    top_n: int | None = None,
    threshold: float = 0.8,
    top: int | None = None,
) -> dict[str, Any]:
    """Return the smallest ranked segment prefix reaching ``threshold`` of the metric.

    Also supports an explicit ``top_n`` cap. Ties and non-positive totals are
    handled deterministically.
    """
    if top is not None and top_n is None:
        top_n = top
    if df is None or df.empty or dimension not in df.columns or metric not in df.columns:
        return {"dimension": dimension, "metric": metric, "total": 0.0, "contributors": []}
    frame = df[[dimension, metric]].copy()
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.dropna(subset=[dimension, metric])
    if frame.empty:
        return {"dimension": dimension, "metric": metric, "total": 0.0, "contributors": []}
    frame[dimension] = frame[dimension].astype(str)
    grouped = (
        frame.groupby(dimension, as_index=False)[metric]
        .sum()
        .sort_values([metric, dimension], ascending=[False, True])
        .reset_index(drop=True)
    )
    total = math.fsum(float(v) for v in grouped[metric].tolist())
    rows: list[dict[str, Any]] = []
    cumulative = 0.0
    for rank, row in enumerate(grouped.itertuples(index=False), start=1):
        value = float(getattr(row, metric))
        share = value / total * 100.0 if total != 0 else 0.0
        cumulative_value = cumulative + value
        cumulative_share = cumulative_value / total * 100.0 if total != 0 else 0.0
        rows.append(
            {
                "rank": rank,
                "segment": str(getattr(row, dimension)),
                "value": value,
                "share_pct": share,
                "cumulative_value": cumulative_value,
                "cumulative_share_pct": cumulative_share,
            }
        )
        cumulative = cumulative_value
        if top_n is not None and len(rows) >= max(1, int(top_n)):
            break
        if threshold is not None and total > 0 and cumulative / total >= threshold:
            break

    return {
        "dimension": dimension,
        "metric": metric,
        "total": total,
        "threshold": threshold,
        "contributors": rows,
        "count": len(rows),
        "facts": [
            {
                "id": "pareto_top_contributor",
                "label": (
                    f"Top {dimension} by {metric}: {rows[0]['segment']} "
                    f"({rows[0]['share_pct']:.1f}% of total)"
                )
                if rows
                else f"No contributors found for {metric}",
                "value": rows[0]["value"] if rows else 0.0,
                "unit": "",
                "evidence": {
                    "tool": "pareto_analysis",
                    "dimension": dimension,
                    "metric": metric,
                    "count": len(rows),
                    "total": total,
                },
            }
        ]
        if rows
        else [],
    }


pareto = pareto_analysis
top_contributors = pareto_analysis
top_contributors_to_80 = pareto_analysis

pareto_top_contributors = pareto_analysis
