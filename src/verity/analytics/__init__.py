"""Pure-code analytics toolkit. No LLM calls live in this package."""
from __future__ import annotations

from verity.analytics.anomalies import (
    detect_anomalies,
    median_mad_zscore,
    robust_zscore,
    rolling_zscore,
)
from verity.analytics.charts import chart_spec, choose_chart
from verity.analytics.distributions import (
    distribution_facts,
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
from verity.analytics.period import Comparison, compare_periods, compare_series

__all__ = [
    "Comparison",
    "chart_spec",
    "choose_chart",
    "compare_periods",
    "compare_series",
    "detect_anomalies",
    "distribution_facts",
    "driver_analysis",
    "fx_decomposition",
    "iqr_outliers",
    "median_mad_zscore",
    "pareto_analysis",
    "percentile_rank",
    "price_volume_mix",
    "ratio_driver_analysis",
    "robust_zscore",
    "rolling_zscore",
    "summarize_distribution",
]
