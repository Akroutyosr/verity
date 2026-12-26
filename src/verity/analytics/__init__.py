"""Pure-code analytics toolkit. No LLM calls live in this package."""
from __future__ import annotations

from verity.analytics.anomalies import (
    detect_anomalies,
    detect_level_shifts,
    latest_rolling_zscore,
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
    driver_dispersion,
    fx_decomposition,
    price_volume_mix,
    ratio_driver_analysis,
    volume_basket_decomposition,
)
from verity.analytics.pareto import pareto_analysis
from verity.analytics.period import Comparison, compare_periods, compare_series
from verity.analytics.premises import assess_premise, premise_check_fact, question_direction

__all__ = [
    "Comparison",
    "assess_premise",
    "chart_spec",
    "choose_chart",
    "compare_periods",
    "compare_series",
    "detect_anomalies",
    "detect_level_shifts",
    "distribution_facts",
    "driver_analysis",
    "driver_dispersion",
    "fx_decomposition",
    "iqr_outliers",
    "latest_rolling_zscore",
    "median_mad_zscore",
    "pareto_analysis",
    "percentile_rank",
    "premise_check_fact",
    "price_volume_mix",
    "question_direction",
    "ratio_driver_analysis",
    "robust_zscore",
    "rolling_zscore",
    "summarize_distribution",
    "volume_basket_decomposition",
]
