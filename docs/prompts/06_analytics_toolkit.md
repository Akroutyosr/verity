# Step 6: analytics toolkit (pure code, heavily tested)

## Task
Under `src/verity/analytics/`, implement with pandas, type hints, docstrings, and unit tests for each:
1. `period.py` (exists: compare_periods): add `compare_series(df, time_col, metric_col, grain, vs="prev_period"|"prev_year")`.
2. `drivers.py`: `driver_analysis(df_current, df_previous, dimension, metric)` decomposing the total change into per-segment contributions (sum of contributions == total change; assert it). Handle new/disappeared segments and price/volume/mix when the metric is a ratio of two columns.
3. `anomalies.py`: rolling z-score (and optionally STL residual) detection returning flagged points with scores; configurable window/threshold; handles short series gracefully.
4. `distributions.py`: percentiles, mean vs median, skew, IQR outliers, `percentile_rank(value, population)`, sample-size and confidence flags (e.g. "n < 30").
5. `pareto.py`: top-N contributors to 80% of a metric.
6. `charts.py`: deterministic `choose_chart(df) -> ChartSpec` rules (1 category+1 number -> bar, time+number -> line, 2 numbers -> scatter, 1 numeric -> histogram). Emit a Vega-Lite-like dict. The model may only pass an intent hint; it never touches data.
7. Wire an `analyze` node that picks tools from the parsed intent (diagnose -> drivers + anomalies; compare -> period comparison; etc.) and fills `computed_facts` (JSON-serializable, every fact has an id and a human-readable label).
8. Planted-truth test: run driver + anomaly tools on `data/demo.duckdb` and assert they recover the planted station drop and the rainy-week dip from `data/planted_truths.json`.

## Constraints
No LLM calls anywhere in this package. Edge cases tested: empty frames, zero previous values, single row.
