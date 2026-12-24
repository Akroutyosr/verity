# Planted-truth recovery (Step 6b)

All checks below run through pure-code analytics tools on `data/demo.duckdb`
and `data/luxury.duckdb`. End dates in the planted-truth JSON files are
inclusive; queries use a half-open end boundary of `end_date + 1 day`.
The eight required truths are covered by
`tests/test_analytics_integration.py` and `tests/test_planted_truth_recovery.py`.

| # | Dataset | Planted truth | Tool | Recovered? | Rank / score | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Bikeshare | W 34 St & 8 Ave start-station drop, 2025-05-05..2025-05-18 | `driver_analysis` | Yes | Rank 1 of 60 stations; change `-71` trips (`7.52%` explanatory share) | Current `75`, prior 14-day period `146`; top overall and top negative contributor. |
| 2 | Bikeshare | Rainy-week citywide dip, 2024-11-11..2024-11-17 | `detect_anomalies` (`window=14`, `threshold=2.0`) | Yes | Anomalous days in window: rank 1 `-3.07`, rank 2 `-3.03` | `2024-11-11` score `-3.0703`; `2024-11-12` score `-3.0327`; both `dip`. |
| 3 | Bikeshare | Williamsburg holiday casual spike, 2025-08-30..2025-09-01 | `detect_anomalies` (`window=7`, `threshold=1.5`) | Yes, partial day recall | Top spike rank 1, score `13.80`; `2025-08-31` rank 2, score `1.74` | `2025-08-30` casual `95`; `2025-08-31` casual `76`. `2025-09-01` (casual `83`) is not flagged at this threshold, so the tool recovers the spike peak/window but not every day. |
| 4 | Luxury | Dubai net-revenue drop, 2025-07-01..2025-08-31 vs 2025-05-01..2025-06-30 | `driver_analysis` | Yes | Rank 3 of 12 cities overall; rank 1 negative city; change `-434,241.84` (`12.53%` explanatory share) | During `370,554.04` vs prior `804,795.87`. |
| 5 | Luxury | Leather Goods price/volume, 2025-07-01..2025-09-30 vs 2025-04-01..2025-06-30 | `price_volume_mix` | Yes | Rank 1 of 1 category; price effect `+1,890,431.47`, volume effect `-2,365,992.77`, mix effect `-645,672.77` | Price `+27.3%`, volume `-34.2%`; effects sum exactly to total change `-1,121,234.08`. |
| 6 | Luxury | USD FX swing, 2025-09 vs 2025-08 | `fx_decomposition` | Yes | Rank 1 of 1 currency; FX effect `-736,212.15`, local effect `+305,422.56` | Effective FX `0.92 -> 0.74`; local sales `+8.8%` while EUR revenue falls `-12.5%`. |
| 7 | Luxury | Paris - Champs-Élysées flagship closure, 2025-05-01..2025-06-30 vs 2025-03-01..2025-04-30 | `driver_analysis` | Yes | Rank 1 of 48 boutiques; change `-635` transactions (`36.14%` explanatory share) | During `114` vs prior `749`. |
| 8 | Luxury | Holiday revenue spike, 2025-12 vs 2025-11 | `compare_series` | Yes | Rank 1 of 11 month-over-month changes by percent; `+73.5%` | December `20,604,612.55` vs November `11,875,883.93`; absolute change `+8,728,728.62`. |

## Notes

- `data/planted_truths_luxury.json` also contains `lunar_new_year_spike`; it is
  not one of the eight required truths counted in this table.
- Thresholds were not lowered to force recovery. The holiday casual test uses a
  short-window threshold (`window=7`, `threshold=1.5`) suited to a daily causal
  spike; the rainy-week test uses the wider `window=14`, `threshold=2.0`.
- The recovered/borderline classification is deliberately explicit: the
  holiday casual spike is recovered at the peak and two days, not all three.

## Period-comparison template and why flow

- `VERITY_PERIOD_TEMPLATE` is off by default. When enabled, `build_sql` builds
  scalar or single-breakdown two-window comparisons only from constraints
  supplied by `resolve_constraints`; the CTE computes absolute and percent
  change and the scalar result exposes `pct_change`.
- Bikeshare dev ablation (single run each, `seed=42`):
  - off (`evals/reports/graph_step6b_bs_template_off_20261224T180303Z.json`):
    execution accuracy `0.8333`, valid SQL `0.9333`, latency `8.896s`,
    tokens `958.9`, builder share `0.7`.
  - on (`evals/reports/graph_step6b_bs_template_on_20261224T180905Z.json`):
    execution accuracy `0.8333`, valid SQL `0.9`, latency `9.5581s`,
    tokens `845.5`, builder share `0.7667`.
  - The target `bs-030` moved from failed/repaired to correct/builder. Overall
    accuracy was unchanged in this single stochastic run because unrelated
    SQL/repair paths changed; no dev failure tuning was performed.
- Luxury dev with the template enabled
  (`evals/reports/graph_step6b_lux_template_on_20261224T182326Z.json`):
  execution accuracy `0.9545` (`21/22` answerable) versus the prior
  `graph_after_generalization_20261224T110328Z.json` baseline `1.0` (`22/22`),
  a difference of one answerable question and within the predeclared tolerance;
  valid SQL `1.0` in both, latency `5.3067s`, tokens `240.6`.
- The why flow is code-only: it derives an immediately prior equal-length
  window, ranks at most three candidate dimensions by explanatory share, adds
  `direction`/`evidence`/`unit` to facts, and records
  `"No comparison period available"` when no baseline can be computed.
  Missing-period why questions route through the existing clarification flow.
- Real API responses with analysis and chart output:
  `docs/api_examples/why_bikeshare.json`, `docs/api_examples/why_luxury.json`,
  and refreshed `docs/api_examples/answer.json`. Streamlit renders API
  `analysis.facts`, `analysis.notes`, and `analysis.charts`.
