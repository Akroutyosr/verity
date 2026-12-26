"""Pure-code change attribution: drivers, price/volume/mix, and FX effects."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _coerce_number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(number) or math.isinf(number):
        return 0.0
    return number


def _group_values(df: pd.DataFrame, dimension: str, metric: str) -> dict[str, float]:
    if df is None or df.empty or dimension not in df.columns or metric not in df.columns:
        return {}
    frame = df[[dimension, metric]].copy()
    frame[metric] = frame[metric].map(_coerce_number)
    frame = frame.dropna(subset=[dimension])
    frame[dimension] = frame[dimension].astype(str)
    return {
        str(segment): _coerce_number(total)
        for segment, total in frame.groupby(dimension, sort=False)[metric].sum().items()
    }


def _group_pair(
    df: pd.DataFrame,
    dimension: str,
    first: str,
    second: str,
) -> pd.DataFrame:
    if df is None or df.empty or any(col not in df.columns for col in (dimension, first, second)):
        return pd.DataFrame(columns=[dimension, first, second])
    frame = df[[dimension, first, second]].copy()
    frame[first] = frame[first].map(_coerce_number)
    frame[second] = frame[second].map(_coerce_number)
    frame = frame.dropna(subset=[dimension])
    frame[dimension] = frame[dimension].astype(str)
    if frame.empty:
        return pd.DataFrame(columns=[dimension, first, second])
    return frame.groupby(dimension, as_index=False)[[first, second]].sum()


def _assert_sum(contributions: list[dict[str, Any]], total_change: float, key: str = "change") -> None:
    total = math.fsum(float(item.get(key, 0.0)) for item in contributions)
    if not math.isclose(total, total_change, rel_tol=1e-8, abs_tol=1e-8):
        raise AssertionError(
            f"driver contributions sum to {total!r}, expected total change {total_change!r}"
        )


def _fact(
    fact_id: str,
    label: str,
    value: Any,
    unit: str,
    tool: str,
    **evidence: Any,
) -> dict[str, Any]:
    return {
        "id": fact_id,
        "label": label,
        "value": value,
        "unit": unit,
        "evidence": {"tool": tool, **evidence},
    }


def driver_analysis(
    df_current: pd.DataFrame,
    df_previous: pd.DataFrame,
    dimension: str,
    metric: Any,
) -> dict[str, Any]:
    """Decompose total metric change into per-segment contributions.

    The contributions sum exactly to ``current_total - previous_total``.
    Missing segments are handled as zero in the absent period. When ``metric``
    is a ``(numerator, denominator)`` pair (or ``"numerator/denominator"``),
    a ratio decomposition is returned instead.
    """
    if isinstance(metric, (tuple, list)) and len(metric) == 2:
        return ratio_driver_analysis(
            df_current, df_previous, dimension, str(metric[0]), str(metric[1])
        )
    if isinstance(metric, str) and "/" in metric:
        left, right = metric.split("/", 1)
        if left.strip() and right.strip():
            return ratio_driver_analysis(
                df_current, df_previous, dimension, left.strip(), right.strip()
            )

    metric_name = str(metric)
    current = _group_values(df_current, dimension, metric_name)
    previous = _group_values(df_previous, dimension, metric_name)
    segments = sorted(set(current) | set(previous))
    current_total = math.fsum(current.values())
    previous_total = math.fsum(previous.values())
    total_change = current_total - previous_total

    contributions: list[dict[str, Any]] = []
    for segment in segments:
        current_value = current.get(segment, 0.0)
        previous_value = previous.get(segment, 0.0)
        change = current_value - previous_value
        is_new = segment not in previous and current_value != 0
        is_disappeared = segment not in current and previous_value != 0
        contributions.append(
            {
                "segment": segment,
                "current": current_value,
                "previous": previous_value,
                "change": change,
                "contribution": change,
                "share_of_change_pct": (
                    change / total_change * 100.0 if total_change != 0 else None
                ),
                "is_new": is_new,
                "is_disappeared": is_disappeared,
            }
        )
    contributions.sort(key=lambda item: (-abs(item["change"]), item["segment"]))
    abs_sum = math.fsum(abs(item["change"]) for item in contributions)
    for item in contributions:
        item["explanatory_share_pct"] = (
            abs(item["change"]) / abs_sum * 100.0 if abs_sum else 0.0
        )
    _assert_sum(contributions, total_change)

    facts: list[dict[str, Any]] = []
    if contributions:
        top = contributions[0]
        direction = "largest negative contributor" if top["change"] < 0 else "largest positive contributor"
        facts.append(
            _fact(
                f"driver_{dimension}_{top['segment']}",
                (
                    f"{top['segment']} is the {direction} in {metric_name} "
                    f"({top['change']:+,.2f}; {top['explanatory_share_pct']:.1f}% of "
                    "absolute change)"
                ),
                top["change"],
                "",
                "driver_analysis",
                dimension=dimension,
                metric=metric_name,
                segment=top["segment"],
                current=top["current"],
                previous=top["previous"],
            )
        )
        opposite = next(
            (
                item
                for item in contributions[1:]
                if item["change"] != 0 and (item["change"] < 0) != (top["change"] < 0)
            ),
            None,
        )
        if opposite is not None:
            opposite_direction = (
                "largest negative contributor"
                if opposite["change"] < 0
                else "largest positive contributor"
            )
            facts.append(
                _fact(
                    f"driver_{dimension}_{opposite['segment']}",
                    (
                        f"{opposite['segment']} is the {opposite_direction} in {metric_name} "
                        f"({opposite['change']:+,.2f}; "
                        f"{opposite['explanatory_share_pct']:.1f}% of absolute change)"
                    ),
                    opposite["change"],
                    "",
                    "driver_analysis",
                    dimension=dimension,
                    metric=metric_name,
                    segment=opposite["segment"],
                    current=opposite["current"],
                    previous=opposite["previous"],
                )
            )
    facts.append(
        _fact(
            f"driver_total_{dimension}",
            (
                f"{metric_name} changed by {total_change:+,.2f} across {len(contributions)} "
                f"{dimension} segment(s)"
            ),
            total_change,
            "",
            "driver_analysis",
            dimension=dimension,
            metric=metric_name,
            current_total=current_total,
            previous_total=previous_total,
        )
    )
    return {
        "dimension": dimension,
        "metric": metric_name,
        "current_total": current_total,
        "previous_total": previous_total,
        "total_change": total_change,
        "contributions": contributions,
        "facts": facts,
    }


def driver_dispersion(contributions: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure how unevenly segment changes deviate from a proportional baseline.

    For each segment ``i`` in ``contributions``:
      ``expected_i = previous_i * (total_change / previous_total)``
      ``residual_i = change_i - expected_i``
      ``L1 = sum(|residual_i|)``
      ``scale = max(sum(|change_i|), 0.01 * sum(|previous_i|))``
      ``dispersion = L1 / (L1 + scale)``

    Properties:
      - Scale-free: multiplying all segment values by ``k > 0`` leaves the score unchanged.
      - Equal to ``0.0`` for exactly proportional movement (all residuals zero).
      - Bounded in ``[0.0, 1.0)``.
      - Stable when ``total_change`` is near zero (via ``scale`` floor and ``sum(|change_i|)``).
      - Does not favor dimensions merely for having fewer segments.
    """
    prevs: list[float] = []
    chgs: list[float] = []
    for item in contributions:
        if not isinstance(item, dict):
            continue
        prevs.append(_coerce_number(item.get("previous")))
        chgs.append(_coerce_number(item.get("change")))

    if len(chgs) < 2:
        pcts = [
            (c / p * 100.0) for c, p in zip(chgs, prevs) if abs(p) > 1e-12
        ]
        return {
            "dispersion": 0.0,
            "residual_l1": 0.0,
            "total_change": math.fsum(chgs),
            "previous_total": math.fsum(prevs),
            "min_pct_change": min(pcts) if pcts else None,
            "max_pct_change": max(pcts) if pcts else None,
            "same_direction": True,
            "n_segments": len(chgs),
        }

    prev_total = math.fsum(prevs)
    total_change = math.fsum(chgs)
    if abs(prev_total) > 1e-12:
        expected = [p * total_change / prev_total for p in prevs]
    else:
        expected = [0.0 for _ in prevs]

    residuals = [ch - ex for ch, ex in zip(chgs, expected)]
    l1 = math.fsum(abs(r) for r in residuals)
    abs_chg = math.fsum(abs(c) for c in chgs)
    abs_prev = math.fsum(abs(p) for p in prevs)
    scale = max(abs_chg, 0.01 * abs_prev)
    dispersion = 0.0 if l1 <= 1e-12 or (l1 + scale) <= 1e-12 else l1 / (l1 + scale)

    pcts = [(c / p * 100.0) for c, p in zip(chgs, prevs) if abs(p) > 1e-12]
    nonzero_signs = {1 if c > 0 else -1 for c in chgs if abs(c) > 1e-12}
    same_direction = len(nonzero_signs) <= 1
    return {
        "dispersion": dispersion,
        "residual_l1": l1,
        "total_change": total_change,
        "previous_total": prev_total,
        "min_pct_change": min(pcts) if pcts else None,
        "max_pct_change": max(pcts) if pcts else None,
        "same_direction": same_direction,
        "n_segments": len(chgs),
    }


def ratio_driver_analysis(
    df_current: pd.DataFrame,
    df_previous: pd.DataFrame,
    dimension: str,
    numerator_col: str,
    denominator_col: str,
) -> dict[str, Any]:
    """Decompose a ratio metric (numerator / denominator) by segment.

    Per segment the ratio change is split into within-segment rate/price,
    mix, and interaction effects; together they sum exactly to
    ``current_ratio - previous_ratio``.
    """
    current = _group_pair(df_current, dimension, numerator_col, denominator_col)
    previous = _group_pair(df_previous, dimension, numerator_col, denominator_col)
    cur_map = {
        str(row[dimension]): (_coerce_number(row[numerator_col]), _coerce_number(row[denominator_col]))
        for _, row in current.iterrows()
    }
    prev_map = {
        str(row[dimension]): (_coerce_number(row[numerator_col]), _coerce_number(row[denominator_col]))
        for _, row in previous.iterrows()
    }
    segments = sorted(set(cur_map) | set(prev_map))
    cur_num = math.fsum(v[0] for v in cur_map.values())
    cur_den = math.fsum(v[1] for v in cur_map.values())
    prev_num = math.fsum(v[0] for v in prev_map.values())
    prev_den = math.fsum(v[1] for v in prev_map.values())
    current_ratio = cur_num / cur_den if cur_den != 0 else 0.0
    previous_ratio = prev_num / prev_den if prev_den != 0 else 0.0
    total_change = current_ratio - previous_ratio

    contributions: list[dict[str, Any]] = []
    for segment in segments:
        num1, den1 = cur_map.get(segment, (0.0, 0.0))
        num0, den0 = prev_map.get(segment, (0.0, 0.0))
        r1 = num1 / den1 if den1 else 0.0
        r0 = num0 / den0 if den0 else 0.0
        w1 = den1 / cur_den if cur_den else 0.0
        w0 = den0 / prev_den if prev_den else 0.0
        if segment not in prev_map:
            rate_effect = w1 * r1
            mix_effect = 0.0
            interaction = 0.0
        elif segment not in cur_map:
            rate_effect = -w0 * r0
            mix_effect = 0.0
            interaction = 0.0
        else:
            rate_effect = w0 * (r1 - r0)
            mix_effect = (w1 - w0) * r0
            interaction = (w1 - w0) * (r1 - r0)
        change = w1 * r1 - w0 * r0
        contributions.append(
            {
                "segment": segment,
                "current": r1,
                "previous": r0,
                "current_numerator": num1,
                "current_denominator": den1,
                "previous_numerator": num0,
                "previous_denominator": den0,
                "rate_effect": rate_effect,
                "price_effect": rate_effect,
                "mix_effect": mix_effect,
                "volume_effect": mix_effect,
                "interaction": interaction,
                "change": change,
                "contribution": change,
                "is_new": segment not in prev_map,
                "is_disappeared": segment not in cur_map,
            }
        )
    contributions.sort(key=lambda item: (-abs(item["change"]), item["segment"]))
    _assert_sum(contributions, total_change)
    effects = {
        "rate_effect": math.fsum(item["rate_effect"] for item in contributions),
        "price_effect": math.fsum(item["price_effect"] for item in contributions),
        "mix_effect": math.fsum(item["mix_effect"] for item in contributions),
        "volume_effect": math.fsum(item["volume_effect"] for item in contributions),
        "interaction": math.fsum(item["interaction"] for item in contributions),
    }
    _assert_sum(
        [{"change": effects["rate_effect"]}, {"change": effects["mix_effect"]}, {"change": effects["interaction"]}],
        total_change,
    )
    facts = [
        _fact(
            f"ratio_driver_{dimension}",
            (
                f"{numerator_col}/{denominator_col} changed by {total_change:+.4f} "
                f"across {len(contributions)} {dimension} segment(s)"
            ),
            total_change,
            "ratio",
            "ratio_driver_analysis",
            dimension=dimension,
            numerator=numerator_col,
            denominator=denominator_col,
        )
    ]
    return {
        "dimension": dimension,
        "metric": f"{numerator_col}/{denominator_col}",
        "numerator": numerator_col,
        "denominator": denominator_col,
        "current_total": current_ratio,
        "previous_total": previous_ratio,
        "total_change": total_change,
        "contributions": contributions,
        "effects": effects,
        "facts": facts,
    }


def price_volume_mix(
    current_df: pd.DataFrame,
    previous_df: pd.DataFrame,
    dimension: str,
    price_col: str,
    volume_col: str,
) -> dict[str, Any]:
    """Decompose revenue-like change into price, volume, and mix/interaction effects.

    Each segment's contribution is
    ``volume_effect + price_effect + mix_effect`` where the mix term is the
    price x volume interaction, ensuring an exact decomposition.
    """
    current = _group_pair(current_df, dimension, price_col, volume_col)
    previous = _group_pair(previous_df, dimension, price_col, volume_col)
    cur_map = {
        str(row[dimension]): (_coerce_number(row[price_col]), _coerce_number(row[volume_col]))
        for _, row in current.iterrows()
    }
    prev_map = {
        str(row[dimension]): (_coerce_number(row[price_col]), _coerce_number(row[volume_col]))
        for _, row in previous.iterrows()
    }
    segments = sorted(set(cur_map) | set(prev_map))

    contributions: list[dict[str, Any]] = []
    for segment in segments:
        p1, q1 = cur_map.get(segment, (0.0, 0.0))
        p0, q0 = prev_map.get(segment, (0.0, 0.0))
        current_revenue = p1 * q1
        previous_revenue = p0 * q0
        change = current_revenue - previous_revenue
        if segment not in prev_map or segment not in cur_map:
            price_effect = 0.0
            volume_effect = change
            mix_effect = 0.0
        else:
            volume_effect = (q1 - q0) * p0
            price_effect = (p1 - p0) * q0
            mix_effect = (p1 - p0) * (q1 - q0)
        contributions.append(
            {
                "segment": segment,
                "current": current_revenue,
                "previous": previous_revenue,
                "current_price": p1,
                "current_volume": q1,
                "previous_price": p0,
                "previous_volume": q0,
                "price_effect": price_effect,
                "volume_effect": volume_effect,
                "mix_effect": mix_effect,
                "change": change,
                "contribution": change,
                "is_new": segment not in prev_map,
                "is_disappeared": segment not in cur_map,
            }
        )
    contributions.sort(key=lambda item: (-abs(item["change"]), item["segment"]))
    total_change = math.fsum(
        item["change"] for item in contributions
    )
    _assert_sum(contributions, total_change)
    effects = {
        "price_effect": math.fsum(item["price_effect"] for item in contributions),
        "volume_effect": math.fsum(item["volume_effect"] for item in contributions),
        "mix_effect": math.fsum(item["mix_effect"] for item in contributions),
    }
    _assert_sum(
        [{"change": effects["price_effect"]}, {"change": effects["volume_effect"]}, {"change": effects["mix_effect"]}],
        total_change,
    )
    facts = [
        _fact(
            "price_effect",
            f"Price effect on {price_col} x {volume_col}: {effects['price_effect']:+,.2f}",
            effects["price_effect"],
            "",
            "price_volume_mix",
            dimension=dimension,
        ),
        _fact(
            "volume_effect",
            f"Volume effect on {price_col} x {volume_col}: {effects['volume_effect']:+,.2f}",
            effects["volume_effect"],
            "",
            "price_volume_mix",
            dimension=dimension,
        ),
        _fact(
            "mix_effect",
            f"Mix/interaction effect on {price_col} x {volume_col}: {effects['mix_effect']:+,.2f}",
            effects["mix_effect"],
            "",
            "price_volume_mix",
            dimension=dimension,
        ),
    ]
    return {
        "dimension": dimension,
        "metric": f"{price_col}*{volume_col}",
        "price_col": price_col,
        "volume_col": volume_col,
        "current_total": math.fsum(item["current"] for item in contributions),
        "previous_total": math.fsum(item["previous"] for item in contributions),
        "total_change": total_change,
        "effects": effects,
        "contributions": contributions,
        "facts": facts,
    }


def volume_basket_decomposition(
    current_df: pd.DataFrame,
    previous_df: pd.DataFrame,
    dimension: str,
    revenue_col: str,
    volume_col: str,
) -> dict[str, Any]:
    """Decompose revenue change into volume, basket, and interaction effects.

    ``basket = revenue / volume`` per segment. Each segment's effects sum
    exactly to its revenue change, and the aggregate effects sum exactly to
    total revenue change.
    """
    current = _group_pair(current_df, dimension, revenue_col, volume_col)
    previous = _group_pair(previous_df, dimension, revenue_col, volume_col)
    cur_map = {
        str(row[dimension]): (_coerce_number(row[revenue_col]), _coerce_number(row[volume_col]))
        for _, row in current.iterrows()
    }
    prev_map = {
        str(row[dimension]): (_coerce_number(row[revenue_col]), _coerce_number(row[volume_col]))
        for _, row in previous.iterrows()
    }
    segments = sorted(set(cur_map) | set(prev_map))
    contributions: list[dict[str, Any]] = []
    for segment in segments:
        r1, q1 = cur_map.get(segment, (0.0, 0.0))
        r0, q0 = prev_map.get(segment, (0.0, 0.0))
        b1 = r1 / q1 if q1 else 0.0
        b0 = r0 / q0 if q0 else 0.0
        change = r1 - r0
        if segment not in prev_map or segment not in cur_map or not q1 or not q0:
            volume_effect = change
            basket_effect = 0.0
            interaction = 0.0
        else:
            volume_effect = (q1 - q0) * b0
            basket_effect = (b1 - b0) * q0
            interaction = (q1 - q0) * (b1 - b0)
        contributions.append(
            {
                "segment": segment,
                "current": r1,
                "previous": r0,
                "current_volume": q1,
                "previous_volume": q0,
                "current_basket": b1,
                "previous_basket": b0,
                "volume_effect": volume_effect,
                "basket_effect": basket_effect,
                "interaction_effect": interaction,
                "change": change,
                "contribution": change,
                "is_new": segment not in prev_map,
                "is_disappeared": segment not in cur_map,
            }
        )
    contributions.sort(key=lambda item: (-abs(item["change"]), item["segment"]))
    total_change = math.fsum(item["change"] for item in contributions)
    _assert_sum(contributions, total_change)
    for item in contributions:
        item_total = (
            float(item["volume_effect"])
            + float(item["basket_effect"])
            + float(item["interaction_effect"])
        )
        if not math.isclose(item_total, float(item["change"]), rel_tol=1e-8, abs_tol=1e-8):
            raise AssertionError("volume/basket effects do not sum to segment change")
    effects = {
        "volume_effect": math.fsum(item["volume_effect"] for item in contributions),
        "basket_effect": math.fsum(item["basket_effect"] for item in contributions),
        "interaction_effect": math.fsum(item["interaction_effect"] for item in contributions),
    }
    _assert_sum(
        [
            {"change": effects["volume_effect"]},
            {"change": effects["basket_effect"]},
            {"change": effects["interaction_effect"]},
        ],
        total_change,
    )
    facts = [
        _fact(
            "volume_effect",
            f"Volume effect on {revenue_col}: {effects['volume_effect']:+,.2f}",
            effects["volume_effect"],
            "",
            "volume_basket_decomposition",
            dimension=dimension,
        ),
        _fact(
            "basket_effect",
            f"Basket effect on {revenue_col}: {effects['basket_effect']:+,.2f}",
            effects["basket_effect"],
            "",
            "volume_basket_decomposition",
            dimension=dimension,
        ),
        _fact(
            "interaction_effect",
            f"Volume-basket interaction on {revenue_col}: {effects['interaction_effect']:+,.2f}",
            effects["interaction_effect"],
            "",
            "volume_basket_decomposition",
            dimension=dimension,
        ),
    ]
    return {
        "dimension": dimension,
        "metric": f"{revenue_col}/{volume_col}",
        "revenue_col": revenue_col,
        "volume_col": volume_col,
        "current_total": math.fsum(item["current"] for item in contributions),
        "previous_total": math.fsum(item["previous"] for item in contributions),
        "total_change": total_change,
        "effects": effects,
        "contributions": contributions,
        "facts": facts,
    }


def fx_decomposition(
    current_df: pd.DataFrame,
    previous_df: pd.DataFrame,
    dimension: str,
    local_col: str,
    fx_col: str,
) -> dict[str, Any]:
    """Decompose EUR change into local-currency change and FX-rate effects.

    For each segment: ``local_effect = (L1 - L0) * F0`` and
    ``fx_effect = L1 * (F1 - F0)``; their sum is exactly the EUR change.
    """
    # For effective FX rates, aggregate local-weighted rates directly from rows.

    def _effective(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
        if df is None or df.empty or any(
            col not in df.columns for col in (dimension, local_col, fx_col)
        ):
            return {}
        frame = df[[dimension, local_col, fx_col]].copy()
        frame[local_col] = frame[local_col].map(_coerce_number)
        frame[fx_col] = frame[fx_col].map(_coerce_number)
        frame[dimension] = frame[dimension].astype(str)
        result: dict[str, tuple[float, float]] = {}
        for segment, group in frame.groupby(dimension, sort=False):
            local_total = _coerce_number(group[local_col].sum())
            eur_total = _coerce_number((group[local_col] * group[fx_col]).sum())
            rate = eur_total / local_total if local_total != 0 else 0.0
            result[str(segment)] = (local_total, rate)
        return result

    cur_map = _effective(current_df)
    prev_map = _effective(previous_df)
    segments = sorted(set(cur_map) | set(prev_map))
    contributions: list[dict[str, Any]] = []
    for segment in segments:
        local1, fx1 = cur_map.get(segment, (0.0, 0.0))
        local0, fx0 = prev_map.get(segment, (0.0, 0.0))
        eur1 = local1 * fx1
        eur0 = local0 * fx0
        if segment not in prev_map:
            local_effect = eur1
            fx_effect = 0.0
        elif segment not in cur_map:
            local_effect = -eur0
            fx_effect = 0.0
        else:
            local_effect = (local1 - local0) * fx0
            fx_effect = local1 * (fx1 - fx0)
        change = eur1 - eur0
        contributions.append(
            {
                "segment": segment,
                "current": eur1,
                "previous": eur0,
                "current_local": local1,
                "current_fx": fx1,
                "previous_local": local0,
                "previous_fx": fx0,
                "local_effect": local_effect,
                "fx_effect": fx_effect,
                "change": change,
                "contribution": change,
                "is_new": segment not in prev_map,
                "is_disappeared": segment not in cur_map,
            }
        )
    contributions.sort(key=lambda item: (-abs(item["change"]), item["segment"]))
    total_change = math.fsum(item["change"] for item in contributions)
    _assert_sum(contributions, total_change)
    effects = {
        "local_effect": math.fsum(item["local_effect"] for item in contributions),
        "fx_effect": math.fsum(item["fx_effect"] for item in contributions),
    }
    _assert_sum(
        [{"change": effects["local_effect"]}, {"change": effects["fx_effect"]}],
        total_change,
    )
    facts = [
        _fact(
            "fx_effect",
            f"FX effect on {local_col}: {effects['fx_effect']:+,.2f}",
            effects["fx_effect"],
            "EUR",
            "fx_decomposition",
            dimension=dimension,
        ),
        _fact(
            "local_currency_effect",
            f"Local-currency effect on {local_col}: {effects['local_effect']:+,.2f}",
            effects["local_effect"],
            "EUR",
            "fx_decomposition",
            dimension=dimension,
        ),
    ]
    return {
        "dimension": dimension,
        "metric": f"{local_col}*{fx_col}",
        "local_col": local_col,
        "fx_col": fx_col,
        "current_total": math.fsum(item["current"] for item in contributions),
        "previous_total": math.fsum(item["previous"] for item in contributions),
        "total_change": total_change,
        "effects": effects,
        "contributions": contributions,
        "facts": facts,
    }


# Backward-friendly aliases for callers that use descriptive names.
price_volume_mix_analysis = price_volume_mix
fx_analysis = fx_decomposition
fx_effect_analysis = fx_decomposition
volume_vs_basket_decomposition = volume_basket_decomposition
volume_basket_analysis = volume_basket_decomposition
