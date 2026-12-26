"""Pure-code premise checking for directional business questions."""
from __future__ import annotations

import math
import re
from typing import Any

_DOWN_RE = re.compile(
    r"\b(?:drop|dropped|decline|declined|fall|fell|decrease|decreased|down|lower|dip|dipped|reduced?)\b",
    re.IGNORECASE,
)
_UP_RE = re.compile(
    r"\b(?:rise|rose|increase|increased|grow|grew|up|higher|spike|spiked|jump|jumped|surge|surged)\b",
    re.IGNORECASE,
)


def question_direction(question: str) -> str | None:
    """Return the direction presupposed by a question, or None if neutral."""
    down = bool(_DOWN_RE.search(question or ""))
    up = bool(_UP_RE.search(question or ""))
    if down and not up:
        return "down"
    if up and not down:
        return "up"
    return None


def _signed_number(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    if abs(value - round(value)) < 0.005:
        return f"{round(value):+,}"
    return f"{value:+,.2f}"


def _plural_label(label: str) -> bool:
    words = [word for word in re.split(r"\s+", label.strip()) if word]
    if not words:
        return False
    last = words[-1].casefold()
    return last.endswith("s") and not last.endswith("ss")


def _subject_label(metric_label: str, scope_label: str) -> str:
    label = metric_label.strip() or "The metric"
    if label[0].islower():
        label = f"Total {label}"
    if scope_label.strip():
        label = f"{label} in {scope_label.strip()}"
    return label


def _variation_score(variation: dict[str, Any] | None) -> tuple[float | None, float]:
    threshold = 2.0
    if isinstance(variation, dict):
        raw_threshold = variation.get("threshold")
        try:
            threshold = float(raw_threshold) if raw_threshold is not None else threshold
        except (TypeError, ValueError):
            threshold = 2.0
        raw_score = variation.get("z_score")
        try:
            score = float(raw_score) if raw_score is not None else None
        except (TypeError, ValueError):
            score = None
        if score is not None and not math.isfinite(score):
            score = None
        return score, threshold
    return None, threshold


def assess_premise(
    question: str,
    metric_label: str,
    current_total: float | None,
    previous_total: float | None,
    *,
    unit: str = "",
    scope_label: str = "",
    variation: dict[str, Any] | None = None,
    opposing_segment: str | None = None,
    opposing_change: float | None = None,
) -> dict[str, Any] | None:
    """Check a question's directional premise against computed totals and detector variation."""
    expected = question_direction(question)
    if expected is None or current_total is None or previous_total is None:
        return None
    current = float(current_total)
    previous = float(previous_total)
    change = current - previous
    pct = change / abs(previous) * 100.0 if previous else None
    if abs(change) <= 1e-9:
        actual = "flat"
    else:
        actual = "up" if change > 0 else "down"
    score, threshold = _variation_score(variation)
    reason: str | None = None
    if actual == "flat":
        reason = "no_change"
    elif actual != expected:
        reason = "opposite_direction"
    elif score is not None:
        aligned = score if actual == "up" else -score
        if aligned < threshold:
            reason = "within_normal_variation"
    premise_false = reason is not None

    subject = _subject_label(metric_label, scope_label)
    pronoun = "they" if _plural_label(metric_label) else "it"
    verb_past = {"up": "rose", "down": "fell", "flat": "was unchanged"}[actual]
    if actual == "flat":
        pronoun_verb = f"{pronoun} {'were' if pronoun == 'they' else 'was'} unchanged"
    else:
        pronoun_verb = f"{pronoun} {verb_past}"
    pct_magnitude = f"{abs(pct):.1f}%" if pct is not None else None
    change_text = _signed_number(change)
    if actual == "flat":
        amount_text = f"({change_text})"
    elif pct_magnitude is not None:
        amount_text = f"{pct_magnitude} ({change_text})"
    else:
        amount_text = f"({change_text})"

    opposing_clause = ""
    if (
        opposing_segment
        and opposing_change is not None
        and math.isfinite(float(opposing_change))
        and (float(opposing_change) < 0 < change or float(opposing_change) > 0 > change)
    ):
        opposing_word = "decline" if float(opposing_change) < 0 else "increase"
        opposing_clause = (
            f" The largest {opposing_word} was {opposing_segment} "
            f"({_signed_number(float(opposing_change))})."
        )

    if premise_false:
        expected_verb = "rise" if expected == "up" else "drop"
        if reason == "within_normal_variation":
            statement = (
                f"{subject} did not {expected_verb} meaningfully: {pronoun_verb} "
                f"{amount_text}, which is within normal variation.{opposing_clause}"
            )
        else:
            statement = (
                f"{subject} did not {expected_verb}: {pronoun_verb} {amount_text}."
                f"{opposing_clause}"
            )
        label = statement
    else:
        if actual == "flat":
            confirmation = f"{subject} was unchanged ({change_text})"
        else:
            confirmation = f"{subject} {verb_past} {amount_text}"
        statement = f"Premise confirmed: {confirmation}."
        label = statement

    return {
        "expected_direction": expected,
        "actual_direction": actual,
        "previous_total": previous,
        "current_total": current,
        "abs_change": change,
        "pct_change": pct,
        "variation": variation,
        "variation_zscore": score,
        "variation_threshold": threshold,
        "premise_false": premise_false,
        "reason": reason,
        "statement": statement,
        "label": label,
        "unit": unit,
    }


def premise_check_fact(
    assessment: dict[str, Any],
    metric_name: str = "",
) -> dict[str, Any]:
    """Convert a premise assessment into a deterministic computed fact."""
    return {
        "id": "premise_check",
        "label": str(assessment.get("label") or assessment.get("statement") or ""),
        "value": assessment.get("abs_change"),
        "unit": str(assessment.get("unit") or ""),
        "direction": str(assessment.get("actual_direction") or "flat"),
        "evidence": {
            "tool": "premise_check",
            "metric": metric_name,
            "expected_direction": assessment.get("expected_direction"),
            "actual_direction": assessment.get("actual_direction"),
            "previous_total": assessment.get("previous_total"),
            "current_total": assessment.get("current_total"),
            "abs_change": assessment.get("abs_change"),
            "pct_change": assessment.get("pct_change"),
            "premise_false": bool(assessment.get("premise_false")),
            "reason": assessment.get("reason"),
            "statement": assessment.get("statement"),
            "variation": assessment.get("variation"),
            "variation_zscore": assessment.get("variation_zscore"),
            "variation_threshold": assessment.get("variation_threshold"),
        },
    }
