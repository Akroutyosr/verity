"""Deterministic constraint resolution (pure Python, no LLM).

Extracts:
  - entity role ("start", "end", or "both") from semantic-layer dimension synonyms
  - time constraints (year, month+year, quarter, single date, explicit ranges) as
    half-open intervals: col >= 'YYYY-MM-DD' AND col < 'YYYY-MM-DD'
  - entity constraints mapped to the right table/column/join_on for the detected role
  - categorical constraints normalized to exact stored DISTINCT casing
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from verity.db.connection import connect_readonly, execute_readonly
from verity.resolve.index import EntityIndex
from verity.resolve.resolver import normalize_tokens
from verity.semantic.schema import Dimension, SemanticLayer
from verity.sql.validator import validate_sql

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_DASH = r"(?:-|–|—|to|through|until|and)"

# ISO date range: "2025-05-05 to 2025-05-18" / "between ... and ..."
_ISO_RANGE_RE = re.compile(
    rf"\b(\d{{4}})-(\d{{2}})-(\d{{2}})\s*{_DASH}\s*(\d{{4}})-(\d{{2}})-(\d{{2}})\b",
    re.IGNORECASE,
)
# Cross-month range with optional trailing year: "April 21 - May 4, 2025" or "August 30 through September 1"
_CROSS_MONTH_RANGE_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:,?\s*(\d{{4}}))?\s*{_DASH}\s*({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:,?\s*(\d{{4}}))?\b",
    re.IGNORECASE,
)
# Same-month range: "May 5-18, 2025" or "November 11-17, 2024"
_SAME_MONTH_RANGE_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})\s*{_DASH}\s*(\d{{1,2}})(?:,?\s*(\d{{4}}))?\b",
    re.IGNORECASE,
)
# Year-first month range: "2025 Jul-Aug"
_YEAR_MONTH_RANGE_RE = re.compile(
    rf"\b(\d{{4}})\s+({_MONTH_ALT})\.?\s*{_DASH}\s*({_MONTH_ALT})\.?\b",
    re.IGNORECASE,
)
# Month-only range: "July-August 2025", "Nov 2024 - Feb 2025"
_MONTH_RANGE_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?(?:,?\s*(\d{{4}}))?\s*{_DASH}\s*({_MONTH_ALT})\.?(?:,?\s*(\d{{4}}))?\b",
    re.IGNORECASE,
)
# Single named date: "July 4, 2025"
_SINGLE_NAMED_DATE_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b",
    re.IGNORECASE,
)
# Single ISO date: "2025-07-04"
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
# Quarter: "Q1 2025" or "2025 Q1"
_QUARTER_RE = re.compile(r"\b(?:Q([1-4])\s+(\d{4})|(\d{4})\s+Q([1-4]))\b", re.IGNORECASE)
# Half-year: "H1 2025", "2025 H1", "first half of 2025"
_HALF_YEAR_RE = re.compile(
    r"\b(?:H([12])|([12])H)\s*,?\s*(\d{4})\b|"
    r"\b(\d{4})\s*(?:H([12])|([12])H)\b|"
    r"\b(first|second)\s+half(?:\s+of)?\s+(\d{4})\b|"
    r"\b(\d{4})\s+(first|second)\s+half\b",
    re.IGNORECASE,
)
# Relative periods anchored on the dataset's latest date
_RELATIVE_PERIOD_RE = re.compile(
    r"\b(last|previous|this|current)\s+(quarter|month|year)\b",
    re.IGNORECASE,
)
# Month + year: "January 2024"
_MONTH_YEAR_RE = re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{4}})\b", re.IGNORECASE)
# Multi-year comparison: "from 2024 to 2025" / "between 2024 and 2025"
_MULTI_YEAR_COMPARE_RE = re.compile(
    r"\b(?:from|between)\s+(20\d{2})\s+(?:to|and|vs\.?|versus|-)\s+(20\d{2})\b",
    re.IGNORECASE,
)
# Standalone year: "in 2025", "during 2024", "of 2024"
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

_LOW_CARDINALITY_MAX = 20


_SUPERLATIVE_RE = re.compile(
    r"\b(?:peak|top\s+\d+|top|highest|busiest|most|least|fewest)\b",
    re.IGNORECASE,
)
_TOP_N_RE = re.compile(r"\btop\s+(\d+)\b", re.IGNORECASE)
_BREAKDOWN_PREFIX_RE = r"(?:in each|for each|each|by|per|which)"


def _dim_match_terms(dim: Dimension) -> list[str]:
    terms: list[str] = []
    base = dim.name.replace("_", " ").strip().lower()
    if base:
        terms.append(base)
        if not base.endswith("s"):
            terms.append(base + "s")
    col = dim.column.replace("_", " ").strip().lower()
    if col and col not in terms:
        terms.append(col)
        if not col.endswith("s"):
            terms.append(col + "s")
    for syn in dim.synonyms:
        s = syn.strip().lower()
        if not s:
            continue
        if any(p in s for p in ("ending", "starting", "departing", "arriving", "pick-up", "drop-off", "destination", "origin")):
            continue
        terms.append(s)
        if not s.endswith("s"):
            terms.append(s + "s")
    return sorted(set(terms), key=len, reverse=True)


def extract_breakdown_constraints(
    question: str,
    layer: SemanticLayer,
    parsed: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Detect requested GROUP BY breakdown dimensions from the question or parsed output."""
    lowered = question.casefold()
    found: list[dict[str, Any]] = []
    seen_cols: set[tuple[str, str]] = set()
    skip_cols = {layer.time_column.lower(), "date"}

    # Check non-end dimensions (preferring base start-side dimensions)
    dims = [
        d
        for d in layer.dimensions
        if d.role != "end"
        and d.column.lower() not in skip_cols
        and not d.value_pattern
    ]

    candidate_matches: list[tuple[int, int, int, Dimension]] = []
    for order_index, dim in enumerate(dims):
        for term in _dim_match_terms(dim):
            patterns = (
                rf"\b{_BREAKDOWN_PREFIX_RE}\s+{re.escape(term)}\b",
                rf"\btop\s+\d+\s+{re.escape(term)}\b",
            )
            for pat in patterns:
                for match in re.finditer(pat, lowered):
                    candidate_matches.append(
                        (match.end() - match.start(), match.start(), order_index, dim)
                    )
    candidate_matches.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_spans: list[tuple[int, int]] = []
    for span_len, span_start, _, dim in candidate_matches:
        span = (span_start, span_start + span_len)
        if _overlaps(span, used_spans):
            continue
        if (dim.table, dim.column) in seen_cols:
            continue
        used_spans.append(span)
        seen_cols.add((dim.table, dim.column))
        found.append(
            {
                "kind": "breakdown",
                "table": dim.table,
                "column": dim.column,
                "label": f"group_by={dim.table}.{dim.column}",
                "sql_predicate": f"SELECT {dim.table}.{dim.column} ... GROUP BY {dim.table}.{dim.column}",
            }
        )

    # Also honor explicit parsed dimensions ONLY when question actually asks for a breakdown
    if parsed and parsed.get("dimensions") and re.search(rf"\b{_BREAKDOWN_PREFIX_RE}\b", lowered):
        has_breakdown_cue = bool(
            re.search(r"\b(?:in each|for each|each|by|per|breakdown|top\s+\d+|which)\b", lowered)
        )
        if has_breakdown_cue:
            for dname in parsed["dimensions"]:
                dim = next((d for d in dims if d.name == dname), None)
                if not dim or (dim.table, dim.column) in seen_cols:
                    continue
                # Never honor a parsed dimension the question itself does not mention
                # (e.g. "per month" must not pull in unrelated parsed dimensions).
                term_matches = [
                    match
                    for term in _dim_match_terms(dim)
                    for match in re.finditer(rf"\b{re.escape(term)}\b", lowered)
                ]
                if not term_matches:
                    continue
                if any(
                    _overlaps((match.start(), match.end()), used_spans)
                    for match in term_matches
                ):
                    continue
                seen_cols.add((dim.table, dim.column))
                used_spans.extend((match.start(), match.end()) for match in term_matches)
                found.append(
                    {
                        "kind": "breakdown",
                        "table": dim.table,
                        "column": dim.column,
                        "label": f"group_by={dim.table}.{dim.column}",
                        "sql_predicate": f"SELECT {dim.table}.{dim.column} ... GROUP BY {dim.table}.{dim.column}",
                    }
                )
    return found


_TIME_BREAKDOWN_GRAINS: dict[str, re.Pattern[str]] = {
    "month": re.compile(
        r"\b(?:by|per|each|which|what)\s+month\b|\bmonthly\b", re.IGNORECASE
    ),
    "week": re.compile(
        r"\b(?:by|per|each|which|what)\s+week\b|\bweekly\b", re.IGNORECASE
    ),
    "year": re.compile(
        r"\b(?:by|per|each|which|what)\s+year\b|\b(?:yearly|annual|annually)\b",
        re.IGNORECASE,
    ),
    "quarter": re.compile(
        r"\b(?:by|per|each|which|what)\s+quarter\b|\bquarterly\b", re.IGNORECASE
    ),
    "day": re.compile(
        r"\b(?:by|per|each|which|what)\s+day\b|\bdaily\b", re.IGNORECASE
    ),
    "hour": re.compile(
        r"\b(?:by|per|each|which|what)\s+hour\b|\bhour\s+of\s+(?:the\s+)?day\b|\bpeak\s+hour\b",
        re.IGNORECASE,
    ),
}


def extract_time_breakdown_constraint(
    question: str, layer: SemanticLayer
) -> list[dict[str, Any]]:
    """Detect time-grain breakdowns (month/day/week/year/quarter/hour)."""
    lowered = question.casefold()
    found: list[dict[str, Any]] = []
    for grain, pattern in _TIME_BREAKDOWN_GRAINS.items():
        if not pattern.search(lowered):
            continue
        if grain == "day":
            # "per day on average" is a rate metric (e.g. avg trips per day), not a grouping.
            explicit = re.search(r"\b(?:by|each|which|what)\s+day\b", lowered)
            if (
                not explicit
                and re.search(r"\b(?:per\s+day|daily)\b", lowered)
                and ("average" in lowered or "avg" in lowered)
            ):
                continue
        table = layer.time_table
        column = layer.time_column
        target = f"{table}.{column}"
        if grain == "hour":
            bucket = f"EXTRACT(hour FROM {target})"
        elif grain == "day":
            bucket = f"CAST({target} AS DATE)"
        else:
            bucket = f"date_trunc('{grain}', {target})"
        found.append(
            {
                "kind": "time_breakdown",
                "table": table,
                "column": column,
                "grain": grain,
                "label": f"time_grain={grain}",
                "sql_predicate": f"SELECT {bucket} ... GROUP BY {bucket}",
            }
        )
    return found


def extract_superlative_constraint(question: str) -> dict[str, Any] | None:
    """Detect superlative questions (peak, top N, highest, busiest, most, least, fewest)."""
    if not _SUPERLATIVE_RE.search(question):
        return None
    top_m = _TOP_N_RE.search(question)
    limit = int(top_m.group(1)) if top_m else 1
    return {
        "kind": "superlative",
        "limit": limit,
        "label": f"limit={limit}",
        "sql_predicate": f"ORDER BY aggregate DESC/ASC LIMIT {limit}",
    }
def _overlaps(span: tuple[int, int], used: list[tuple[int, int]]) -> bool:
    s, e = span
    return any(not (e <= us or s >= ue) for us, ue in used)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _next_month(year: int, month: int) -> date:
    if month == 12:
        return date(year + 1, 1, 1)
    return date(year, month + 1, 1)


def _fallback_year(question: str, pos: int) -> int | None:
    """Find a nearby year (e.g., 'Labor Day weekend 2025 (August 30 through September 1)')."""
    before = question[max(0, pos - 40) : pos]
    years_before = _YEAR_RE.findall(before)
    if years_before:
        return int(years_before[-1])
    after = question[pos : pos + 40]
    years_after = _YEAR_RE.findall(after)
    if years_after:
        return int(years_after[0])
    all_years = _YEAR_RE.findall(question)
    if len(set(all_years)) == 1:
        return int(all_years[0])
    return None


def row_count_table_for_question(
    question: str, layer: SemanticLayer
) -> str | None:
    """Return the dimension table when a question asks how many rows it has."""
    lowered = str(question).casefold()
    if not re.search(r"\b(?:how\s+many|count|number\s+of)\b", lowered):
        return None
    tokens = normalize_tokens(question)
    if not tokens:
        return None
    tables = sorted(layer.tables, key=lambda t: -len(t.name))
    for table in tables:
        variants = {table.name, table.name.replace("_", " ")}
        if table.name.lower().endswith("s") and len(table.name) > 3:
            variants.add(table.name[:-1])
        for variant in variants:
            phrase = normalize_tokens(variant)
            if not phrase:
                continue
            width = len(phrase)
            if any(
                tokens[i : i + width] == phrase
                for i in range(len(tokens) - width + 1)
            ):
                return table.name
    return None


def distinct_dimension_for_question(
    question: str, layer: SemanticLayer
) -> Dimension | None:
    """Return the single dimension named in a 'distinct/unique' count question."""
    if not re.search(r"\b(?:distinct|unique)\b", question, re.IGNORECASE):
        return None
    q_tokens = _canonical_tokens(question)
    matches: dict[str, Dimension] = {}
    for dim in layer.dimensions:
        if dim.column == layer.time_column:
            continue
        phrases = [dim.name, *dim.synonyms]
        if any(_canonical_tokens(phrase) <= q_tokens for phrase in phrases):
            matches[dim.name] = dim
    if len(matches) != 1:
        return None
    return next(iter(matches.values()))


def _canonical_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for token in normalize_tokens(str(text).replace("_", " ")):
        if token == "avg":
            token = "average"
        if token in {"of", "the", "a", "an", "min", "max"}:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.add(token)
    return tokens


def detect_entity_role(question: str, layer: SemanticLayer) -> str:
    """Detect whether entity filters apply to 'start', 'end', or 'both' sides."""
    lowered = f" {question.casefold()} "
    end_phrases: set[str] = set()
    start_phrases: set[str] = set()
    for dim in layer.dimensions:
        if dim.role == "end":
            for syn in dim.synonyms:
                phrase = syn.strip().casefold()
                if phrase and not phrase.startswith("end "):
                    end_phrases.add(phrase)
            end_phrases.update({"ending in", "ending at", "ended in", "ended at", "ended"})
        elif dim.role == "start":
            for syn in dim.synonyms:
                phrase = syn.strip().casefold()
                if "start" in phrase or "depart" in phrase or "origin" in phrase or "pick-up" in phrase:
                    start_phrases.add(phrase)
            start_phrases.update({"started in", "started at", "starting in", "starting at", "started"})

    has_end = any(re.search(rf"\b{re.escape(p)}\b", lowered) for p in end_phrases)
    has_start = any(re.search(rf"\b{re.escape(p)}\b", lowered) for p in start_phrases)
    if has_end and has_start:
        return "both"
    if has_end:
        return "end"
    return "start"


def _select_time_target(
    layer: SemanticLayer, parsed: dict[str, Any] | None
) -> tuple[str, str, list[str]]:
    """Return (table, column, alt_columns) for time predicates."""
    default_table = layer.time_table
    default_col = layer.time_column
    alt_cols: list[str] = [
        d.column for d in layer.dimensions if d.column.lower() in {"date", default_col.lower()}
    ]
    if parsed and parsed.get("metrics"):
        metric_tables = set()
        for mname in parsed["metrics"]:
            metric = layer.metric(mname)
            if metric:
                metric_tables.add(metric.table)
        if len(metric_tables) == 1:
            table = next(iter(metric_tables))
            if table != default_table:
                for dim in layer.dimensions:
                    if dim.table == table and "date" in dim.column.lower():
                        return table, dim.column, alt_cols
    return default_table, default_col, alt_cols


def _add_months(value: date, months: int) -> date:
    total = value.year * 12 + (value.month - 1) + months
    return date(total // 12, total % 12 + 1, 1)


def _coerce_date(value: Any) -> date | None:
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _dataset_max_date(layer: SemanticLayer, db_path: str | None) -> date | None:
    if not db_path:
        return None
    sql = f"SELECT MAX({layer.time_column}) AS max_date FROM {layer.time_table}"
    result = validate_sql(sql, layer.table_names(), max_rows=1)
    if not result.ok:
        return None
    try:
        con = connect_readonly(db_path)
        try:
            rows = execute_readonly(con, result.sql)
        finally:
            con.close()
    except Exception:  # noqa: BLE001 - relative dates degrade to no constraint
        return None
    if not rows:
        return None
    return _coerce_date(rows[0].get("max_date"))


def _relative_period_bounds(
    direction: str, unit: str, anchor: date
) -> tuple[date, date]:
    previous = direction in {"last", "previous"}
    unit = unit.lower()
    if unit == "quarter":
        quarter_start = date(anchor.year, ((anchor.month - 1) // 3) * 3 + 1, 1)
        start = _add_months(quarter_start, -3) if previous else quarter_start
        return start, _add_months(start, 3)
    if unit == "month":
        month_start = date(anchor.year, anchor.month, 1)
        start = _add_months(month_start, -1) if previous else month_start
        return start, _next_month(start.year, start.month)
    if unit == "year":
        year = anchor.year - 1 if previous else anchor.year
        return date(year, 1, 1), date(year + 1, 1, 1)
    return anchor, anchor + timedelta(days=1)


def extract_time_constraints(
    question: str,
    layer: SemanticLayer,
    parsed: dict[str, Any] | None = None,
    *,
    db_path: str | None = None,
    anchor_date: date | None = None,
) -> list[dict[str, Any]]:
    """Parse explicit and relative time expressions into half-open SQL intervals."""
    table, column, alt_cols = _select_time_target(layer, parsed)
    used_spans: list[tuple[int, int]] = []
    found: list[tuple[int, dict[str, Any]]] = []

    def add_range(span: tuple[int, int], start_d: date, end_excl_d: date, label: str) -> None:
        s_iso = start_d.isoformat()
        e_iso = end_excl_d.isoformat()
        pred = f"{column} >= '{s_iso}' AND {column} < '{e_iso}'"
        used_spans.append(span)
        found.append(
            (
                span[0],
                {
                    "kind": "time",
                    "sql_predicate": pred,
                    "label": label,
                    "table": table,
                    "column": column,
                    "start": s_iso,
                    "end": e_iso,
                    "alt_columns": sorted(set(alt_cols)),
                },
            )
        )

    # 1. ISO date ranges: "2025-05-05 to 2025-05-18" / "between ... and ..."
    for m in _ISO_RANGE_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        start_d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        end_incl_d = _safe_date(int(m.group(4)), int(m.group(5)), int(m.group(6)))
        if start_d and end_incl_d and end_incl_d >= start_d:
            add_range(span, start_d, end_incl_d + timedelta(days=1), m.group(0).strip())

    # 2. Cross-month day ranges: "May 5 to June 18, 2025", "between May 5 and June 18"
    for m in _CROSS_MONTH_RANGE_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        m1 = _MONTH_MAP[m.group(1).lower()]
        d1 = int(m.group(2))
        y1_raw = m.group(3)
        m2 = _MONTH_MAP[m.group(4).lower()]
        d2 = int(m.group(5))
        y2_raw = m.group(6)
        year = int(y2_raw or y1_raw or _fallback_year(question, span[0]) or 0)
        if not year:
            continue
        y1 = int(y1_raw) if y1_raw else (year - 1 if m1 > m2 else year)
        start_d = _safe_date(y1, m1, d1)
        end_incl_d = _safe_date(year, m2, d2)
        if start_d and end_incl_d and end_incl_d >= start_d:
            add_range(span, start_d, end_incl_d + timedelta(days=1), m.group(0).strip())

    # 3. Same-month day ranges: "May 5-18, 2025", "May 5 and May 18, 2025"
    for m in _SAME_MONTH_RANGE_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        mo = _MONTH_MAP[m.group(1).lower()]
        d1 = int(m.group(2))
        d2 = int(m.group(3))
        year = int(m.group(4) or _fallback_year(question, span[0]) or 0)
        if not year:
            continue
        start_d = _safe_date(year, mo, d1)
        end_incl_d = _safe_date(year, mo, d2)
        if start_d and end_incl_d and end_incl_d >= start_d:
            add_range(span, start_d, end_incl_d + timedelta(days=1), m.group(0).strip())

    # 4. Year-first month ranges: "2025 Jul-Aug", "2025 July through August"
    for m in _YEAR_MONTH_RANGE_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        year = int(m.group(1))
        m1 = _MONTH_MAP[m.group(2).lower()]
        m2 = _MONTH_MAP[m.group(3).lower()]
        start_d = date(year, m1, 1)
        end_d = _next_month(year, m2)
        if end_d > start_d:
            add_range(span, start_d, end_d, m.group(0).strip())

    # 5. Month-only ranges: "July-August 2025", "Nov 2024 - Feb 2025"
    for m in _MONTH_RANGE_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        m1 = _MONTH_MAP[m.group(1).lower()]
        y1_raw = m.group(2)
        m2 = _MONTH_MAP[m.group(3).lower()]
        y2_raw = m.group(4)
        year2 = int(y2_raw or y1_raw or _fallback_year(question, span[0]) or 0)
        if not year2:
            continue
        year1 = int(y1_raw) if y1_raw else (year2 - 1 if m1 > m2 else year2)
        end_year = int(y2_raw) if y2_raw else year2
        start_d = date(year1, m1, 1)
        end_d = _next_month(end_year, m2)
        if end_d > start_d:
            add_range(span, start_d, end_d, m.group(0).strip())

    # 6. Half-years: "H1 2025", "2025 H1", "first half of 2025"
    for m in _HALF_YEAR_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        groups = m.groups()
        half_raw: str | None = None
        year_raw: str | None = None
        if groups[0] or groups[1]:
            half_raw = groups[0] or groups[1]
            year_raw = groups[2]
        elif groups[3]:
            year_raw = groups[3]
            half_raw = groups[4] or groups[5]
        elif groups[6]:
            half_raw = "1" if groups[6].lower() == "first" else "2"
            year_raw = groups[7]
        elif groups[8]:
            year_raw = groups[8]
            half_raw = "1" if (groups[9] or "").lower() == "first" else "2"
        if not half_raw or not year_raw:
            continue
        year = int(year_raw)
        start_month = 1 if str(half_raw) == "1" else 7
        start_d = date(year, start_month, 1)
        add_range(span, start_d, _add_months(start_d, 6), m.group(0).strip())

    # 7. Quarters ("Q1 2025", "2025 Q2")
    for m in _QUARTER_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        q = int(m.group(1) or m.group(4))
        year = int(m.group(2) or m.group(3))
        start_month = (q - 1) * 3 + 1
        start_d = date(year, start_month, 1)
        end_d = date(year + 1, 1, 1) if q == 4 else date(year, start_month + 3, 1)
        add_range(span, start_d, end_d, m.group(0).strip())

    # 8. Relative periods, anchored on the dataset's latest date.
    relative_matches = list(_RELATIVE_PERIOD_RE.finditer(question))
    if relative_matches:
        anchor = anchor_date or _dataset_max_date(layer, db_path)
        if anchor is not None:
            for m in relative_matches:
                span = m.span()
                if _overlaps(span, used_spans):
                    continue
                start_d, end_d = _relative_period_bounds(
                    m.group(1), m.group(2), anchor
                )
                add_range(span, start_d, end_d, m.group(0).strip())

    # 9. Single ISO dates ("2025-07-04")
    for m in _ISO_DATE_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        start_d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if start_d:
            add_range(span, start_d, start_d + timedelta(days=1), m.group(0).strip())

    # 10. Single named dates ("July 4, 2025")
    for m in _SINGLE_NAMED_DATE_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        start_d = _safe_date(int(m.group(3)), _MONTH_MAP[m.group(1).lower()], int(m.group(2)))
        if start_d:
            add_range(span, start_d, start_d + timedelta(days=1), m.group(0).strip())

    # 11. Month + year ("January 2024")
    for m in _MONTH_YEAR_RE.finditer(question):
        span = m.span()
        if _overlaps(span, used_spans):
            continue
        mo = _MONTH_MAP[m.group(1).lower()]
        year = int(m.group(2))
        start_d = date(year, mo, 1)
        add_range(span, start_d, _next_month(year, mo), m.group(0).strip())

    # Skip standalone year constraints if a multi-year comparison or explicit range already covers them
    multi_year_spans = [m.span() for m in _MULTI_YEAR_COMPARE_RE.finditer(question)]
    if not found and not multi_year_spans:
        years_seen: list[tuple[int, int, str]] = []
        for m in _YEAR_RE.finditer(question):
            span = m.span()
            if not _overlaps(span, used_spans):
                years_seen.append((span[0], span[1], m.group(1)))
        if len({y for _, _, y in years_seen}) == 1 and years_seen:
            s, e, y_str = years_seen[0]
            year = int(y_str)
            add_range((s, e), date(year, 1, 1), date(year + 1, 1, 1), y_str)

    # Dedupe identical ranges while preserving question order
    found.sort(key=lambda pair: pair[0])
    constraints: list[dict[str, Any]] = []
    seen_preds: set[str] = set()
    for _, item in found:
        if item["sql_predicate"] in seen_preds:
            continue
        seen_preds.add(item["sql_predicate"])
        constraints.append(item)
    return constraints

def load_categorical_values(
    layer: SemanticLayer,
    index: EntityIndex,
    db_path: str | None = None,
) -> dict[str, list[str]]:
    """Return DISTINCT values for low-cardinality resolvable dimensions, keyed by 'table.column'."""
    values: dict[str, list[str]] = {}
    for dim in layer.dimensions:
        if not dim.resolvable:
            continue
        distinct = index.get(dim.name)
        if not distinct or len(distinct) > _LOW_CARDINALITY_MAX:
            continue
        # Only treat low-cardinality dimensions on the fact/time table as strict categoricals
        if dim.table == layer.time_table:
            values[f"{dim.table}.{dim.column}"] = sorted(set(distinct))
    if db_path:
        # Also detect ID columns present only when explicitly requested by callers
        _ = db_path
    return values


def _find_dimension_for_role(
    layer: SemanticLayer,
    base_dim: Dimension,
    role: str,
) -> Dimension:
    if role == "end":
        for dim in layer.dimensions:
            if (
                dim.table == base_dim.table
                and dim.column == base_dim.column
                and dim.role == "end"
            ):
                return dim
    return base_dim


def _value_matches_id_column(
    question: str,
    layer: SemanticLayer,
    role: str,
    db_path: str | None,
) -> list[dict[str, Any]]:
    if not db_path:
        return []
    id_dims = [
        d for d in layer.dimensions if d.value_pattern and d.role != "end"
    ]
    if not id_dims:
        return []
    tokens = set(re.findall(r"\b[A-Za-z0-9_-]{2,40}\b", question))
    if not tokens:
        return []

    constraints: list[dict[str, Any]] = []
    con = connect_readonly(db_path)
    try:
        for base_dim in id_dims:
            pattern = re.compile(base_dim.value_pattern or "", re.IGNORECASE)
            id_candidates = sorted(tok for tok in tokens if pattern.fullmatch(tok))
            if not id_candidates:
                continue
            target_dim = _find_dimension_for_role(layer, base_dim, role)
            in_list = ", ".join("'" + tok.replace("'", "''") + "'" for tok in id_candidates)
            sql = (
                f"SELECT DISTINCT {base_dim.column} AS val FROM {base_dim.table} "
                f"WHERE {base_dim.column} IN ({in_list})"
            )
            res = validate_sql(sql, layer.table_names(), max_rows=50)
            if not res.ok:
                continue
            rows = execute_readonly(con, res.sql)
            for row in rows:
                val = str(row["val"])
                alt_cols: list[list[str]] = []
                if target_dim.join_on:
                    left_side = target_dim.join_on.split("=")[0].strip()
                    if "." in left_side:
                        alt_cols.append(left_side.split(".", 1))
                pred_table = alt_cols[0][0] if alt_cols else target_dim.table
                pred_col = alt_cols[0][1] if alt_cols else target_dim.column
                constraints.append(
                    {
                        "kind": "entity",
                        "sql_predicate": f"{pred_table}.{pred_col} = '{val}'",
                        "label": f"{target_dim.name}={val}",
                        "table": target_dim.table,
                        "column": target_dim.column,
                        "value": val,
                        "role": role if role != "both" else None,
                        "join_on": target_dim.join_on,
                        "alt_columns": alt_cols,
                    }
                )
    finally:
        con.close()
    return constraints




_FILTER_EXPR_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|!=|<>|=|>|<)\s*(.+?)\s*$"
)


def extract_metric_filter_constraints(
    layer: SemanticLayer, metric_names: list[str] | tuple[str, ...]
) -> list[dict[str, Any]]:
    constraints: list[dict[str, Any]] = []
    for name in metric_names:
        metric = layer.metric(str(name))
        if metric is None:
            continue
        for expr in metric.filters:
            match = _FILTER_EXPR_RE.match(str(expr))
            if not match:
                continue
            column, operator, raw_value = match.groups()
            value = raw_value.strip().strip("'")
            constraints.append(
                {
                    "kind": "metric_filter",
                    "table": metric.table,
                    "column": column,
                    "operator": operator,
                    "value": value,
                    "label": f"metric_filter={metric.table}.{column}{operator}{value}",
                    "sql_predicate": f"{metric.table}.{column} {operator} {value}",
                }
            )
    return constraints


def _normalized_term(text: str) -> str:
    return " ".join(str(text).replace("_", " ").casefold().split())


def find_dimension_for_key(layer: SemanticLayer, key: str) -> Dimension | None:
    """Resolve a filter key (name, synonym, or table.column) to a layer dimension."""
    raw = str(key).strip()
    lowered = raw.casefold()
    norm = _normalized_term(raw)
    for dim in layer.dimensions:
        if dim.name.casefold() == lowered or f"{dim.table}.{dim.column}".casefold() == lowered:
            return dim
        if _normalized_term(dim.name) == norm:
            return dim
        if any(_normalized_term(syn) == norm for syn in dim.synonyms):
            return dim
    return None


def _time_breakdown_for_grain(layer: SemanticLayer, grain: str) -> dict[str, Any] | None:
    grain = grain.lower()
    if grain not in _TIME_BREAKDOWN_GRAINS:
        return None
    table = layer.time_table
    column = layer.time_column
    target = f"{table}.{column}"
    if grain == "hour":
        bucket = f"EXTRACT(hour FROM {target})"
    elif grain == "day":
        bucket = f"CAST({target} AS DATE)"
    else:
        bucket = f"date_trunc('{grain}', {target})"
    return {
        "kind": "time_breakdown",
        "table": table,
        "column": column,
        "grain": grain,
        "label": f"time_grain={grain}",
        "sql_predicate": f"SELECT {bucket} ... GROUP BY {bucket}",
    }


def resolve_structured_constraints(
    request: dict[str, Any],
    resolved_entities: dict[str, str],
    layer: SemanticLayer,
    index: EntityIndex,
    *,
    db_path: str | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, list[str]]]:
    """Build constraints deterministically from a merged structured request."""
    role = str(request.get("entity_role") or "start")
    if role not in {"start", "end", "both"}:
        role = "start"
    constraints: list[dict[str, Any]] = []
    seen_preds: set[str] = set()

    def add(item: dict[str, Any]) -> None:
        pred = str(item.get("sql_predicate") or "")
        if pred and pred not in seen_preds:
            seen_preds.add(pred)
            constraints.append(item)

    # 1. Time range from structured constraints (preferred) or merged time_range text.
    stored_time = request.get("time_constraints") or []
    if stored_time:
        for item in stored_time:
            if isinstance(item, dict) and item.get("kind") == "time":
                add(dict(item))
    if not any(c.get("kind") == "time" for c in constraints):
        time_text = str(request.get("time_range") or "")
        if time_text:
            for item in extract_time_constraints(time_text, layer, request, db_path=db_path):
                add(item)

    for item in extract_metric_filter_constraints(layer, request.get("metrics") or []):
        add(item)

    # 2. Categorical and entity filters carried in the merged structured request.
    categorical_values = load_categorical_values(layer, index, db_path)
    value_to_dims: dict[str, list[Dimension]] = {}
    for dim in layer.dimensions:
        if not dim.resolvable:
            continue
        for val in index.get(dim.name):
            value_to_dims.setdefault(val.casefold(), []).append(dim)
    resolved_dim_keys = {
        (dim.table, dim.column)
        for raw_val in (resolved_entities or {}).values()
        for dim in value_to_dims.get(str(raw_val).casefold(), [])
    }
    for key, raw_value in (request.get("filters") or {}).items():
        dim = find_dimension_for_key(layer, str(key))
        if dim is None:
            continue
        if (dim.table, dim.column) in resolved_dim_keys:
            continue
        if dim.column.lower() in {layer.time_column.lower(), "date"}:
            continue
        if isinstance(raw_value, (list, tuple, dict, bool)) or raw_value is None:
            continue
        value = str(raw_value).strip()
        if not value:
            continue
        exact_val = value
        if dim.resolvable:
            matched = next(
                (v for v in index.get(dim.name) if v.casefold() == value.casefold()),
                None,
            )
            if matched is None:
                continue
            exact_val = matched
        if dim.table == layer.time_table:
            add(
                {
                    "kind": "categorical",
                    "sql_predicate": f"{dim.table}.{dim.column} = '{exact_val}'",
                    "label": f"{dim.name}={exact_val}",
                    "table": dim.table,
                    "column": dim.column,
                    "value": exact_val,
                }
            )
        else:
            if role == "both":
                continue
            target_dim = _find_dimension_for_role(layer, dim, role)
            join_note = f" (JOIN {target_dim.join_on})" if target_dim.join_on else ""
            add(
                {
                    "kind": "entity",
                    "sql_predicate": (
                        f"{target_dim.table}.{target_dim.column} = '{exact_val}'{join_note}"
                    ),
                    "label": f"{target_dim.name}={exact_val}",
                    "table": target_dim.table,
                    "column": target_dim.column,
                    "value": exact_val,
                    "role": role,
                    "join_on": target_dim.join_on,
                }
            )

    # 3. Resolved entities (carried from prior turn or newly resolved).
    for raw_val in resolved_entities.values():
        dims = value_to_dims.get(str(raw_val).casefold())
        if not dims:
            continue
        dims_sorted = sorted(
            dims,
            key=lambda d: (
                0 if d.table == layer.time_table else 1,
                -d.priority,
            ),
        )
        base_dim = dims_sorted[0]
        exact_val = next(
            (v for v in index.get(base_dim.name) if v.casefold() == str(raw_val).casefold()),
            str(raw_val),
        )
        if base_dim.table == layer.time_table:
            add(
                {
                    "kind": "categorical",
                    "sql_predicate": f"{base_dim.table}.{base_dim.column} = '{exact_val}'",
                    "label": f"{base_dim.name}={exact_val}",
                    "table": base_dim.table,
                    "column": base_dim.column,
                    "value": exact_val,
                }
            )
        else:
            if role == "both":
                continue
            target_dim = _find_dimension_for_role(layer, base_dim, role)
            join_note = f" (JOIN {target_dim.join_on})" if target_dim.join_on else ""
            add(
                {
                    "kind": "entity",
                    "sql_predicate": (
                        f"{target_dim.table}.{target_dim.column} = '{exact_val}'{join_note}"
                    ),
                    "label": f"{target_dim.name}={exact_val}",
                    "table": target_dim.table,
                    "column": target_dim.column,
                    "value": exact_val,
                    "role": role,
                    "join_on": target_dim.join_on,
                }
            )

    # 4. Requested dimension breakdowns.
    skip_cols = {layer.time_column.lower(), "date"};
    for dim_name in request.get("dimensions") or []:
        dim = next((d for d in layer.dimensions if d.name == dim_name), None)
        if dim is None:
            continue
        if (
            dim.role == "end"
            or dim.column.lower() in skip_cols
            or dim.value_pattern
        ):
            continue
        add(
            {
                "kind": "breakdown",
                "table": dim.table,
                "column": dim.column,
                "label": f"group_by={dim.table}.{dim.column}",
                "sql_predicate": (
                    f"SELECT {dim.table}.{dim.column} ... GROUP BY {dim.table}.{dim.column}"
                ),
            }
        )

    # 5. Requested time grain breakdown.
    time_grain = str(request.get("time_grain") or "").lower()
    if time_grain:
        tc = _time_breakdown_for_grain(layer, time_grain)
        if tc is not None:
            add(tc)

    # 6. Superlative, if explicitly present in the canonical request.
    sup = extract_superlative_constraint(str(request.get("question") or ""))
    if sup is not None:
        add(sup)

    return role, constraints, categorical_values


def required_tables_for_request(
    layer: SemanticLayer,
    parsed: dict[str, Any] | None,
    resolved_entities: dict[str, Any] | None,
    constraints: list[dict[str, Any]] | None,
) -> set[str]:
    """Return tables needed by metrics, dimensions, filters, and required join paths."""
    parsed = parsed or {}
    needed: set[str] = set()
    for mname in parsed.get("metrics") or []:
        metric = layer.metric(str(mname))
        if metric is not None:
            needed.add(metric.table)
    for dname in parsed.get("dimensions") or []:
        dim = next((d for d in layer.dimensions if d.name == str(dname)), None)
        if dim is not None:
            needed.add(dim.table)
    for key in (parsed.get("filters") or {}):
        dim = find_dimension_for_key(layer, str(key))
        if dim is not None:
            needed.add(dim.table)
    for constraint in constraints or []:
        table = constraint.get("table")
        if table:
            needed.add(str(table))
    if not needed:
        needed.add(layer.time_table)

    adjacency: dict[str, list[tuple[str, Any]]] = {t.name: [] for t in layer.tables}
    for join in layer.joins:
        lt = join.left.split(".", 1)[0]
        rt = join.right.split(".", 1)[0]
        if lt in adjacency and rt in adjacency:
            adjacency[lt].append((rt, join))
            adjacency[rt].append((lt, join))

    def path_nodes(start: str, goal: str) -> set[str]:
        if start == goal:
            return {start}
        queue = [start]
        parent: dict[str, str | None] = {start: None}
        while queue:
            current = queue.pop(0)
            for neighbor, _ in adjacency.get(current, []):
                if neighbor in parent:
                    continue
                parent[neighbor] = current
                if neighbor == goal:
                    nodes = {goal}
                    node: str | None = goal
                    while node is not None:
                        nodes.add(node)
                        node = parent[node]
                    return nodes
                queue.append(neighbor)
        return set()

    base = sorted(needed)
    extra: set[str] = set()
    for i, left in enumerate(base):
        for right in base[i + 1 :]:
            extra.update(path_nodes(left, right))
    return needed | extra


def resolve_constraints(
    question: str,
    resolved_entities: dict[str, str],
    layer: SemanticLayer,
    index: EntityIndex,
    *,
    parsed: dict[str, Any] | None = None,
    db_path: str | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, list[str]]]:
    """Return (entity_role, required_constraints, categorical_values)."""
    role = detect_entity_role(question, layer)
    constraints: list[dict[str, Any]] = []
    seen_preds: set[str] = set()

    def add(item: dict[str, Any]) -> None:
        key = item["sql_predicate"]
        if key not in seen_preds:
            seen_preds.add(key)
            constraints.append(item)

    # 1. Time constraints
    for tc in extract_time_constraints(question, layer, parsed, db_path=db_path):
        add(tc)
    for mc in extract_metric_filter_constraints(
        layer, (parsed or {}).get("metrics") or []
    ):
        add(mc)

    # Build lookup: exact value (casefolded) -> Dimension (preferring resolvable)
    value_to_dims: dict[str, list[Dimension]] = {}
    for dim in layer.dimensions:
        if not dim.resolvable:
            continue
        for val in index.get(dim.name):
            value_to_dims.setdefault(val.casefold(), []).append(dim)

    categorical_values = load_categorical_values(layer, index, db_path)
    requested_metrics = [
        m for m in ((parsed or {}).get("metrics") or []) if layer.metric(str(m)) is not None
    ]
    metric_units = {
        str(layer.metric(str(name)).unit).casefold()
        for name in requested_metrics
        if layer.metric(str(name)).unit
    }

    def is_unit_only(value: str) -> bool:
        if value.casefold() not in metric_units:
            return False
        escaped = re.escape(value)
        return not re.search(
            rf"\b(?:for|from|with|by|currency)\s+{escaped}\b"
            rf"|\b{escaped}\s+(?:transactions|orders|sales|purchases)\b",
            question,
            re.IGNORECASE,
        )

    # 2. Entity & categorical constraints from resolved_entities
    for raw_val in resolved_entities.values():
        dims = value_to_dims.get(str(raw_val).casefold())
        if not dims:
            continue
        if is_unit_only(str(raw_val)):
            continue
        # Prefer exact match on table == time_table (categorical) or neighborhood over station when both match
        dims_sorted = sorted(
            dims,
            key=lambda d: (
                0 if d.table == layer.time_table else 1,
                -d.priority,
            ),
        )
        base_dim = dims_sorted[0]
        # Retrieve exact stored casing from index
        exact_val = next(
            (v for v in index.get(base_dim.name) if v.casefold() == str(raw_val).casefold()),
            str(raw_val),
        )
        if base_dim.table == layer.time_table:
            add(
                {
                    "kind": "categorical",
                    "sql_predicate": f"{base_dim.table}.{base_dim.column} = '{exact_val}'",
                    "label": f"{base_dim.name}={exact_val}",
                    "table": base_dim.table,
                    "column": base_dim.column,
                    "value": exact_val,
                }
            )
        else:
            # Skip forcing a single role when the question references both start and end
            if role == "both":
                continue
            target_dim = _find_dimension_for_role(layer, base_dim, role)
            join_note = f" (JOIN {target_dim.join_on})" if target_dim.join_on else ""
            add(
                {
                    "kind": "entity",
                    "sql_predicate": f"{target_dim.table}.{target_dim.column} = '{exact_val}'{join_note}",
                    "label": f"{target_dim.name}={exact_val}",
                    "table": target_dim.table,
                    "column": target_dim.column,
                    "value": exact_val,
                    "role": role,
                    "join_on": target_dim.join_on,
                }
            )

    # 3. Direct categorical word check (in case match skipped a word like 'casual'/'member')
    q_tokens = set(re.findall(r"[A-Za-z0-9_]+", question.casefold()))
    for fq, distinct in categorical_values.items():
        tbl, col = fq.split(".", 1)
        for val in distinct:
            if val.casefold() in q_tokens and not is_unit_only(val):
                add(
                    {
                        "kind": "categorical",
                        "sql_predicate": f"{tbl}.{col} = '{val}'",
                        "label": f"{col}={val}",
                        "table": tbl,
                        "column": col,
                        "value": val,
                    }
                )

    # 4. Station/entity ID check (e.g. 's001')
    for id_c in _value_matches_id_column(question, layer, role, db_path):
        add(id_c)

    # 5. Breakdown projection/grouping constraints (skip when 'which' is just a scalar? no, handled cleanly)
    for bc in extract_breakdown_constraints(question, layer, parsed):
        add(bc)
    for tbc in extract_time_breakdown_constraint(question, layer):
        add(tbc)

    # 6. Superlative ORDER BY + LIMIT constraint
    sup = extract_superlative_constraint(question)
    if sup is not None:
        add(sup)

    return role, constraints, categorical_values
