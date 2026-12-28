"""Pure-code mention scanning for entity values and metric/dimension synonyms."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from verity.config import settings
from verity.resolve.index import EntityIndex
from verity.resolve.resolver import (
    NormalizedToken,
    normalize_tokens,
    normalize_with_origins,
    resolve,
)
from verity.semantic.schema import SemanticLayer

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

_QUERY_WORDS = {
    "a", "about", "above", "across", "after", "all", "also", "an", "and", "any", "are",
    "around", "as", "at", "avg", "average", "be", "before", "below", "between", "bottom",
    "breakdown", "but", "by", "can", "chart", "compare", "comparison", "completed", "count",
    "daily",
    "dashboard", "data", "date", "dates", "day", "days", "did", "difference", "different",
    "distribution", "do", "does", "drop", "dropped", "during", "each", "end", "ended", "ends",
    "evening", "fall", "fell", "fewer", "find", "for", "from", "give", "grand", "graph", "greater",
    "group", "grouped", "has", "have", "highest", "holiday", "holidays", "hour", "hours",
    "how", "in", "increase", "insight", "insights", "is", "it", "its", "january", "february",
    "march", "april", "may", "june", "july", "august", "september", "october", "november",
    "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "last", "least", "less", "list", "logged", "lowest", "made", "many", "max", "maximum", "me",
    "mean", "min",
    "minimum", "minute", "minutes", "month", "monthly", "months", "more", "morning", "most",
    "much", "near", "night", "number", "of", "on", "only", "or", "over", "overall", "past",
    "pattern",
    "peak", "per", "placed", "please", "plot", "precip", "precipitation", "quarter", "rain",
    "rainy",
    "range", "recommendation", "recommendations", "recent", "recorded", "rise", "seasonal",
    "show", "since", "sold",
    "some", "spike", "spring", "start", "started", "starts", "sum", "summary", "summer",
    "table", "taken", "tell", "temp", "temperature", "than", "that", "the", "their", "them",
    "there",
    "these", "this", "those", "time", "to", "top", "total", "trend", "under", "until", "versus",
    "vs", "was", "weather", "week", "weekday", "weekend", "weekends", "weekly", "weeks", "well",
    "were", "wet", "what", "when", "where", "which", "who", "why", "winter", "with", "without",
    "year", "yearly", "years", "dry",
}
_STREET_WORDS = {
    "st", "street", "ave", "avenue", "av", "blvd", "boulevard", "rd", "road", "pl", "place",
    "sq", "square", "dr", "drive", "ln", "lane", "pkwy", "parkway", "ter", "terrace", "ct",
    "court", "hwy", "highway",
}
_GENERIC_WORDS = _QUERY_WORDS | _STREET_WORDS


class Mention(BaseModel):
    text: str = Field(min_length=1)
    dimension_hint: str | None = None
    kind: Literal["entity", "metric", "dimension"] = "entity"


class MentionList(BaseModel):
    mentions: list[Mention] = Field(default_factory=list)


@dataclass(frozen=True)
class ScannedMention:
    text: str
    dimension_hint: str | None = None
    kind: Literal["entity", "metric", "dimension"] = "entity"
    canonical: str | None = None


@dataclass(frozen=True)
class CodeScan:
    mentions: list[ScannedMention]
    complete: bool
    covered_origins: frozenset[int]


@dataclass(frozen=True)
class _Alias:
    normalized: tuple[str, ...]
    kind: Literal["metric", "dimension", "entity"]
    canonical: str
    dimension_hint: str | None


def _plural_variants(phrase: str) -> set[str]:
    variants = {phrase}
    lower = phrase.strip().lower()
    if lower.endswith("s") and len(lower) > 3:
        variants.add(lower[:-1])
    elif lower and len(lower) > 2:
        variants.add(lower + "s")
    words = lower.split()
    if words:
        last = words[-1]
        if last.endswith("s") and len(last) > 3:
            variants.add(" ".join([*words[:-1], last[:-1]]))
        elif last and len(last) > 2:
            variants.add(" ".join([*words[:-1], last + "s"]))
    return variants


def _layer_aliases(layer: SemanticLayer) -> list[_Alias]:
    entries: dict[tuple[tuple[str, ...], str, str], _Alias] = {}
    for metric in layer.metrics:
        for form in [metric.name, *metric.synonyms]:
            for variant in _plural_variants(form):
                tokens = tuple(normalize_tokens(variant))
                if tokens:
                    entries[(tokens, "metric", metric.name)] = _Alias(
                        normalized=tokens,
                        kind="metric",
                        canonical=metric.name,
                        dimension_hint=None,
                    )
    for dimension in layer.dimensions:
        for form in [dimension.name, *dimension.synonyms]:
            for variant in _plural_variants(form):
                tokens = tuple(normalize_tokens(variant))
                if tokens:
                    entries[(tokens, "dimension", dimension.name)] = _Alias(
                        normalized=tokens,
                        kind="dimension",
                        canonical=dimension.name,
                        dimension_hint=dimension.name,
                    )
        for alias_text, target in dimension.aliases.items():
            tokens = tuple(normalize_tokens(alias_text))
            if tokens:
                entries[(tokens, "entity", str(target))] = _Alias(
                    normalized=tokens,
                    kind="entity",
                    canonical=str(target),
                    dimension_hint=dimension.name,
                )
    return sorted(
        entries.values(),
        key=lambda a: (-len(a.normalized), a.canonical, a.kind),
    )


def _find_ranges(
    tokens: list[NormalizedToken],
    pattern: tuple[str, ...],
) -> list[tuple[int, int]]:
    if not pattern:
        return []
    width = len(pattern)
    matches = []
    for start in range(len(tokens) - width + 1):
        window = tokens[start : start + width]
        if tuple(token.text for token in window) == pattern:
            matches.append((start, start + width - 1))
    return matches


def _original_words(question: str, word_spans: list[tuple[int, int]]) -> list[str]:
    return [question[start:end] for start, end in word_spans]


def _expanded_origin_bounds(
    question: str,
    word_spans: list[tuple[int, int]],
    tokens: list[NormalizedToken],
    start_index: int,
    end_index: int,
) -> tuple[int, int]:
    start = tokens[start_index].start
    end = tokens[end_index].end
    originals = _original_words(question, word_spans)
    while end + 1 < len(originals) and originals[end + 1].lower() in _STREET_WORDS:
        end += 1
    while start - 1 >= 0 and originals[start - 1].lower() in _STREET_WORDS:
        start -= 1
    return start, end


def _span_origins(
    question: str,
    word_spans: list[tuple[int, int]],
    tokens: list[NormalizedToken],
    start_index: int,
    end_index: int,
) -> range:
    start, end = _expanded_origin_bounds(
        question, word_spans, tokens, start_index, end_index
    )
    return range(start, end + 1)


def _slice_text(
    question: str,
    word_spans: list[tuple[int, int]],
    tokens: list[NormalizedToken],
    start_index: int,
    end_index: int,
) -> str:
    start_origin, end_origin = _expanded_origin_bounds(
        question, word_spans, tokens, start_index, end_index
    )
    start_char = word_spans[start_origin][0]
    end_char = word_spans[end_origin][1]
    return question[start_char:end_char].strip()


def _all_token_origins_covered(
    tokens: list[NormalizedToken],
    start_index: int,
    end_index: int,
    covered: set[int],
) -> bool:
    for token in tokens[start_index : end_index + 1]:
        if not set(range(token.start, token.end + 1)).issubset(covered):
            return False
    return True


def _any_token_origin_covered(
    tokens: list[NormalizedToken],
    start_index: int,
    end_index: int,
    covered: set[int],
) -> bool:
    for token in tokens[start_index : end_index + 1]:
        if set(range(token.start, token.end + 1)) & covered:
            return True
    return False


def _leftover_words(
    question: str,
    covered: set[int],
) -> list[str]:
    words = [m.group(0) for m in _WORD_RE.finditer(question)]
    leftovers = []
    for index, word in enumerate(words):
        if index in covered:
            continue
        lower = word.lower()
        if lower in _GENERIC_WORDS:
            continue
        if word.isdigit() or re.fullmatch(r"\d+(?:st|nd|rd|th)?", lower):
            continue
        leftovers.append(word)
    return leftovers


def scan_question(
    question: str,
    index: EntityIndex,
    layer: SemanticLayer,
) -> CodeScan:
    """Scan a question for known entity values and metric/dimension synonyms."""
    word_spans = [(m.start(), m.end()) for m in _WORD_RE.finditer(question)]
    _, q_tokens = normalize_with_origins(question)
    mentions: list[ScannedMention] = []
    covered: set[int] = set()

    value_entries: list[
        tuple[int, int, str, str, tuple[str, ...]]
    ] = []
    question_cf = question.casefold()
    for dimension, values in index.values.items():
        for value in values:
            normalized = tuple(normalize_tokens(value))
            if not normalized:
                continue
            original_hit = value.casefold() in question_cf
            priority = 0 if original_hit else 1
            value_entries.append((priority, -len(normalized), value, dimension, normalized))
        for alias_text, target in index.aliases.get(dimension, {}).items():
            normalized = tuple(normalize_tokens(alias_text))
            if not normalized:
                continue
            original_hit = str(alias_text).casefold() in question_cf
            priority = 0 if original_hit else 1
            value_entries.append(
                (priority, -len(normalized), str(target), dimension, normalized)
            )
    value_entries.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    for _, _, value, dimension, normalized in value_entries:
        for start_i, end_i in _find_ranges(q_tokens, normalized):
            if _all_token_origins_covered(q_tokens, start_i, end_i, covered):
                continue
            origins = set(_span_origins(question, word_spans, q_tokens, start_i, end_i))
            text = _slice_text(question, word_spans, q_tokens, start_i, end_i)
            mentions.append(
                ScannedMention(
                    text=text,
                    dimension_hint=dimension,
                    kind="entity",
                    canonical=value,
                )
            )
            covered.update(origins)

    for alias in _layer_aliases(layer):
        if alias.kind == "entity":
            continue
        for start_i, end_i in _find_ranges(q_tokens, alias.normalized):
            if _all_token_origins_covered(q_tokens, start_i, end_i, covered):
                continue
            text = _slice_text(question, word_spans, q_tokens, start_i, end_i)
            mentions.append(
                ScannedMention(
                    text=text,
                    dimension_hint=alias.dimension_hint,
                    kind=alias.kind,
                    canonical=alias.canonical,
                )
            )
            covered.update(_span_origins(question, word_spans, q_tokens, start_i, end_i))

    if q_tokens:
        windows: list[tuple[int, int]] = []
        for width in range(min(6, len(q_tokens)), 0, -1):
            for start_i in range(len(q_tokens) - width + 1):
                end_i = start_i + width - 1
                windows.append((start_i, end_i))
        for start_i, end_i in windows:
            window_tokens = q_tokens[start_i : end_i + 1]
            words = [token.text for token in window_tokens]
            if any(word in _GENERIC_WORDS for word in words):
                continue
            if len(window_tokens) == 1 and len(words[0]) < 4:
                continue
            if _any_token_origin_covered(q_tokens, start_i, end_i, covered):
                continue
            candidates = resolve(
                " ".join(words),
                index=index,
                top_k=1,
            )
            if not candidates or candidates[0].score < settings.entity_auto_accept_score:
                continue
            top = candidates[0]
            origins = set(_span_origins(question, word_spans, q_tokens, start_i, end_i))
            if origins.issubset(covered):
                continue
            text = _slice_text(question, word_spans, q_tokens, start_i, end_i)
            mentions.append(
                ScannedMention(
                    text=text,
                    dimension_hint=top.dimension,
                    kind="entity",
                    canonical=None,
                )
            )
            covered.update(origins)

    leftovers = _leftover_words(question, covered)
    complete = bool(mentions) and not leftovers
    return CodeScan(
        mentions=mentions,
        complete=complete,
        covered_origins=frozenset(covered),
    )


def dedupe_scanned(mentions: list[ScannedMention]) -> list[ScannedMention]:
    seen: set[tuple[str, str | None, str]] = set()
    unique: list[ScannedMention] = []
    for mention in mentions:
        key = (mention.text.strip().casefold(), mention.dimension_hint, mention.kind)
        if key in seen:
            continue
        seen.add(key)
        unique.append(mention)
    return unique
