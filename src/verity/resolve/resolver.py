"""Fuzzy entity resolver for semantic-layer dimension values."""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz

from verity.config import settings
from verity.resolve.index import EntityIndex, build_entity_index
from verity.semantic.loader import load_semantic_layer

embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ORDINAL_RE = re.compile(r"^(\d+)(?:st|nd|rd|th)$")
_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "first": "1",
    "two": "2",
    "second": "2",
    "three": "3",
    "third": "3",
    "four": "4",
    "fourth": "4",
    "five": "5",
    "fifth": "5",
    "six": "6",
    "sixth": "6",
    "seven": "7",
    "seventh": "7",
    "eight": "8",
    "eighth": "8",
    "nine": "9",
    "ninth": "9",
    "ten": "10",
    "tenth": "10",
    "eleven": "11",
    "eleventh": "11",
    "twelve": "12",
    "twelfth": "12",
    "thirteen": "13",
    "thirteenth": "13",
    "fourteen": "14",
    "fourteenth": "14",
    "fifteen": "15",
    "fifteenth": "15",
    "sixteen": "16",
    "sixteenth": "16",
    "seventeen": "17",
    "seventeenth": "17",
    "eighteen": "18",
    "eighteenth": "18",
    "nineteen": "19",
    "nineteenth": "19",
    "twenty": "20",
    "twentieth": "20",
    "thirty": "30",
    "thirtieth": "30",
    "forty": "40",
    "fortieth": "40",
    "fifty": "50",
    "fiftieth": "50",
    "sixty": "60",
    "seventieth": "70",
    "seventy": "70",
    "eighty": "80",
    "eightieth": "80",
    "ninety": "90",
    "ninetieth": "90",
}
_ABBREVIATIONS: dict[str, str] = {
    "street": "st",
    "avenue": "ave",
    "av": "ave",
    "boulevard": "blvd",
    "place": "pl",
    "square": "sq",
    "road": "rd",
    "drive": "dr",
    "lane": "ln",
    "parkway": "pkwy",
    "terrace": "ter",
    "court": "ct",
    "highway": "hwy",
    "west": "w",
    "east": "e",
    "north": "n",
    "south": "s",
    "bway": "broadway",
}
_DROP_TOKENS = {
    "st",
    "ave",
    "blvd",
    "pl",
    "sq",
    "rd",
    "dr",
    "ln",
    "pkwy",
    "ter",
    "ct",
    "hwy",
    "and",
    "the",
    "of",
    "at",
}
_TENS = {"20", "30", "40", "50", "60", "70", "80", "90"}


@dataclass(frozen=True)
class Candidate:
    value: str
    score: float
    dimension: str
    match_type: str = "fuzzy"

    @property
    def text(self) -> str:
        return self.value


@dataclass(frozen=True)
class NormalizedToken:
    text: str
    start: int
    end: int


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize_token(token: str) -> list[str]:
    token = _strip_accents(token).casefold()
    if token in _NUMBER_WORDS:
        return [_NUMBER_WORDS[token]]
    if token in _ABBREVIATIONS:
        token = _ABBREVIATIONS[token]
    ordinal = _ORDINAL_RE.match(token)
    if ordinal:
        return [ordinal.group(1)]
    if any(ch.isdigit() for ch in token) and any(ch.isalpha() for ch in token):
        parts = re.findall(r"[a-z]+|\d+", token)
        normalized: list[str] = []
        for part in parts:
            normalized.extend(_normalize_token(part))
        return normalized
    return [token]


def normalize_with_origins(text: str) -> tuple[list[str], list[NormalizedToken]]:
    originals = _WORD_RE.findall(text)
    expanded: list[tuple[str, int]] = []
    for index, raw in enumerate(originals):
        for token in _normalize_token(raw):
            if token and token not in _DROP_TOKENS:
                expanded.append((token, index))

    combined: list[NormalizedToken] = []
    i = 0
    while i < len(expanded):
        token, origin = expanded[i]
        if (
            i + 1 < len(expanded)
            and token in _TENS
            and expanded[i + 1][0].isdigit()
            and 1 <= int(expanded[i + 1][0]) <= 9
        ):
            combined.append(
                NormalizedToken(
                    text=str(int(token) + int(expanded[i + 1][0])),
                    start=origin,
                    end=expanded[i + 1][1],
                )
            )
            i += 2
        else:
            combined.append(NormalizedToken(text=token, start=origin, end=origin))
            i += 1
    return originals, combined


def normalize_tokens(text: str) -> list[str]:
    return [token.text for token in normalize_with_origins(text)[1]]


def normalize_text(text: str) -> str:
    return " ".join(normalize_tokens(text))


@lru_cache(maxsize=1)
def _cached_default_index(layer_path: str, db_path: str, mtime_ns: int) -> EntityIndex:
    layer = load_semantic_layer(layer_path)
    return build_entity_index(layer, db_path)


def default_index() -> EntityIndex:
    db_path = Path(settings.db_path)
    mtime_ns = db_path.stat().st_mtime_ns
    return _cached_default_index(
        str(Path(settings.semantic_layer).resolve()),
        str(db_path.resolve()),
        mtime_ns,
    )


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _embedding_second_pass(
    mention: str,
    candidates: list[Candidate],
    embed: embedder,
) -> list[Candidate]:
    if not candidates:
        return candidates
    texts = [mention, *[c.value for c in candidates]]
    vectors = list(embed(texts))
    if len(vectors) != len(texts):
        return candidates
    mention_vector = vectors[0]
    boosted = []
    for candidate, vector in zip(candidates, vectors[1:], strict=False):
        similarity = max(0.0, _cosine(mention_vector, vector))
        score = max(candidate.score, round(similarity * 100.0, 2))
        match_type = "embedding" if score > candidate.score else candidate.match_type
        boosted.append(
            Candidate(
                value=candidate.value,
                score=score,
                dimension=candidate.dimension,
                match_type=match_type,
            )
        )
    rank = {"exact": 3, "normalized_exact": 2, "embedding": 1, "fuzzy": 0}
    return sorted(
        boosted,
        key=lambda c: (-c.score, -rank.get(c.match_type, 0), c.value),
    )


def resolve(
    mention: str,
    dimension_hint: str | None = None,
    *,
    index: EntityIndex | None = None,
    top_k: int | None = None,
    use_embeddings: bool | None = None,
    embed: embedder | None = None,
) -> list[Candidate]:
    """Return the top candidates for a mention, ranked by score."""
    mention = mention.strip()
    if not mention:
        return []
    entity_index = index or default_index()
    k = top_k if top_k is not None else settings.entity_top_k

    if dimension_hint and dimension_hint in entity_index.values:
        dimensions = [dimension_hint]
    else:
        dimensions = list(entity_index.values)

    normalized_mention = normalize_text(mention)
    casefolded_mention = " ".join(mention.casefold().split())
    rank = {"exact": 3, "normalized_exact": 2, "fuzzy": 0}
    candidates: list[Candidate] = []

    for dimension in dimensions:
        values = entity_index.values.get(dimension, [])
        for alias_text, target in entity_index.aliases.get(dimension, {}).items():
            if normalized_mention and normalized_mention == normalize_text(alias_text):
                canonical = next(
                    (v for v in values if v.casefold() == str(target).casefold()),
                    str(target),
                )
                candidates.append(Candidate(canonical, 100.0, dimension, "normalized_exact"))
                break
        for value in values:
            casefolded_value = " ".join(value.casefold().split())
            normalized_value = normalize_text(value)
            if casefolded_mention == casefolded_value:
                candidates.append(Candidate(value, 100.0, dimension, "exact"))
                continue
            if normalized_mention and normalized_mention == normalized_value:
                if not any(
                    c.dimension == dimension and c.value == value
                    for c in candidates
                ):
                    candidates.append(
                        Candidate(value, 100.0, dimension, "normalized_exact")
                    )
                continue
            if not normalized_mention or not normalized_value:
                continue
            score = round(float(fuzz.token_set_ratio(normalized_mention, normalized_value)), 2)
            candidates.append(Candidate(value, score, dimension, "fuzzy"))

    candidates.sort(key=lambda c: (-c.score, -rank.get(c.match_type, 0), c.value))

    embeddings_on = (
        settings.entity_use_embeddings if use_embeddings is None else use_embeddings
    )
    if embeddings_on and embed is not None and candidates:
        candidates = _embedding_second_pass(mention, candidates, embed)

    return candidates[:k]


class Resolver:
    """Small object wrapper so callers can reuse a prebuilt entity index."""

    def __init__(
        self,
        index: EntityIndex | None = None,
        *,
        use_embeddings: bool | None = None,
        embed: embedder | None = None,
    ):
        self.index = index or default_index()
        self.use_embeddings = use_embeddings
        self.embed = embed

    def resolve(
        self,
        mention: str,
        dimension_hint: str | None = None,
        *,
        top_k: int | None = None,
    ) -> list[Candidate]:
        return resolve(
            mention,
            dimension_hint,
            index=self.index,
            top_k=top_k,
            use_embeddings=self.use_embeddings,
            embed=self.embed,
        )

    def __call__(self, mention: str, dimension_hint: str | None = None) -> list[Candidate]:
        return self.resolve(mention, dimension_hint)
