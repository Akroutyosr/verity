"""Entity resolution: cached dimension index and fuzzy candidate lookup."""
from verity.resolve.index import EntityIndex, build_entity_index
from verity.resolve.resolver import Candidate, Resolver, normalize_text, resolve

__all__ = [
    "Candidate",
    "EntityIndex",
    "Resolver",
    "build_entity_index",
    "normalize_text",
    "resolve",
]
