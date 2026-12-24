"""Cached entity index built from resolvable semantic-layer dimensions."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verity.config import settings
from verity.db.connection import connect_readonly, execute_readonly
from verity.semantic.schema import SemanticLayer
from verity.sql.validator import validate_sql


@dataclass(frozen=True)
class EntityIndex:
    dataset: str
    db_mtime_ns: int
    values: dict[str, list[str]] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, dict[str, str]] = field(default_factory=dict)

    def get(self, dimension: str, default: list[str] | None = None) -> list[str]:
        return self.values.get(dimension, default if default is not None else [])

    def dimensions(self) -> list[str]:
        return list(self.values)

    def all_values(self) -> list[tuple[str, str]]:
        return [
            (dimension, value)
            for dimension, values in self.values.items()
            for value in values
        ]

    @property
    def values_by_dimension(self) -> dict[str, list[str]]:
        return self.values

    def __contains__(self, dimension: object) -> bool:
        return dimension in self.values


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _resolvable_dimensions(layer: SemanticLayer) -> list[Any]:
    return [d for d in layer.dimensions if d.resolvable]


def _cache_path(layer_name: str, cache_dir: str | Path | None = None) -> Path:
    directory = Path(cache_dir) if cache_dir is not None else Path(settings.entity_index_cache_dir)
    return directory / f"{layer_name}.json"


def _expected_sources(layer: SemanticLayer) -> dict[str, str]:
    return {
        d.name: f"{d.table}.{d.column}"
        for d in _resolvable_dimensions(layer)
    }


def _expected_aliases(layer: SemanticLayer) -> dict[str, dict[str, str]]:
    return {
        d.name: {str(alias): str(target) for alias, target in d.aliases.items()}
        for d in _resolvable_dimensions(layer)
    }


def _read_cache(
    path: Path,
    *,
    dataset: str,
    db_mtime_ns: int,
    sources: dict[str, str],
    aliases: dict[str, dict[str, str]],
) -> EntityIndex | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("dataset") != dataset:
            return None
        if int(raw.get("db_mtime_ns", -1)) != db_mtime_ns:
            return None
        if raw.get("sources") != sources:
            return None
        if raw.get("aliases") != aliases:
            return None
        values = raw.get("values")
        if not isinstance(values, dict):
            return None
        parsed: dict[str, list[str]] = {}
        for dimension in sources:
            items = values.get(dimension)
            if not isinstance(items, list):
                return None
            parsed[dimension] = [str(v) for v in items]
        return EntityIndex(
            dataset=dataset,
            db_mtime_ns=db_mtime_ns,
            values=parsed,
            sources=sources,
            aliases=aliases,
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _write_cache(path: Path, index: EntityIndex) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": index.dataset,
        "db_mtime_ns": index.db_mtime_ns,
        "sources": index.sources,
        "aliases": index.aliases,
        "values": index.values,
    }
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _query_dimension(
    con: Any,
    layer: SemanticLayer,
    table: str,
    column: str,
) -> list[str]:
    table_sql = _quote_identifier(table)
    column_sql = _quote_identifier(column)
    sql = (
        f"SELECT DISTINCT CAST({column_sql} AS VARCHAR) AS value "
        f"FROM {table_sql} WHERE {column_sql} IS NOT NULL ORDER BY 1"
    )
    validated = validate_sql(
        sql,
        layer.table_names(),
        max_rows=settings.entity_index_max_rows,
    )
    if not validated.ok:
        raise ValueError(f"invalid entity-index query: {'; '.join(validated.errors)}")
    rows = execute_readonly(
        con,
        validated.sql,
        max_rows=settings.entity_index_max_rows,
    )
    return [str(row["value"]) for row in rows if row.get("value") is not None]


def build_entity_index(
    layer: SemanticLayer,
    db_path: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    force_rebuild: bool = False,
) -> EntityIndex:
    """Load or build the distinct-value index for all resolvable dimensions."""
    path = Path(db_path) if db_path is not None else Path(settings.db_path)
    mtime_ns = path.stat().st_mtime_ns
    sources = _expected_sources(layer)
    aliases = _expected_aliases(layer)
    cache = _cache_path(layer.name, cache_dir)

    if use_cache and not force_rebuild:
        cached = _read_cache(
            cache,
            dataset=layer.name,
            db_mtime_ns=mtime_ns,
            sources=sources,
            aliases=aliases,
        )
        if cached is not None:
            return cached

    con = connect_readonly(str(path))
    try:
        values = {
            dimension.name: _query_dimension(
                con,
                layer,
                dimension.table,
                dimension.column,
            )
            for dimension in _resolvable_dimensions(layer)
        }
    finally:
        con.close()

    index = EntityIndex(
        dataset=layer.name,
        db_mtime_ns=mtime_ns,
        values=values,
        sources=sources,
        aliases=aliases,
    )
    if use_cache:
        _write_cache(cache, index)
    return index
