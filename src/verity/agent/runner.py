"""Convenience entry point for running one question through the agent graph."""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from verity.agent.graph import build_graph
from verity.config import settings


@contextmanager
def _sqlite_saver(path: str | Path | None = None) -> Iterator[SqliteSaver]:
    target = str(path or settings.checkpoint_path)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(target) as saver:
        saver.setup()
        yield saver


def pending_interrupt(state: dict[str, Any]) -> dict[str, Any] | None:
    """Return the pending interrupt payload, if the graph paused for clarification."""
    interrupts = state.get("__interrupt__") or []
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    return value if isinstance(value, dict) else {"question": str(value), "options": [], "kind": "clarify"}


def run_question(
    question: str,
    thread_id: str = "default",
    *,
    graph: Any | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run one question through the graph and return the resulting state."""
    config = {"configurable": {"thread_id": thread_id}}
    if graph is not None:
        return dict(
            graph.invoke(
                {"question": question, "question_started_at": time.monotonic()},
                config=config,
            )
        )
    with _sqlite_saver(checkpoint_path) as saver:
        compiled = build_graph(checkpointer=saver)
        return dict(
            compiled.invoke(
                {"question": question, "question_started_at": time.monotonic()},
                config=config,
            )
        )


def resume_question(
    answer: str,
    thread_id: str,
    *,
    graph: Any | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Resume a paused thread with the human's clarification answer."""
    config = {"configurable": {"thread_id": thread_id}}
    command = Command(resume=answer)
    if graph is not None:
        return dict(graph.invoke(command, config=config))
    with _sqlite_saver(checkpoint_path) as saver:
        compiled = build_graph(checkpointer=saver)
        return dict(compiled.invoke(command, config=config))
