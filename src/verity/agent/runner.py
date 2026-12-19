"""Convenience entry point for running one question through the agent graph."""
from __future__ import annotations

from typing import Any

from verity.agent.graph import build_graph


def run_question(
    question: str,
    thread_id: str = "default",
    *,
    graph: Any | None = None,
) -> dict[str, Any]:
    """Run one question through the graph and return the resulting state."""
    compiled = graph or build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    return dict(compiled.invoke({"question": question}, config=config))
