"""Graph wiring. Start with the QA graph; the dashboard fan-out graph is added in Step 7."""
from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from verity.agent import nodes, routing
from verity.agent.state import AgentState


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    g = StateGraph(AgentState)

    g.add_node("understand", nodes.understand)
    g.add_node("clarify", nodes.clarify)
    g.add_node("match", nodes.match)
    g.add_node("retrieve_schema", nodes.retrieve_schema)
    g.add_node("generate_sql", nodes.generate_sql)
    g.add_node("validate", nodes.validate)
    g.add_node("repair", nodes.repair)
    g.add_node("execute", nodes.execute)
    g.add_node("analyze", nodes.analyze)
    g.add_node("respond", nodes.respond)
    g.add_node("dashboard_planner", nodes.dashboard_planner)
    g.add_node("execute_panel", nodes.execute_panel)
    g.add_node("dashboard_layout", nodes.dashboard_layout)

    g.add_edge(START, "understand")
    g.add_conditional_edges(
        "understand",
        routing.route_after_understand,
        {"respond": "respond", "clarify": "clarify", "match": "match"},
    )
    g.add_conditional_edges(
        "clarify",
        routing.route_after_clarify,
        {"match": "match"},
    )
    g.add_conditional_edges(
        "match",
        routing.route_after_match,
        {
            "clarify": "clarify",
            "retrieve_schema": "retrieve_schema",
            "dashboard_planner": "dashboard_planner",
        },
    )
    g.add_conditional_edges(
        "dashboard_planner",
        routing.route_after_dashboard_planner,
        {
            "clarify": "clarify",
            "respond": "respond",
            "execute_panel": "execute_panel",
        },
    )
    g.add_edge("execute_panel", "dashboard_layout")
    g.add_edge("dashboard_layout", END)
    g.add_edge("retrieve_schema", "generate_sql")
    g.add_edge("generate_sql", "validate")
    g.add_conditional_edges(
        "validate",
        routing.route_after_validate,
        {"execute": "execute", "repair": "repair", "respond": "respond"},
    )
    g.add_edge("repair", "validate")
    g.add_conditional_edges(
        "execute",
        routing.route_after_execute,
        {"analyze": "analyze", "repair": "repair", "respond": "respond"},
    )
    g.add_edge("analyze", "respond")
    g.add_edge("respond", END)

    return g.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    # Prints the Mermaid diagram for the README: python -m verity.agent.graph
    print(build_graph().get_graph().draw_mermaid())
