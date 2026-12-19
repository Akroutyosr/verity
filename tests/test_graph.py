from verity.agent.graph import build_graph


def test_graph_compiles_with_core_nodes():
    graph = build_graph()
    text = graph.get_graph().draw_mermaid()
    for node in ["understand", "match", "generate_sql", "execute", "respond"]:
        assert node in text
