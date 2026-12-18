from verity.agent.graph import build_graph


def test_graph_compiles_and_runs_stub_end_to_end():
    out = build_graph().invoke({"question": "how many trips?"})
    assert out["answer"] == "stub"
