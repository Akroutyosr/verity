from verity.agent.routing import (
    route_after_clarify,
    route_after_execute,
    route_after_match,
    route_after_understand,
    route_after_validate,
)


def test_understand_routes():
    assert route_after_understand({"intent": "off_topic"}) == "respond"
    assert route_after_understand({"intent": "ambiguous"}) == "clarify"
    assert (
        route_after_understand({"intent": "ambiguous", "clarification_round": 1})
        == "respond"
    )
    assert route_after_understand({"intent": "data"}) == "match"


def test_clarify_resumes_to_match_and_match_asks_at_most_once():
    assert route_after_clarify({}) == "match"
    assert route_after_match({"clarification": "Which station?"}) == "clarify"
    assert route_after_match({"clarification_payload": {"question": "q"}}) == "clarify"
    assert (
        route_after_match({"clarification_payload": {"question": "q"}, "clarification_round": 1})
        == "retrieve_schema"
    )
    assert route_after_match({"clarification": None}) == "retrieve_schema"


def test_validate_routes_and_repair_is_bounded():
    assert route_after_validate({"validation_errors": []}) == "execute"
    assert route_after_validate({"validation_errors": ["x"], "attempts": 0}) == "repair"
    assert route_after_validate({"validation_errors": ["x"], "attempts": 3}) == "respond"
    assert (
        route_after_validate(
            {"validation_errors": ["x"], "attempts": 1, "repair_stopped": True}
        )
        == "respond"
    )


def test_execute_routes():
    assert route_after_execute({"db_error": "boom", "attempts": 1}) == "repair"
    assert route_after_execute({"db_error": "boom", "attempts": 3}) == "respond"
    assert (
        route_after_execute(
            {"db_error": "boom", "attempts": 1, "repair_stopped": True}
        )
        == "respond"
    )
    assert route_after_execute({"result": []}) == "respond"
    assert route_after_execute({"result": [{"a": 1}]}) == "analyze"
