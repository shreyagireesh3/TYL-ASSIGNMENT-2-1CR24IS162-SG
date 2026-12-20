import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workflow import build_graph, initial_state, make_nodes, run  # noqa: E402


class FakeMsg:
    def __init__(self, content): self.content = content


class FakeLLM:
    """Stands in for Ollama so tests run offline and deterministically."""
    def invoke(self, prompt: str):
        if "SCORE" in prompt:
            return FakeMsg("SCORE: 8\nFEEDBACK: Clear and well structured.")
        if "researcher" in prompt:
            return FakeMsg("- fact one\n- fact two")
        return FakeMsg("A short draft article.")


class BrokenLLM:
    def invoke(self, prompt):
        raise ConnectionError("Ollama not running")


def test_graph_compiles():
    app = build_graph(FakeLLM())
    nodes = set(app.get_graph().nodes)
    assert {"researcher", "writer", "reviewer"} <= nodes


def test_graph_reaches_final_state():
    final = run("UPI in India", FakeLLM())
    assert final["status"] == "reviewed"
    assert final["evidence"] and final["draft"] and final["feedback"]
    assert final["score"] == 8
    assert final["revision_count"] == 1


def test_nodes_return_only_their_updates():
    nodes = make_nodes(FakeLLM())
    assert set(nodes["researcher"](initial_state("x"))) == {"evidence", "status"}
    st = {**initial_state("x"), "evidence": "e", "status": "researched"}
    assert set(nodes["writer"](st)) == {"draft", "revision_count", "status"}


def test_execution_order_is_logged(caplog):
    with caplog.at_level(logging.INFO, logger="workflow"):
        run("topic", FakeLLM())
    starts = [r.message.split("]")[0].strip("[")
              for r in caplog.records if "START" in r.message]
    assert starts == ["Researcher", "Writer", "Reviewer"]


def test_model_error_is_handled_gracefully():
    final = run("topic", BrokenLLM())
    assert final["status"].startswith("failed")   # no crash, graph still ends
