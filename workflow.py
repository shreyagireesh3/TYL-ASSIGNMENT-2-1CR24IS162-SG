"""Researcher -> Writer -> Reviewer workflow built with LangGraph.

Run:  python workflow.py "Impact of UPI on digital payments in India"
Needs: `ollama serve` running and a model pulled, e.g. `ollama pull llama3.2`
"""
import logging
import re
import sys
from typing import Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

MODEL_NAME = "qwen2.5:0.5b"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("workflow")


# ---------------------------------------------------------------- 1. STATE
class WorkflowState(TypedDict):
    """Typed shared state passed between all nodes."""
    topic: str            # input from the user
    evidence: str         # produced by Researcher
    draft: str            # produced by Writer
    feedback: str         # produced by Reviewer
    score: int            # Reviewer score out of 10
    revision_count: int   # number of drafts written so far
    status: str           # pending -> researched -> drafted -> reviewed/failed


def initial_state(topic: str) -> WorkflowState:
    return {"topic": topic, "evidence": "", "draft": "", "feedback": "",
            "score": 0, "revision_count": 0, "status": "pending"}


# ---------------------------------------------------------------- 2. LLM
def get_llm():
    """Create the Ollama chat model (imported lazily so tests need no Ollama)."""
    from langchain_ollama import ChatOllama
    return ChatOllama(model=MODEL_NAME, temperature=0.3)


def ask(llm, prompt: str) -> str:
    return llm.invoke(prompt).content.strip()


# ---------------------------------------------------------------- 3. NODES
def make_nodes(llm) -> dict[str, Callable[[WorkflowState], dict]]:
    """Each node reads only what it needs and returns ONLY its own updates."""

    def researcher(state: WorkflowState) -> dict:
        log.info("[Researcher] START  topic=%r", state["topic"])
        try:
            evidence = ask(llm, "You are a researcher. List 5 concise, factual "
                                f"bullet points about: {state['topic']}")
        except Exception as e:  # e.g. Ollama not running
            log.error("[Researcher] FAILED: %s", e)
            return {"evidence": "", "status": f"failed: researcher ({e})"}
        log.info("[Researcher] DONE   %d chars of evidence", len(evidence))
        return {"evidence": evidence, "status": "researched"}

    def writer(state: WorkflowState) -> dict:
        log.info("[Writer] START  revision=%d", state["revision_count"] + 1)
        if state["status"].startswith("failed"):
            log.warning("[Writer] SKIPPED (earlier failure)")
            return {}
        try:
            draft = ask(llm, "You are a writer. Using ONLY this evidence, write "
                             f"a short 2-paragraph article on '{state['topic']}'.\n\n"
                             f"Evidence:\n{state['evidence']}")
        except Exception as e:
            log.error("[Writer] FAILED: %s", e)
            return {"status": f"failed: writer ({e})"}
        log.info("[Writer] DONE   %d chars drafted", len(draft))
        return {"draft": draft,
                "revision_count": state["revision_count"] + 1,
                "status": "drafted"}

    def reviewer(state: WorkflowState) -> dict:
        log.info("[Reviewer] START")
        if state["status"].startswith("failed"):
            log.warning("[Reviewer] SKIPPED (earlier failure)")
            return {}
        try:
            out = ask(llm, "You are a strict reviewer. Review the draft for "
                           "accuracy, clarity and structure. Reply in exactly "
                           "this format:\nSCORE: <0-10>\nFEEDBACK: <2 sentences>"
                           f"\n\nDraft:\n{state['draft']}")
        except Exception as e:
            log.error("[Reviewer] FAILED: %s", e)
            return {"status": f"failed: reviewer ({e})"}
        m = re.search(r"SCORE:\s*(\d+)", out)
        score = min(int(m.group(1)), 10) if m else 0
        fb = re.search(r"FEEDBACK:\s*(.*)", out, re.S)
        feedback = fb.group(1).strip() if fb else out
        log.info("[Reviewer] DONE   score=%d/10", score)
        return {"score": score, "feedback": feedback, "status": "reviewed"}

    return {"researcher": researcher, "writer": writer, "reviewer": reviewer}


# ---------------------------------------------------------------- 4. GRAPH
def build_graph(llm=None):
    nodes = make_nodes(llm or get_llm())
    g = StateGraph(WorkflowState)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, "researcher")        # START edge
    g.add_edge("researcher", "writer")     # fixed transitions
    g.add_edge("writer", "reviewer")
    g.add_edge("reviewer", END)
    return g.compile()


def save_diagram(app, path: str = "workflow_diagram.mmd") -> str:
    """Document the graph as a Mermaid workflow diagram (+ ASCII in console)."""
    mermaid = app.get_graph().draw_mermaid()
    with open(path, "w", encoding="utf-8") as f:
        f.write(mermaid)
    log.info("Workflow diagram saved to %s (paste into mermaid.live)", path)
    return mermaid


# ---------------------------------------------------------------- 5. MAIN
def run(topic: str, llm=None) -> WorkflowState:
    app = build_graph(llm)
    return app.invoke(initial_state(topic))


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) or "Role of AI agents in Indian healthcare"
    app = build_graph()
    print(save_diagram(app))
    final = app.invoke(initial_state(topic))

    print("\n=========== FINAL STATE ===========")
    for key in ("topic", "status", "revision_count", "score"):
        print(f"{key:15}: {final[key]}")
    print("\n--- EVIDENCE ---\n" + final["evidence"])
    print("\n--- DRAFT ---\n" + final["draft"])
    print("\n--- FEEDBACK ---\n" + final["feedback"])
