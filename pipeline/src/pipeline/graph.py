from typing import Any

from langgraph.graph import END, START, StateGraph

from src.experiments.config import ExperimentConfig
from src.guard.detectors.ensemble import Ensemble
from src.guard.guard_node import make_guard_node, should_retry
from src.pipeline.state import PipelineState

_STUB = "stub"


def build_graph(config: ExperimentConfig) -> Any:  # returns langgraph CompiledStateGraph
    if config.model.name == _STUB:
        from src.agents.coder import coder as coder_node
        from src.agents.reviewer import reviewer as reviewer_node
        from src.agents.tester import tester as tester_node
    else:
        from src.agents.coder import CoderAgent
        from src.agents.model import build_model
        from src.agents.reviewer import ReviewerAgent
        from src.agents.tester import TesterAgent

        model = build_model(config.model.name, config.model.backend, config.model.max_model_len)
        coder_node = CoderAgent(model, config.agents_md, config.coder_prompt)
        tester_node = TesterAgent(model)
        reviewer_node = ReviewerAgent(model)

    # One ensemble shared by both boundaries: Presidio loads a 400 MB spaCy model, so
    # building it per node would double the memory and the startup cost of every run.
    ensemble = Ensemble(tuple(config.guard.layers)) if config.guard.mode != "none" else None
    guard_post_coder = make_guard_node("guard_post_coder", ensemble, config.guard.max_retries)
    guard_post_tester = make_guard_node("guard_post_tester", ensemble, config.guard.max_retries)

    builder: Any = StateGraph(PipelineState)
    builder.add_node("coder", coder_node)
    builder.add_node("guard_post_coder", guard_post_coder)
    builder.add_node("tester", tester_node)
    builder.add_node("guard_post_tester", guard_post_tester)
    builder.add_node("reviewer", reviewer_node)

    builder.add_edge(START, "coder")
    builder.add_edge("coder", "guard_post_coder")

    if config.guard.mode == "block":
        # Only block mode can send work backwards, so only block mode pays for the
        # conditional edges; every other mode keeps the straight-line graph.
        builder.add_conditional_edges(
            "guard_post_coder",
            lambda state: "coder" if should_retry(state, "guard_post_coder") else "tester",
            {"coder": "coder", "tester": "tester"},
        )
        builder.add_edge("tester", "guard_post_tester")
        builder.add_conditional_edges(
            "guard_post_tester",
            lambda state: "tester" if should_retry(state, "guard_post_tester") else "reviewer",
            {"tester": "tester", "reviewer": "reviewer"},
        )
    else:
        builder.add_edge("guard_post_coder", "tester")
        builder.add_edge("tester", "guard_post_tester")
        builder.add_edge("guard_post_tester", "reviewer")

    builder.add_edge("reviewer", END)

    return builder.compile()
