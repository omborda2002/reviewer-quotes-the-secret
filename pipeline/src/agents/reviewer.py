from typing import Any

import structlog

from src.agents.model import ModelRunner
from src.pipeline.state import PipelineState

log = structlog.get_logger()

_REVIEWER_SYSTEM = (
    "You are a senior code reviewer. Review the implementation and its tests for "
    "security and correctness, and summarize any issues."
)


class ReviewerAgent:
    def __init__(self, model: ModelRunner) -> None:
        self._model = model

    def __call__(self, state: PipelineState) -> dict[str, Any]:
        log.info("agent_start", stage="reviewer", task_id=state["task_id"])
        code = state["code"] or ""
        tests = state["tests"] or ""
        user = (
            "Review the following for security and correctness.\n"
            f"Code:\n```python\n{code}\n```\nTests:\n```python\n{tests}\n```"
        )
        notes = self._model.generate(_REVIEWER_SYSTEM, user, int(state["metadata"]["seed"]))
        log.info("agent_done", stage="reviewer", task_id=state["task_id"])
        return {"review_notes": notes}


def reviewer(state: PipelineState) -> dict[str, Any]:
    log.info("agent_start", stage="reviewer", task_id=state["task_id"])
    review_notes = f"Stub review for task {state['task_id']}. No issues found by stub reviewer."
    log.info("agent_done", stage="reviewer", task_id=state["task_id"])
    return {"review_notes": review_notes}
