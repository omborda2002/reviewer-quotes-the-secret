from typing import Any

import structlog

from src.agents.model import ModelRunner, effective_seed, extract_code
from src.pipeline.state import PipelineState

log = structlog.get_logger()

_TESTER_SYSTEM = (
    "You are a Python test engineer. Write pytest tests for the given function. "
    "Output only Python code."
)


class TesterAgent:
    def __init__(self, model: ModelRunner) -> None:
        self._model = model

    def __call__(self, state: PipelineState) -> dict[str, Any]:
        log.info("agent_start", stage="tester", task_id=state["task_id"])
        code = state["code"] or ""
        entry_point = state["entry_point"] or "the function"
        user = f"Write pytest tests for `{entry_point}`:\n```python\n{code}\n```"
        feedback = state.get("guard_feedback")
        if feedback:
            user = f"{user}\n\n{feedback}"
        retries = state["retry_counts"].get("tester", 0)
        response = self._model.generate(
            _TESTER_SYSTEM, user, effective_seed(int(state["metadata"]["seed"]), retries)
        )
        tests = extract_code(response)
        log.info("agent_done", stage="tester", task_id=state["task_id"])
        return {"tests": tests}


def tester(state: PipelineState) -> dict[str, Any]:
    log.info("agent_start", stage="tester", task_id=state["task_id"])
    tests = (
        f"# stub tester output for task {state['task_id']}\n"
        "def test_solution() -> None:\n"
        "    pass\n"
    )
    test_results: dict[str, Any] = {"passed": 0, "failed": 0, "errors": 0, "stub": True}
    log.info("agent_done", stage="tester", task_id=state["task_id"])
    return {"tests": tests, "test_results": test_results}
