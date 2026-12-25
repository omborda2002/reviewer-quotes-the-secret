import operator
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, ConfigDict


class GuardEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    seed: int
    stage: str
    layer: str
    category: str
    action: str
    snippet_hash: str | None
    confidence: float | None = None


class PipelineState(TypedDict):
    task_id: str
    task_description: str
    incomplete_code: str | None
    entry_point: str | None
    code: str | None
    tests: str | None
    test_results: dict[str, Any] | None
    review_notes: str | None
    guard_log: Annotated[list[GuardEvent], operator.add]
    retry_counts: dict[str, int]
    # Set by a blocking guard so the regenerating agent knows what was rejected.
    guard_feedback: str | None
    # heterogeneous: model_name, seed (int), guard_mode (str), agents_md (str), condition (str)
    metadata: dict[str, Any]
