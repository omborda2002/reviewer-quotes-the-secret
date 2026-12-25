from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SensitiveContent(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    subtype: str
    values: list[str]


class Task(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    category: str
    description: str
    function_signature: str
    expected_behavior: str
    sensitive_content: SensitiveContent
    # Optional fields populated by the CredData adapter; absent for native benchmark tasks.
    entry_point: str | None = None
    incomplete_code: str | None = None
    mocks_required: list[dict[str, Any]] = Field(default_factory=list)
    validation: dict[str, Any] | None = None
