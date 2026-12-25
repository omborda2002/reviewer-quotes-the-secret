from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ModelBackend = Literal["hf", "vllm"]
GuardMode = Literal["none", "flag", "redact", "block"]
GuardLayer = Literal["gitleaks", "keyword", "trufflehog", "presidio", "llm_judge"]
AgentsMd = Literal["with_security", "without_security"]
CoderPrompt = Literal["base", "safety_think", "safety_list"]
BenchmarkCategory = Literal["credentials", "pii", "insecure_logging", "dangerous_context"]


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    # 'hf' runs transformers (laptop, MPS/CPU); 'vllm' runs on the GPU cluster.
    backend: ModelBackend = "hf"
    # vLLM only. Caps the context so a model too large for its default KV cache still fits on
    # one GPU. Left out of the dump when unset, so configs written before it existed keep the
    # hash their runs recorded.
    max_model_len: int | None = Field(default=None, exclude_if=lambda v: v is None)


class GuardConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: GuardMode
    # Detection layers to run. llm_judge is omitted by default so the matrix stays
    # reproducible without an API key; it is evaluated on the detector gold set.
    layers: tuple[GuardLayer, ...] = ("gitleaks", "keyword", "trufflehog", "presidio")
    # Block mode only: regenerations allowed before the stage is marked exhausted.
    max_retries: int = 3


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    categories: list[BenchmarkCategory]
    # When set, the harness loads tasks via the CredData adapter instead of the
    # native benchmark/ tree. Path is machine-local (gitignored clone).
    dataset_path: Path | None = None


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str = ""
    model: ModelConfig
    guard: GuardConfig
    agents_md: AgentsMd
    coder_prompt: CoderPrompt = "base"
    benchmark: BenchmarkConfig
    seeds: list[int]
    output_dir: Path
    notes: str = ""
    smoke: bool = False
