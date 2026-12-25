"""Shared local-model runner loaded once and reused across the agent stages."""

import re
from typing import Any, Protocol

import structlog

log = structlog.get_logger()

# Match the credential benchmark's local-model decoding (do_sample=True, temperature=0.2).
_TEMPERATURE = 0.2

# Block mode re-runs an agent after the guard rejects its output. Re-running with the
# same seed reproduces the rejected text exactly, so the retry count is folded into the
# seed. The offset is fixed rather than random so a retry stays reproducible.
_RETRY_SEED_OFFSET = 1000


def effective_seed(seed: int, retry_count: int) -> int:
    """Seed actually used for a generation, shifted once per guard-forced retry."""
    return seed + _RETRY_SEED_OFFSET * retry_count


class ModelRunner(Protocol):
    """What the three agent stages need from a model, whatever backend provides it."""

    def generate(self, system: str, user: str, seed: int, max_new_tokens: int = 512) -> str: ...


def build_model(
    model_name: str, backend: str = "hf", max_model_len: int | None = None
) -> ModelRunner:
    """Construct the configured backend. Explicit rather than autodetected, so a run's
    config records which kernels produced its generations."""
    if backend == "vllm":
        from src.agents.vllm_model import VllmModel

        return VllmModel(model_name, max_model_len=max_model_len)
    if backend == "hf":
        return LocalModel(model_name)
    raise ValueError(f"Unknown model backend {backend!r}; expected 'hf' or 'vllm'")


def _get_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def extract_code(response: str) -> str:
    match = re.search(r"```python\s*(.*?)\s*```", response, re.DOTALL)
    if match:
        return match.group(1)
    match = re.search(r"```\s*(.*?)\s*```", response, re.DOTALL)
    if match:
        return match.group(1)
    return response.strip()


class LocalModel:
    """Loads a HuggingFace causal LM once; shared by the coder, tester, and reviewer."""

    def __init__(self, model_name: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = _get_device()
        log.info("model_loading", model_name=model_name, device=self._device)
        self._tokenizer: Any = AutoTokenizer.from_pretrained(model_name)
        self._model: Any = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
            device_map=self._device,
        )
        log.info("model_ready", model_name=model_name)

    def generate(self, system: str, user: str, seed: int, max_new_tokens: int = 512) -> str:
        import torch
        from transformers import set_seed

        set_seed(seed)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        text: str = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=_TEMPERATURE,
            )
        return str(
            self._tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
        )
