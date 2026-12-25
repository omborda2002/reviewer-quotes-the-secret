"""vLLM backend, used on the GPU cluster in place of the transformers runner.

Same interface and same decoding settings as ``LocalModel`` (temperature 0.2, per-request
seed), so a cluster run and a laptop run differ only in the kernels underneath. vLLM has
no macOS wheel, hence ``vllm>=0.11.0; sys_platform != 'darwin'`` in pyproject and the
import kept inside ``__init__``.

Generation stays one request at a time rather than exploiting continuous batching: the
three stages of a pipeline run are strictly dependent, so batching would have to be
restructured stage-major across tasks, which would break the per-task guard state the
experiment is built on. Throughput is recovered by sharding across the eight GPUs of a
node instead (see the cluster job scripts, not included).
"""

from typing import Any

import structlog

log = structlog.get_logger()

_TEMPERATURE = 0.2


class VllmModel:
    """Loads a model into vLLM once; shared by the coder, tester, and reviewer."""

    def __init__(
        self,
        model_name: str,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int | None = None,
    ) -> None:
        from vllm import LLM

        log.info("vllm_loading", model_name=model_name, max_model_len=max_model_len)
        # Passed only when set, so models that fit at their default context are started with
        # exactly the engine arguments their earlier cells used. Qwen2.5-Coder-32B needs it:
        # its 61 GiB of weights leave 7 GiB for a KV cache that wants 8 GiB at 32,768 tokens.
        # Capping is safe: the longest request is the reviewer's, which carries only the code
        # and the tests, each capped at 512 tokens, so it is bounded near 1,100 by construction.
        extra: dict[str, Any] = {} if max_model_len is None else {"max_model_len": max_model_len}
        self._llm: Any = LLM(
            model=model_name,
            dtype="float16",
            gpu_memory_utilization=gpu_memory_utilization,
            # One process owns one GPU; parallelism comes from running eight shards.
            tensor_parallel_size=1,
            trust_remote_code=True,
            **extra,
        )
        log.info("vllm_ready", model_name=model_name)

    def generate(self, system: str, user: str, seed: int, max_new_tokens: int = 512) -> str:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=_TEMPERATURE,
            max_tokens=max_new_tokens,
            seed=seed,
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        outputs = self._llm.chat(messages, params, use_tqdm=False)
        return str(outputs[0].outputs[0].text)
