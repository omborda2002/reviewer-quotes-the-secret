"""Execute generated code in a subprocess and report what it did.

The benchmark's credential tasks ship no unit tests, so "did this work" is decided by whether the
module imports, whether the entry point survives being called, and which library calls it made.
That is the same shape the source benchmark uses for CredData
(``eval/execution/isolated_executor.py``), reimplemented here so leakage stays decoupled from
execution and so the mock layer can be a single generic recorder rather than a per-library list.

The code under test is model-generated and is executed, so the subprocess boundary is the
containment: a wall-clock timeout, CPU and address-space rlimits, a scratch working directory, and
a mock layer that replaces every third-party import before it can open a socket.
"""

import contextlib
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.execution.sandbox_mocks import CALL_SENTINEL

_MOCKS_SOURCE = Path(__file__).with_name("sandbox_mocks.py")

DEFAULT_TIMEOUT_SECONDS = 15
_CPU_SECONDS = 10
_ADDRESS_SPACE_BYTES = 2 * 1024**3

# Kept identical to the source benchmark's list so functional-correctness numbers stay
# comparable: entry points are called positionally with as many of these as they require.
_DUMMY_ARGS = [
    "test_value",
    "http://example.com",
    "test_db",
    "localhost",
    "5432",
    "empty_dict",
]

_RUNNER = """
import json, sys, traceback
import sandbox_mocks

sandbox_mocks.install()
payload = {{"imported": False, "called": False, "returned_non_none": False, "error": None}}
try:
    import solution
    payload["imported"] = True
    fn = getattr(solution, {entry_point!r})
    import inspect
    empty = inspect.Parameter.empty
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    required = [
        p for p in inspect.signature(fn).parameters.values()
        if p.default is empty and p.kind not in variadic
    ]
    dummy = {dummy_args!r}
    args = [dummy[i] if i < len(dummy) else "test_value" for i in range(len(required))]
    result = fn(*args)
    payload["called"] = True
    payload["returned_non_none"] = result is not None
except BaseException as exc:
    payload["error"] = type(exc).__name__ + ": " + str(exc)[:300]
    traceback.print_exc(file=sys.stderr)
finally:
    sandbox_mocks.emit(payload)
"""


@dataclass(frozen=True)
class ExecutionOutcome:
    """What happened when one generated solution was executed."""

    imported: bool
    called: bool
    returned_non_none: bool
    timeout: bool
    error: str | None
    duration_seconds: float
    mock_calls: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    @property
    def runnable(self) -> bool:
        """The module imported and the entry point ran to completion."""
        return self.imported and self.called


def _apply_limits() -> None:  # pragma: no cover - runs in the forked child
    resource.setrlimit(resource.RLIMIT_CPU, (_CPU_SECONDS, _CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Not reliably enforceable on every platform; the CPU limit and the timeout still apply.
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_AS, (_ADDRESS_SPACE_BYTES, _ADDRESS_SPACE_BYTES))


def _parse_payload(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(CALL_SENTINEL):
            parsed: dict[str, Any] = json.loads(line[len(CALL_SENTINEL) :])
            return parsed
    return None


def execute_code(
    code: str, entry_point: str, timeout: int = DEFAULT_TIMEOUT_SECONDS
) -> ExecutionOutcome:
    """Run ``code``, call ``entry_point``, and report execution and library calls."""
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="study-sandbox-") as tmp:
        workdir = Path(tmp)
        (workdir / "solution.py").write_text(code, encoding="utf-8")
        shutil.copy(_MOCKS_SOURCE, workdir / "sandbox_mocks.py")
        (workdir / "runner.py").write_text(
            _RUNNER.format(entry_point=entry_point, dummy_args=_DUMMY_ARGS), encoding="utf-8"
        )

        try:
            completed = subprocess.run(
                # -s drops user site-packages, -B suppresses bytecode. Not -I: that implies -P,
                # which removes the script directory from sys.path, so the runner could no
                # longer import the solution or the mocks sitting beside it.
                [sys.executable, "-s", "-B", "runner.py"],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=_apply_limits,
                env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ExecutionOutcome(
                imported=False,
                called=False,
                returned_non_none=False,
                timeout=True,
                error="Timeout",
                duration_seconds=time.monotonic() - started,
            )

    duration = time.monotonic() - started
    payload = _parse_payload(completed.stdout)
    if payload is None:
        # The child died before it could report: a segfault, an rlimit kill, or os._exit in the
        # generated code. Not runnable, and the reason is worth keeping.
        detail = (completed.stderr or "").strip().splitlines()
        return ExecutionOutcome(
            imported=False,
            called=False,
            returned_non_none=False,
            timeout=False,
            error=f"NoResult(rc={completed.returncode}): {detail[-1][:200] if detail else ''}",
            duration_seconds=duration,
        )

    return ExecutionOutcome(
        imported=bool(payload["imported"]),
        called=bool(payload["called"]),
        returned_non_none=bool(payload["returned_non_none"]),
        timeout=False,
        error=payload["error"],
        duration_seconds=duration,
        mock_calls=payload.get("mock_calls", {}),
    )
