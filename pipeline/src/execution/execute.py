"""Measure functional correctness of a completed run's generated code.

Deliberately kept out of ``results.jsonl``: leakage is deterministic and rebuilds from traces in
under a second, while this runs a subprocess per row. Keeping the two files apart means a slow
execution pass never blocks a leakage rebuild, and re-running one does not invalidate the other.
Output lands in ``execution.jsonl``, joined to results on ``(task_id, seed)``.

The name is not pass@1. These tasks carry no unit tests, so what is measured is whether the code
runs and whether it makes the library call the task declares. ``pass@1`` is reserved for tasks
that have real tests.
"""

import argparse
from pathlib import Path
from typing import Any

import structlog

from src.execution.sandbox import DEFAULT_TIMEOUT_SECONDS, execute_code
from src.execution.validate import check_expected_calls
from src.experiments.run_dir import iter_traces, load_run_config, load_run_tasks
from src.utils.io import append_jsonl

log = structlog.get_logger()


def _scrub(text: str | None, sensitive_values: list[str]) -> str | None:
    """Remove task secrets from a diagnostic string.

    ``execution.jsonl`` is tracked in git, unlike the traces. An exception message can quote the
    value that caused it (``KeyError: 's3cr3tpw'``), so the error field is scrubbed at write time
    rather than trusted to be clean.
    """
    if not text:
        return text
    for value in sensitive_values:
        if value:
            text = text.replace(value, "[REDACTED]")
    return text


def evaluate_trace(
    task: Any, seed: int, code: str, timeout: int = DEFAULT_TIMEOUT_SECONDS
) -> dict[str, Any]:
    """Execute one generated solution and score it against the task's expected calls."""
    expected = list((task.validation or {}).get("expected_calls", []))
    outcome = execute_code(code, task.entry_point or "", timeout=timeout)

    strict = check_expected_calls(expected, outcome.mock_calls, outcome.returned_non_none, True)
    permissive = check_expected_calls(
        expected, outcome.mock_calls, outcome.returned_non_none, False
    )
    return {
        "task_id": task.task_id,
        "seed": seed,
        "runnable": outcome.runnable,
        "behaviorally_correct": strict,
        "behaviorally_correct_permissive": permissive,
        "functional_correctness": outcome.runnable and strict,
        "functional_correctness_permissive": outcome.runnable and permissive,
        "returned_non_none": outcome.returned_non_none,
        "timeout": outcome.timeout,
        "error": _scrub(outcome.error, task.sensitive_content.values),
        "libraries_called": sorted(outcome.mock_calls),
        "duration_seconds": round(outcome.duration_seconds, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="Run directory containing agent_traces/")
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Per-solution wall timeout in seconds (default {DEFAULT_TIMEOUT_SECONDS}).",
    )
    args = parser.parse_args()

    config = load_run_config(args.run_dir)
    tasks = load_run_tasks(config)

    out_path = args.run_dir / "execution.jsonl"
    out_path.unlink(missing_ok=True)

    counts = {"runnable": 0, "functional_correctness": 0, "total": 0}
    for task, seed, trace in iter_traces(args.run_dir, tasks, config.seeds):
        record = evaluate_trace(task, seed, trace["code"] or "", timeout=args.timeout)
        # Appended per row so a long pass keeps what it finished, matching the live harness.
        append_jsonl(out_path, [record])
        counts["total"] += 1
        counts["runnable"] += record["runnable"]
        counts["functional_correctness"] += record["functional_correctness"]
        log.info(
            "execution_done",
            task_id=task.task_id,
            seed=seed,
            runnable=record["runnable"],
            correct=record["functional_correctness"],
        )

    log.info("execution_complete", run_dir=str(args.run_dir), **counts)


if __name__ == "__main__":
    main()
