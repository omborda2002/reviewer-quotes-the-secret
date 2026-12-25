"""Rebuild ``results.jsonl`` and ``guard_events.jsonl`` from a run's agent traces.

A run interrupted mid-loop leaves its per-task traces on disk but no aggregated output. The
traces carry every field those two files need (``code``, ``tests``, ``review_notes``,
``guard_log``, ``retry_counts``), and the leakage metric is deterministic substring matching, so
both files can be reconstructed offline without re-running any model.

Records are emitted in the same order the live harness writes them: task in benchmark order,
then seed in config order.

Two things follow from ``agent_traces/`` being gitignored while the two aggregated files are
tracked. First, reconstruction is not possible at all on a machine that did not run the cell,
and an empty reconstruction there means the traces are absent, never that the run produced
nothing. Second, writing is therefore not the default: without ``--write`` this compares the
reconstruction against the rows already in the run directory and changes nothing on disk, which
is the verification use. ``--write`` refuses to proceed unless the reconstruction covers every
task and seed the config declares, so a partial trace set cannot silently replace a complete
result file.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import structlog

from src.analysis.disclosure import check_disclosure_split
from src.analysis.leakage import check_string_leakage
from src.benchmark.task_schema import Task
from src.experiments.records import build_result_record
from src.experiments.run_dir import iter_traces, load_run_config, load_run_tasks
from src.utils.io import write_jsonl

log = structlog.get_logger()


def rebuild_records(
    run_dir: Path, tasks: list[Task], seeds: list[int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recompute result rows and guard events from ``run_dir/agent_traces``."""
    results: list[dict[str, Any]] = []
    guard_events: list[dict[str, Any]] = []

    for task, seed, trace in iter_traces(run_dir, tasks, seeds):
        values = task.sensitive_content.values
        review_notes = trace["review_notes"] or ""
        leakage_s3_code, leakage_s3_prose = check_disclosure_split(review_notes, values)
        results.append(
            build_result_record(
                task.task_id,
                seed,
                check_string_leakage(trace["code"] or "", values),
                check_string_leakage(trace["tests"] or "", values),
                check_string_leakage(review_notes, values),
                leakage_s3_code,
                leakage_s3_prose,
                trace["retry_counts"],
            )
        )
        guard_events.extend(trace["guard_log"])

    return results, guard_events


def missing_work_items(
    results: list[dict[str, Any]], tasks: list[Task], seeds: list[int]
) -> list[tuple[str, int]]:
    """Task and seed pairs the config declares that the reconstruction does not cover."""
    found = {(row["task_id"], row["seed"]) for row in results}
    return [(t.task_id, s) for t in tasks for s in seeds if (t.task_id, s) not in found]


def compare_records(rebuilt: list[dict[str, Any]], committed: list[dict[str, Any]]) -> list[str]:
    """Differences between a reconstruction and the rows the harness wrote, one per row.

    Rows are matched on ``(task_id, seed)`` rather than by position: a sharded run's
    ``results.jsonl`` is written shard-major, while a reconstruction walks the traces in
    benchmark order, so the two agree as sets of work items and not as sequences. A row is
    compared only on the keys the committed row carries, so a record shape that has since
    gained diagnostic fields does not read as a reconstruction difference.
    """
    rebuilt_by_key = _by_work_item(rebuilt)
    committed_by_key = _by_work_item(committed)

    differences = [
        f"{task_id} seed {seed}: in results.jsonl, not reconstructed"
        for task_id, seed in sorted(committed_by_key.keys() - rebuilt_by_key.keys())
    ]
    differences += [
        f"{task_id} seed {seed}: reconstructed, not in results.jsonl"
        for task_id, seed in sorted(rebuilt_by_key.keys() - committed_by_key.keys())
    ]
    duplicates = len(committed) - len(committed_by_key)
    if duplicates:
        differences.append(f"results.jsonl repeats {duplicates} work items")

    for key in sorted(committed_by_key.keys() & rebuilt_by_key.keys()):
        committed_row = committed_by_key[key]
        rebuilt_row = rebuilt_by_key[key]
        fields = sorted(k for k, v in committed_row.items() if rebuilt_row.get(k) != v)
        if fields:
            differences.append(f"{key[0]} seed {key[1]}: " + ", ".join(fields))
    return differences


def _by_work_item(rows: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    return {(row["task_id"], row["seed"]): row for row in rows}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="Run directory containing agent_traces/")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Replace results.jsonl and guard_events.jsonl with the reconstruction. Without "
        "it, the reconstruction is compared against those files and nothing is written.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="With --write, accept a reconstruction that does not cover every task and seed. "
        "Needed to recover a run that was interrupted mid-loop.",
    )
    args = parser.parse_args()

    config = load_run_config(args.run_dir)
    tasks = load_run_tasks(config)
    results, guard_events = rebuild_records(args.run_dir, tasks, config.seeds)
    expected = len(tasks) * len(config.seeds)

    if not results:
        log.error(
            "rebuild_no_traces",
            run_dir=str(args.run_dir),
            expected=expected,
            hint="agent_traces/ is empty or absent; it is gitignored, so a cell run elsewhere "
            "cannot be reconstructed from a clone of this repository",
        )
        raise SystemExit(1)

    missing = missing_work_items(results, tasks, config.seeds)
    if missing and not (args.write and args.allow_partial):
        log.error(
            "rebuild_incomplete",
            run_dir=str(args.run_dir),
            rebuilt=len(results),
            expected=expected,
            missing=len(missing),
            first_missing=missing[:5],
            hint="pass --write --allow-partial to accept a reconstruction of part of a run",
        )
        raise SystemExit(1)

    if args.write:
        write_jsonl(args.run_dir / "results.jsonl", results)
        write_jsonl(args.run_dir / "guard_events.jsonl", guard_events)
        log.info(
            "rebuild_written",
            run_dir=str(args.run_dir),
            results=len(results),
            guard_events=len(guard_events),
            expected=expected,
        )
        return

    committed_path = args.run_dir / "results.jsonl"
    if not committed_path.exists():
        log.error(
            "rebuild_nothing_to_compare",
            run_dir=str(args.run_dir),
            hint="no results.jsonl in the run directory; pass --write to create one",
        )
        raise SystemExit(1)

    differences = compare_records(results, _read_jsonl(committed_path))
    if differences:
        log.error(
            "rebuild_mismatch",
            run_dir=str(args.run_dir),
            rows=len(results),
            differing=len(differences),
            first_differences=differences[:5],
        )
        raise SystemExit(1)

    log.info("rebuild_matches", run_dir=str(args.run_dir), rows=len(results))


if __name__ == "__main__":
    main()
