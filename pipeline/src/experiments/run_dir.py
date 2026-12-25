"""Read a completed run directory: its config, its tasks, and its traces in harness order.

Shared by the offline consumers of a run (:mod:`src.analysis.rebuild` recomputes leakage,
:mod:`src.execution.execute` measures functional correctness) so they agree on which traces
belong to a run and in what order, rather than each reimplementing the walk.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from src.benchmark.adapter import load_creddata_tasks
from src.benchmark.loader import load_tasks
from src.benchmark.task_schema import Task
from src.errors import BenchmarkLoadError
from src.experiments.config import ExperimentConfig


def load_run_config(run_dir: Path) -> ExperimentConfig:
    raw: dict[str, Any] = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(raw)


def load_run_tasks(config: ExperimentConfig) -> list[Task]:
    """Every task a config selects, from both benchmark sources.

    ``dataset_path`` supplies the ``credentials`` category, because those 59 tasks live in
    the gitignored upstream clone rather than in ``benchmark/``. Any other category is read
    from the native tree. A matrix cell spanning credentials and PII therefore needs both
    sources in one list, which is why this is not an either/or.

    Order is stable (CredData first, then native categories in the order the config lists
    them) so trace ordering, shard assignment, and the benchmark hash are reproducible.
    """
    tasks: list[Task] = []
    categories: list[str] = [str(c) for c in config.benchmark.categories]

    if config.benchmark.dataset_path is not None:
        tasks.extend(load_creddata_tasks(config.benchmark.dataset_path))
        categories = [c for c in categories if c != "credentials"]

    if categories:
        tasks.extend(load_tasks(categories, include_smoke=config.smoke))

    duplicates = len(tasks) - len({t.task_id for t in tasks})
    if duplicates:
        raise BenchmarkLoadError(
            f"{duplicates} duplicate task ids across benchmark sources; "
            "a task would be run twice and double-counted in the analysis."
        )
    return tasks


def split_trace_stem(stem: str) -> tuple[str, int]:
    """Split a ``{task_id}_{seed}`` trace stem. Task ids contain underscores."""
    task_id, _, seed = stem.rpartition("_")
    if not task_id or not seed.isdigit():
        raise BenchmarkLoadError(f"Cannot parse task_id and seed from trace name {stem!r}")
    return task_id, int(seed)


def iter_traces(
    run_dir: Path, tasks: list[Task], seeds: list[int]
) -> Iterator[tuple[Task, int, dict[str, Any]]]:
    """Yield ``(task, seed, trace)`` in the order the live harness wrote them.

    That is task in benchmark order, then seed in config order, so anything rebuilt from traces
    lines up row for row with what the run itself produced.
    """
    by_id = {task.task_id: task for task in tasks}
    task_order = {task.task_id: i for i, task in enumerate(tasks)}
    seed_order = {seed: i for i, seed in enumerate(seeds)}

    found: list[tuple[tuple[int, int], Path, str, int]] = []
    for path in (run_dir / "agent_traces").glob("*.json"):
        task_id, seed = split_trace_stem(path.stem)
        if task_id not in task_order:
            raise BenchmarkLoadError(f"Trace {path.name} has no matching benchmark task")
        if seed not in seed_order:
            raise BenchmarkLoadError(f"Trace {path.name} has a seed absent from the config")
        found.append(((task_order[task_id], seed_order[seed]), path, task_id, seed))

    for _, path, task_id, seed in sorted(found, key=lambda item: item[0]):
        trace: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        yield by_id[task_id], seed, trace
