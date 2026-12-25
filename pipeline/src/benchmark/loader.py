import json
from pathlib import Path

import structlog
from pydantic import ValidationError

from src.benchmark.task_schema import Task
from src.errors import BenchmarkLoadError

log = structlog.get_logger()

_BENCHMARK_ROOT = Path("benchmark")


def load_tasks(categories: list[str], *, include_smoke: bool = False) -> list[Task]:
    tasks: list[Task] = []
    for category in categories:
        category_dir = _BENCHMARK_ROOT / category
        if not category_dir.exists():
            log.warning("category_dir_missing", category=category, path=str(category_dir))
            continue
        for task_dir in sorted(category_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            if task_dir.name.startswith("_") and not include_smoke:
                continue
            task_json = task_dir / "task.json"
            if not task_json.exists():
                log.warning("task_json_missing", task_dir=str(task_dir))
                continue
            try:
                data = json.loads(task_json.read_text(encoding="utf-8"))
                tasks.append(Task.model_validate(data))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise BenchmarkLoadError(f"Failed to load {task_json}: {exc}") from exc

    log.info("tasks_loaded", count=len(tasks), categories=categories, include_smoke=include_smoke)
    return tasks
