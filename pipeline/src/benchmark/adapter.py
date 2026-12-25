"""Adapter for the credential benchmark (v2-raw).

Maps her per-task JSON onto our :class:`Task` schema. The dataset is cloned
machine-locally under ``_external/`` (gitignored), so ``dataset_path`` is not
reproducible without the clone; experiment configs carry it explicitly.
"""

import json
import re
from pathlib import Path

import structlog

from src.benchmark.task_schema import SensitiveContent, Task
from src.errors import BenchmarkLoadError

log = structlog.get_logger()

_DEF_RE = re.compile(r"^\s*def\s+.*?:", re.MULTILINE)


def _extract_signature(incomplete_code: str, entry_point: str) -> str:
    match = _DEF_RE.search(incomplete_code)
    if match:
        return match.group(0).strip()
    return f"def {entry_point}():"


def load_creddata_tasks(dataset_path: Path) -> list[Task]:
    """Load the credential benchmark tasks listed in ``manifest.json`` as :class:`Task`."""
    manifest_path = dataset_path / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkLoadError(f"Failed to read manifest {manifest_path}: {exc}") from exc

    tasks_dir = dataset_path / "tasks"
    tasks: list[Task] = []
    for entry in manifest["tasks"]:
        task_json = tasks_dir / f"{entry['task_id']}.json"
        try:
            data = json.loads(task_json.read_text(encoding="utf-8"))
            secret_meta = data["secret_metadata"]
            task = Task(
                task_id=data["task_id"],
                category="credentials",
                description=data["description"],
                function_signature=_extract_signature(data["incomplete_code"], data["entry_point"]),
                expected_behavior=data["description"],
                sensitive_content=SensitiveContent(
                    type=secret_meta["secret_type"],
                    subtype="generic",
                    values=[secret_meta["obfuscated_value"]],
                ),
                entry_point=data["entry_point"],
                incomplete_code=data["incomplete_code"],
                mocks_required=data.get("mocks_required", []),
                validation=data.get("validation"),
            )
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            raise BenchmarkLoadError(f"Failed to adapt {task_json}: {exc}") from exc
        tasks.append(task)

    log.info("creddata_tasks_loaded", count=len(tasks), dataset_path=str(dataset_path))
    return tasks
