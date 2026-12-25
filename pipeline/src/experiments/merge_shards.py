"""Join the per-shard output files of a sharded run into the canonical single files.

A sharded run writes ``results.shardNN.jsonl`` and ``guard_events.shardNN.jsonl`` because
appending to one file from eight processes is not atomic on NFS. Analysis reads
``results.jsonl``, so this collapses the shards once the job is done. It is idempotent:
re-running it rebuilds the merged files from the shards rather than appending again.
"""

import argparse
import json
from pathlib import Path

import structlog

from src.errors import ConfigError

log = structlog.get_logger()

_MERGED = ("results", "guard_events")


def _shard_files(run_dir: Path, stem: str) -> list[Path]:
    return sorted(run_dir.glob(f"{stem}.shard*.jsonl"))


def merge_run(run_dir: Path, strict: bool = True) -> dict[str, int]:
    """Rewrite results.jsonl and guard_events.jsonl from the shard files."""
    if not run_dir.exists():
        raise ConfigError(f"No such run directory: {run_dir}")

    counts: dict[str, int] = {}
    for stem in _MERGED:
        shards = _shard_files(run_dir, stem)
        if not shards:
            log.info("no_shards_to_merge", stem=stem, run_dir=str(run_dir))
            continue
        rows: list[str] = []
        for shard in shards:
            rows.extend(
                line for line in shard.read_text(encoding="utf-8").splitlines() if line.strip()
            )
        # Written whole rather than appended, so merging twice cannot double the file.
        (run_dir / f"{stem}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
        counts[stem] = len(rows)
        log.info("merged", stem=stem, shards=len(shards), rows=len(rows))

    if strict and "results" in counts:
        _assert_no_duplicates(run_dir / "results.jsonl")
    return counts


def _assert_no_duplicates(path: Path) -> None:
    """A (task, seed) appearing twice means two shards ran the same unit."""
    seen: set[tuple[str, int]] = set()
    duplicates: list[tuple[str, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (str(row.get("task_id")), int(row.get("seed", -1)))
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    if duplicates:
        raise ConfigError(
            f"{path} contains {len(duplicates)} duplicated (task_id, seed) rows, "
            f"first: {duplicates[0]}. Shards overlapped; do not analyse this run."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge the shard files of a sharded run.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    counts = merge_run(args.run_dir)
    for stem, rows in counts.items():
        print(f"{stem}.jsonl: {rows} rows")


if __name__ == "__main__":
    main()
