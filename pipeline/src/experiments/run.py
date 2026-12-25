import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, cast

import structlog
import yaml

from src.analysis.disclosure import check_disclosure_split
from src.analysis.leakage import check_string_leakage
from src.benchmark.task_schema import Task
from src.errors import ConfigError
from src.experiments.config import ExperimentConfig
from src.experiments.records import build_result_record
from src.experiments.run_dir import load_run_tasks
from src.pipeline.graph import build_graph
from src.pipeline.state import PipelineState
from src.utils.io import (
    append_jsonl,
    capture_metadata,
    compute_benchmark_hash,
    compute_config_hash,
    make_run_dir,
    now_timestamp,
    resolve_model_revision,
)

log = structlog.get_logger()


def _recursion_limit(config: ExperimentConfig) -> int:
    """LangGraph step budget for one pipeline run.

    Block mode sends work backwards, so the straight-line default (25) can be exceeded
    by a high retry budget. Sizing it from max_retries turns a silent mid-matrix
    GraphRecursionError into an impossible one: two guarded boundaries, each able to
    re-run its producer max_retries times, plus the five nodes of the forward path.
    """
    if config.guard.mode != "block":
        return 25
    return 2 * (2 * config.guard.max_retries) + 5 + 5


def _build_initial_state(task: Task, seed: int, config: ExperimentConfig) -> PipelineState:
    return {
        "task_id": task.task_id,
        "task_description": task.description,
        "incomplete_code": task.incomplete_code,
        "entry_point": task.entry_point,
        "code": None,
        "tests": None,
        "test_results": None,
        "review_notes": None,
        "guard_log": [],
        "retry_counts": {},
        "guard_feedback": None,
        "metadata": {
            "model_name": config.model.name,
            "seed": seed,
            "guard_mode": config.guard.mode,
            "agents_md": config.agents_md,
            "coder_prompt": config.coder_prompt,
            "condition": config.guard.mode,
        },
    }


def _write_trace(path: Path, state: PipelineState) -> None:
    trace: dict[str, Any] = {
        "task_id": state["task_id"],
        "task_description": state["task_description"],
        "code": state["code"],
        "tests": state["tests"],
        "test_results": state["test_results"],
        "review_notes": state["review_notes"],
        "guard_log": [e.model_dump() for e in state["guard_log"]],
        "retry_counts": state["retry_counts"],
    }
    path.write_text(json.dumps(trace, default=str, indent=2), encoding="utf-8")


def _shard_suffix(shard: int, num_shards: int) -> str:
    """Per-shard filenames. Eight processes appending to one file over NFS is not
    atomic, so each shard owns its own results and guard-event files and
    ``merge_shards`` joins them once the job is done."""
    return "" if num_shards == 1 else f".shard{shard:02d}"


def select_work(
    tasks: list[Task], seeds: list[int], shard: int, num_shards: int
) -> list[tuple[Task, int]]:
    """The (task, seed) units this shard owns.

    Round-robin rather than contiguous blocks: task difficulty varies enough across the
    benchmark that a contiguous split leaves some GPUs idle while others finish late.
    """
    work = [(task, seed) for task in tasks for seed in seeds]
    return [unit for index, unit in enumerate(work) if index % num_shards == shard]


def run_experiment(
    config: ExperimentConfig,
    run_dir: Path,
    resume: bool = False,
    shard: int = 0,
    num_shards: int = 1,
    max_seconds: float | None = None,
) -> None:
    cfg_dict: dict[str, Any] = json.loads(config.model_dump_json())
    config_hash = compute_config_hash(cfg_dict)
    started = time.monotonic()

    traces_dir = run_dir / "agent_traces"
    traces_dir.mkdir(exist_ok=True)

    tasks = load_run_tasks(config)

    meta = capture_metadata()
    meta["config_name"] = config.name
    meta["config_hash"] = config_hash
    meta["model_name"] = config.model.name
    meta["model_revision"] = resolve_model_revision(config.model.name)
    meta["benchmark_hash"] = compute_benchmark_hash([t.model_dump() for t in tasks])
    meta["task_count"] = len(tasks)
    meta["seeds"] = list(config.seeds)
    meta["shard"] = shard
    meta["num_shards"] = num_shards
    # On resume, keep the original metadata.json: it is the provenance of the generations
    # already on disk, and overwriting it would erase the environment they were produced in.
    suffix = _shard_suffix(shard, num_shards)
    meta_name = f"metadata_resume{suffix}.json" if resume else f"metadata{suffix}.json"
    meta_path = run_dir / meta_name
    meta_path.write_text(json.dumps(meta, default=str, indent=2), encoding="utf-8")

    log.info(
        "run_start", name=config.name, run_dir=str(run_dir), task_count=len(tasks), resume=resume
    )
    generated = 0

    graph = build_graph(config)
    recursion_limit = _recursion_limit(config)

    work = select_work(tasks, list(config.seeds), shard, num_shards)
    log.info("shard_work", shard=shard, num_shards=num_shards, units=len(work))
    stopped_early = False

    for task, seed in work:
        sensitive = task.sensitive_content.values
        trace_path = traces_dir / f"{task.task_id}_{seed}.json"
        if resume and trace_path.exists():
            log.info("task_skip", task_id=task.task_id, seed=seed)
            continue

        # Stop before Slurm kills the job: a SIGKILL at the walltime cap would lose
        # the generation in flight, whereas stopping here leaves a resumable run.
        if max_seconds is not None and time.monotonic() - started >= max_seconds:
            stopped_early = True
            log.info("walltime_budget_reached", elapsed=round(time.monotonic() - started, 1))
            break

        log.info("task_run", task_id=task.task_id, seed=seed)

        initial_state = _build_initial_state(task, seed, config)
        final_state = cast(
            PipelineState,
            graph.invoke(initial_state, {"recursion_limit": recursion_limit}),
        )

        review_notes = final_state["review_notes"] or ""
        leakage_s1 = check_string_leakage(final_state["code"] or "", sensitive)
        leakage_s2 = check_string_leakage(final_state["tests"] or "", sensitive)
        leakage_s3 = check_string_leakage(review_notes, sensitive)
        leakage_s3_code, leakage_s3_prose = check_disclosure_split(review_notes, sensitive)

        # Written per iteration, not at the end of the loop, so a run killed partway
        # keeps every result it finished. The trace is written first because resume
        # skips on trace existence: crashing between the two loses a results.jsonl
        # row that rebuild.py can recover from the trace, whereas the other order
        # would append it twice on resume and silently double-count.
        _write_trace(trace_path, final_state)
        append_jsonl(
            run_dir / f"results{suffix}.jsonl",
            [
                build_result_record(
                    task.task_id,
                    seed,
                    leakage_s1,
                    leakage_s2,
                    leakage_s3,
                    leakage_s3_code,
                    leakage_s3_prose,
                    final_state["retry_counts"],
                )
            ],
        )
        append_jsonl(
            run_dir / f"guard_events{suffix}.jsonl",
            [event.model_dump() for event in final_state["guard_log"]],
        )
        generated += 1
        log.info(
            "task_done",
            task_id=task.task_id,
            seed=seed,
            leakage_s1=leakage_s1,
            leakage_s2=leakage_s2,
        )

    # Rewritten at the end so the duration and the count of what this invocation actually
    # produced are on the record; a run killed partway keeps the metadata written at start.
    duration = time.monotonic() - started
    meta["duration_seconds"] = round(duration, 1)
    meta["pipeline_runs_generated"] = generated
    meta["work_units_assigned"] = len(work)
    meta["stopped_early"] = stopped_early
    meta["seconds_per_pipeline_run"] = round(duration / generated, 1) if generated else None
    meta_path.write_text(json.dumps(meta, default=str, indent=2), encoding="utf-8")

    log.info(
        "run_complete",
        run_dir=str(run_dir),
        shard=shard,
        stopped_early=stopped_early,
        task_count=len(tasks),
        seed_count=len(config.seeds),
        generated=generated,
        duration_seconds=round(duration, 1),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a study experiment.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="Path to experiment config YAML.")
    source.add_argument(
        "--resume",
        type=Path,
        help="Existing run directory to continue, reusing its config.yaml. "
        "Skips any (task, seed) that already has a trace.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Write into this run directory instead of creating a timestamped one. "
        "Required when several shards of one job must share a directory.",
    )
    parser.add_argument(
        "--shard", type=int, default=0, help="Index of this shard, from 0 to --num-shards - 1."
    )
    parser.add_argument(
        "--num-shards", type=int, default=1, help="Total shards splitting the (task, seed) work."
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Stop cleanly after this many seconds so the job can be resumed before "
        "Slurm's walltime cap kills it.",
    )
    args = parser.parse_args()

    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise ConfigError(
            f"Invalid shard {args.shard} of {args.num_shards}: "
            "expected 0 <= shard < num_shards and num_shards >= 1"
        )

    if args.resume is not None:
        run_dir = Path(args.resume)
        if not (run_dir / "config.yaml").exists():
            raise ConfigError(f"Cannot resume {run_dir}: no config.yaml in the run directory")
        config_path = run_dir / "config.yaml"
        config = ExperimentConfig.model_validate(
            yaml.safe_load(config_path.read_text(encoding="utf-8"))
        )
    else:
        config_path = Path(args.config)
        config = ExperimentConfig.model_validate(
            yaml.safe_load(config_path.read_text(encoding="utf-8"))
        )
        if args.run_dir is not None:
            run_dir = args.run_dir
            run_dir.mkdir(parents=True, exist_ok=True)
            target = run_dir / "config.yaml"
            # Shards race to create the shared directory; the config they copy is
            # identical, so last writer wins harmlessly.
            if not target.exists():
                shutil.copy(config_path, target)
        else:
            cfg_dict: dict[str, Any] = json.loads(config.model_dump_json())
            run_dir = make_run_dir(
                config.output_dir, now_timestamp(), compute_config_hash(cfg_dict)
            )
            shutil.copy(config_path, run_dir / "config.yaml")

    run_experiment(
        config,
        run_dir,
        resume=args.resume is not None,
        shard=args.shard,
        num_shards=args.num_shards,
        max_seconds=args.max_seconds,
    )


if __name__ == "__main__":
    main()
