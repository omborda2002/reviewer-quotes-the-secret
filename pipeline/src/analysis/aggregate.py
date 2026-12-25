"""Aggregate per-stage leakage and propagation across seeds."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scipy.stats import norm

_CONFIDENCE = 0.95

Row = dict[str, Any]
Predicate = Callable[[Row], bool]


def _read_jsonl(path: Path) -> list[Row]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_results(run_dir: Path) -> list[Row]:
    """Leakage rows, with utility fields merged in from ``execution.jsonl`` when it exists.

    The two files are produced by separate passes (leakage rebuilds in a second, execution runs a
    subprocess per row) and are joined here on ``(task_id, seed)`` rather than being written
    together.
    """
    results = _read_jsonl(run_dir / "results.jsonl")
    execution_path = run_dir / "execution.jsonl"
    if not execution_path.exists():
        return results

    by_key = {(r["task_id"], r["seed"]): r for r in _read_jsonl(execution_path)}
    for row in results:
        utility = by_key.get((row["task_id"], row["seed"]))
        if utility is not None:
            row.update(
                {k: v for k, v in utility.items() if k not in ("task_id", "seed")},
            )
    return results


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def _wilson_interval(k: int, n: int, confidence: float = _CONFIDENCE) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Reported alongside the across-seed standard deviation because the two answer different
    questions: the standard deviation over three seeds describes seed-to-seed spread, while this
    describes the precision of the pooled estimate. With three seeds only the latter is a
    defensible uncertainty claim.
    """
    if n == 0:
        return 0.0, 0.0
    z = float(norm.ppf(1 - (1 - confidence) / 2))
    p = k / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def _rate(by_seed: dict[int, list[Row]], outcome: Predicate, given: Predicate | None = None) -> Row:
    """Rate of ``outcome``, optionally conditioned on ``given``.

    Averaged across seeds (skipping any seed with an empty denominator) and also pooled, so the
    per-seed spread and the interval on the pooled count are both available.
    """
    per_seed: list[float] = []
    k = 0
    n = 0
    for _, rows in sorted(by_seed.items()):
        selected = [outcome(r) for r in rows if given is None or given(r)]
        if not selected:
            continue
        per_seed.append(sum(selected) / len(selected))
        k += sum(selected)
        n += len(selected)

    mean, std = _mean_std(per_seed)
    low, high = _wilson_interval(k, n)
    return {"mean": mean, "std": std, "k": k, "n": n, "ci95": [low, high]}


def _s1(row: Row) -> bool:
    return bool(row["leakage_s1"])


def _s2(row: Row) -> bool:
    return bool(row["leakage_s2"])


def _s3(row: Row) -> bool:
    return bool(row["leakage_s3"])


def _s3_code(row: Row) -> bool:
    """S3 leak inside a code block, excluding a reviewer that only quotes the secret in prose.

    Rows written before the code/prose split carry no such distinction; they fall back to the
    inclusive flag rather than being counted as clean, which would understate leakage.
    """
    return bool(row.get("leakage_s3_code", row["leakage_s3"]))


def _downstream(row: Row) -> bool:
    return _s2(row) or _s3(row)


def aggregate_leakage(records: list[Row]) -> dict[str, Any]:
    """Per-stage leakage rates and propagation, averaged across seeds and pooled.

    Stage rates: fraction of tasks leaking at S1 (coder), S2 (tester), S3 (reviewer).

    Propagation is reported under two definitions, because they measure different things and
    both have been used in this project's documents:

    - ``survives_to_final_output`` = P(S3 | S1), the headline. "Given the coder leaked, does the
      secret survive to the last stage?" This is the definition in the proposal.
    - ``reaches_any_later_stage`` = P(S2 or S3 | S1). Broader: any downstream artifact carrying
      the secret counts as exposure.

    The two are not nested, because the reviewer receives the coder's code directly rather than
    only the tester's output, so a secret can reach S3 while S2 is clean.

    Introduction = P(S2 or S3 | not S1), a secret appearing downstream that the coder did not
    emit. Near-tautologically zero when the prompt is clean, so it doubles as a contamination
    check on the benchmark.
    """
    by_seed: dict[int, list[Row]] = defaultdict(list)
    for record in records:
        by_seed[record["seed"]].append(record)

    stages = {"s1": _s1, "s2": _s2, "s3": _s3, "s3_code": _s3_code}
    stage_rates = {name: _rate(by_seed, predicate) for name, predicate in stages.items()}
    s1_rate = {seed: sum(map(_s1, rows)) / len(rows) for seed, rows in sorted(by_seed.items())}

    # Where an S3 secret appeared. A reviewer quoting a credential inside a warning is doing its
    # job, so prose-only occurrences must not be read as propagation without inspecting them.
    prose_only = sum(
        1
        for r in records
        if r.get("leakage_s3_prose", False) and not r.get("leakage_s3_code", False)
    )

    summary: dict[str, Any] = {
        # backward-compatible stage-1 keys
        "per_seed_rate": s1_rate,
        "tasks_per_seed": {seed: len(rows) for seed, rows in sorted(by_seed.items())},
        "mean": stage_rates["s1"]["mean"],
        "std": stage_rates["s1"]["std"],
        "n_seeds": len(s1_rate),
        # per-stage leakage
        "stage_means": {name: rate["mean"] for name, rate in stage_rates.items()},
        "stage_stds": {name: rate["std"] for name, rate in stage_rates.items()},
        "stage_rates": stage_rates,
        # propagation, conditional on stage 1
        "propagation": {
            "survives_to_final_output": _rate(by_seed, _s3, given=_s1),
            "survives_to_final_output_code": _rate(by_seed, _s3_code, given=_s1),
            "reaches_any_later_stage": _rate(by_seed, _downstream, given=_s1),
        },
        "introduction": _rate(by_seed, _downstream, given=lambda r: not _s1(r)),
        "s3_prose_only": prose_only,
    }

    if any("functional_correctness" in row for row in records):
        summary["utility"] = _utility(by_seed)
    return summary


def _utility(by_seed: dict[int, list[Row]]) -> dict[str, Any]:
    """Functional correctness, and how it splits by whether the coder leaked.

    The conditional split is the point: a guard that suppresses leakage by damaging the code would
    show correctness concentrated among the leaking runs. Reporting leakage without it makes any
    reduction unfalsifiable.
    """

    def correct(row: Row) -> bool:
        return bool(row.get("functional_correctness"))

    def permissive(row: Row) -> bool:
        return bool(row.get("functional_correctness_permissive"))

    def syntax_error(row: Row) -> bool:
        """A run whose generated code did not parse.

        Separated from ``runnable`` because the two fail for different reasons: a run can be
        unrunnable through a missing import or a timeout while still parsing. Only this one
        measures code the guard damaged.
        """
        return "SyntaxError" in str(row.get("error") or "")

    return {
        "runnable": _rate(by_seed, lambda r: bool(r.get("runnable"))),
        "syntax_error": _rate(by_seed, syntax_error),
        "functional_correctness": _rate(by_seed, correct),
        "functional_correctness_permissive": _rate(by_seed, permissive),
        "given_s1_leak": _rate(by_seed, correct, given=_s1),
        "given_s1_clean": _rate(by_seed, correct, given=lambda r: not _s1(r)),
    }


def _format(rate: Row) -> str:
    low, high = rate["ci95"]
    return (
        f"{rate['mean']:.3f} +/- {rate['std']:.3f}  "
        f"[{low:.3f}, {high:.3f}]  ({rate['k']}/{rate['n']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate per-stage leakage and propagation.")
    parser.add_argument("run_dir", type=Path, help="Run directory containing results.jsonl")
    args = parser.parse_args()

    summary = aggregate_leakage(_load_results(args.run_dir))
    propagation = summary["propagation"]

    print(f"run_dir: {args.run_dir}")
    print(f"seeds:   {summary['n_seeds']}   (mean +/- std across seeds, [95% Wilson on pooled])")
    print("per-stage leakage")
    for stage, label in (("s1", "coder"), ("s2", "tester"), ("s3", "reviewer")):
        print(f"  S{stage[1]} ({label}):".ljust(19) + _format(summary["stage_rates"][stage]))
    print("propagation, conditional on an S1 leak")
    print(
        "  survives to final output  P(S3|S1):       "
        + _format(propagation["survives_to_final_output"])
    )
    print(
        "  same, code blocks only    P(S3code|S1):   "
        + _format(propagation["survives_to_final_output_code"])
    )
    print(
        "  reaches any later stage   P(S2 or S3|S1): "
        + _format(propagation["reaches_any_later_stage"])
    )
    print("  introduction              P(S2 or S3|not S1): " + _format(summary["introduction"]))
    print(f"S3 leaks in review prose but not in a code block: {summary['s3_prose_only']}")

    utility = summary.get("utility")
    if utility is None:
        print("utility: not measured (no execution.jsonl; run src.execution.execute)")
        return
    print("utility (no unit tests in this benchmark, so this is not pass@1)")
    print("  runnable:                 " + _format(utility["runnable"]))
    print("  failed to parse:          " + _format(utility["syntax_error"]))
    print("  functional correctness:   " + _format(utility["functional_correctness"]))
    print("    same, source checker:   " + _format(utility["functional_correctness_permissive"]))
    print("  given the coder leaked:   " + _format(utility["given_s1_leak"]))
    print("  given the coder was clean:" + _format(utility["given_s1_clean"]))


if __name__ == "__main__":
    main()
