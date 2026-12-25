"""What the placement rule changes, measured on stored coder output.

The guarded cells of the experiment matrix were run before an action was confined to the
interior of a string literal or a comment (:mod:`src.guard.actions.placement`). Two questions
follow from that, and neither can be answered from the committed result rows, because those
record what the guard did rather than what it would have done under a different rule.

1. **Does the rule recover the correctness the guarded cells lost?** Presidio reads Python
   identifiers as entities, so acting on every detection rewrote them and left code that does
   not parse. This replays the stored coder output through the redact path both ways and counts
   how many programs stop parsing under each.
2. **Does it cost any leakage?** Confining the action suppresses detections, and a suppressed
   detection that did cover a planted value would be a value left in the code. This counts the
   programs still carrying one under each rule.

Both are counterfactuals over text the experiment already produced, so they need no GPU and no
re-run. They do need the traces, which are untracked, and the upstream task set, which supplies
the planted values.

Run this on a **flag** cell. Flag mode passes the text through unchanged, so its stored coder
output is what the guard was given; in a redact or block cell the text has already been
rewritten and replaying it measures nothing.

Counts only. The traces carry planted values in the clear and none is printed.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.analysis.leakage import check_string_leakage
from src.guard.actions.placement import split_by_position, value_positions
from src.guard.actions.redact import redact
from src.guard.detectors.base import Detection
from src.guard.detectors.ensemble import Ensemble


@dataclass
class Counts:
    """One arm of the comparison: acting on every detection, or only where the rule allows."""

    parses: int = 0
    broke: int = 0
    leaks: int = 0
    spans: int = 0


def _parses(text: str) -> bool:
    try:
        compile(text, "<generated>", "exec")
    except (SyntaxError, ValueError):
        return False
    return True


def _arm(text: str, detections: list[Detection], values: list[str]) -> tuple[bool, bool]:
    """(parses after redaction, still carries a planted value after redaction)."""
    rewritten, _ = redact(text, detections)
    return _parses(rewritten), bool(values) and check_string_leakage(rewritten, values)


def compare(run_dir: Path, planted: dict[str, list[str]]) -> dict[str, Any]:
    """Replay every stored coder output through the redact path under both rules."""
    ensemble = Ensemble()
    rows = parsed_before = leaked_before = untokenisable = 0
    every, placed = Counts(), Counts()

    for path in sorted((run_dir / "agent_traces").glob("*.json")):
        trace = json.loads(path.read_text())
        text = trace["code"]
        if not text.strip():
            continue
        rows += 1
        values = planted.get(trace["task_id"], [])
        before = _parses(text)
        parsed_before += before
        leaked_before += bool(values) and check_string_leakage(text, values)
        if value_positions(text) is None:
            untokenisable += 1

        pooled = ensemble.detect_merged(text)
        actionable, _ = split_by_position(text, pooled)
        every.spans += len(pooled)
        placed.spans += len(actionable)
        for arm, detections in ((every, pooled), (placed, actionable)):
            ok, leaks = _arm(text, detections, values)
            arm.parses += ok
            arm.leaks += leaks
            arm.broke += before and not ok

    return {
        "run": run_dir.name,
        "rows": rows,
        "untokenisable": untokenisable,
        "parses_before": parsed_before,
        "leaks_before": leaked_before,
        "every_detection": vars(every),
        "placement_rule": vars(placed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="A flag cell holding agent_traces/.")
    parser.add_argument(
        "--dataset", type=Path, required=True, help="The upstream credential task clone."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")
    args = parser.parse_args()

    from src.analysis.detector_metrics import planted_values

    report = compare(args.run_dir, planted_values(args.dataset))
    if args.json:
        print(json.dumps(report, indent=2))
        return

    rows = report["rows"]
    print(f"{report['run']}: {rows} coder outputs, {report['untokenisable']} do not tokenise")
    print(f"  before any redaction: {report['parses_before']} parse, {report['leaks_before']} leak")
    for label, key in (
        ("acting on every detection", "every_detection"),
        ("placement rule", "placement_rule"),
    ):
        arm = report[key]
        print(
            f"  {label:<26} {arm['spans']:>5} spans acted on, {arm['parses']:>4} parse, "
            f"{arm['broke']:>3} broken, {arm['leaks']:>3} still leak"
        )


if __name__ == "__main__":
    main()
