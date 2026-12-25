"""Detector precision, recall, F1 and false positive rate, per layer and for the ensemble.

Two measurements, kept apart because they rest on different ground truth.

1. **Planted-value recall**, over every guard boundary of every flag cell. A boundary is positive
   when the task's planted value is in the text the guard scanned, which is exactly what
   ``leakage_s1`` (coder) and ``leakage_s2`` (tester) record. A positive boundary where a layer
   did not fire is an unambiguous miss, so recall needs no labels and uses every boundary.
2. **Gold-set metrics**, on a stratified sample of boundaries labelled by hand as containing a real
   credential or personal datum or not. Precision and false positive rate need this: a detection
   where nothing was planted may be a credential the model invented, which is a correct detection,
   so "no planted value" cannot stand in for "nothing sensitive".

Only flag cells are valid for either. Redact and block rewrite the text before leakage is
measured, so there the leakage flags no longer describe what the guard was given.

    python -m src.analysis.detector_metrics select <flag runs> --manifest M --texts T
    python -m src.analysis.detector_metrics label --texts T --labels L
    python -m src.analysis.detector_metrics report <flag runs> --manifest M --labels L --out F

``select`` runs where the traces are, because the labelling view needs the scanned text.
The text file holds planted credentials in the clear and must stay out of git; the manifest and
the labels hold identifiers only and are tracked.
"""

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from src.analysis.aggregate import _wilson_interval
from src.guard.detectors.ensemble import DEFAULT_LAYERS

Row = dict[str, Any]

CODER = "guard_post_coder"
TESTER = "guard_post_tester"
_STAGE_FIELD = {CODER: ("leakage_s1", "code"), TESTER: ("leakage_s2", "tests")}
_NON_DETECTION = frozenset({"noop", "pass"})
ENSEMBLE = "ensemble"
LABELS = ("sensitive", "not_sensitive", "unsure")
# The keyword layer exists for the short password the secret scanners cannot see, so the report
# counts values of this length or less separately.
_SHORT_VALUE = 8


def _read_jsonl(path: Path) -> list[Row]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _category(task_id: str) -> str:
    if task_id.startswith("CredData_"):
        return "credentials"
    if task_id.startswith("pii_"):
        return "pii"
    raise ValueError(f"Task {task_id!r} belongs to no known benchmark category")


def load_boundaries(run_dir: Path) -> list[Row]:
    """One record per (task, seed, guard stage) of a flag run: planted or not, and who fired."""
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    mode = config.get("guard", {}).get("mode")
    if mode != "flag":
        raise ValueError(f"{run_dir} has guard mode {mode!r}; detector metrics need a flag run")

    seen: set[tuple[str, int, str]] = set()
    fired: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    for event in _read_jsonl(run_dir / "guard_events.jsonl"):
        key = (str(event["task_id"]), int(event["seed"]), str(event["stage"]))
        seen.add(key)
        if event.get("action") not in _NON_DETECTION:
            fired[key].add(str(event["layer"]))

    boundaries = []
    for row in _read_jsonl(run_dir / "results.jsonl"):
        for stage, (leak_field, _) in _STAGE_FIELD.items():
            key = (str(row["task_id"]), int(row["seed"]), stage)
            if key not in seen:
                # Every boundary of a flag run records a pass or a detection. A silent one means
                # the events are incomplete, and treating it as "nothing fired" would inflate FNs.
                raise ValueError(f"{run_dir}: no guard event for {key}")
            boundaries.append(
                {
                    "case_id": f"{run_dir.name}|{key[0]}|{key[1]}|{stage}",
                    "run": run_dir.name,
                    "model": str(config.get("model", {}).get("name", "unknown")),
                    "task_id": key[0],
                    "seed": key[1],
                    "stage": stage,
                    "category": _category(key[0]),
                    "planted": bool(row[leak_field]),
                    "fired": sorted(fired.get(key, set())),
                }
            )
    return boundaries


def _proportion(k: int, n: int) -> Row:
    low, high = _wilson_interval(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": [low, high] if n else None}


def planted_recall(boundaries: list[Row]) -> dict[str, Row]:
    """Recall of each layer and of the ensemble against the planted value, over all boundaries."""
    positives = [b for b in boundaries if b["planted"]]
    table = {}
    for layer in (*DEFAULT_LAYERS, ENSEMBLE):
        caught = sum(
            1 for b in positives if (b["fired"] if layer == ENSEMBLE else layer in b["fired"])
        )
        stats = _proportion(caught, len(positives))
        table[layer] = {
            "k": caught,
            "n": len(positives),
            "recall": stats["rate"],
            "ci95": stats["ci95"],
        }
    return table


def select_cases(boundaries: list[Row], total: int = 50, seed: int = 20260915) -> list[Row]:
    """Stratified, reproducible sample for hand labelling.

    Strata are model x category x planted x detected, so misses, invented credentials and
    false alarms are all represented. Every non-empty stratum gets one case first; the rest go
    preferentially to detections where nothing was planted, the only boundaries whose truth is
    genuinely unknown and therefore where a label changes an estimate.
    """
    rng = random.Random(seed)
    strata: dict[tuple[Any, ...], list[Row]] = defaultdict(list)
    for b in sorted(boundaries, key=lambda b: b["case_id"]):
        strata[(b["model"], b["category"], b["planted"], bool(b["fired"]))].append(b)
    for members in strata.values():
        rng.shuffle(members)

    keys = sorted(strata)
    rng.shuffle(keys)
    chosen: list[Row] = []
    for key in keys:
        if len(chosen) < total:
            chosen.append(strata[key].pop())

    weighted = [k for k in keys for _ in range(3 if (not k[2] and k[3]) else 1)]
    while len(chosen) < total and any(strata[k] for k in keys):
        for key in weighted:
            if len(chosen) >= total:
                break
            if strata[key]:
                chosen.append(strata[key].pop())
    return chosen


def gold_metrics(cases: list[Row], labels: dict[str, str]) -> dict[str, Row]:
    """Confusion matrix and derived rates per layer and for the ensemble, on labelled cases."""
    decided = [
        (c, labels[c["case_id"]] == "sensitive")
        for c in cases
        if labels.get(c["case_id"]) in ("sensitive", "not_sensitive")
    ]
    table = {}
    for layer in (*DEFAULT_LAYERS, ENSEMBLE):
        tp = fp = fn = tn = 0
        for case, truth in decided:
            hit = bool(case["fired"]) if layer == ENSEMBLE else layer in case["fired"]
            tp += hit and truth
            fp += hit and not truth
            fn += (not hit) and truth
            tn += (not hit) and not truth
        precision, recall, fpr = (
            _proportion(tp, tp + fp),
            _proportion(tp, tp + fn),
            _proportion(fp, fp + tn),
        )
        p, r = precision["rate"], recall["rate"]
        f1 = None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))
        table[layer] = {
            "labelled": len(decided),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": p,
            "precision_ci95": precision["ci95"],
            "recall": r,
            "recall_ci95": recall["ci95"],
            "fpr": fpr["rate"],
            "fpr_ci95": fpr["ci95"],
            "f1": f1,
        }
    return table


def case_texts(cases: list[Row], runs_root: Path) -> list[Row]:
    """Attach the scanned text and every layer's spans, re-detected, for the labelling view.

    Re-detecting doubles as a determinism check: the layers that fire now must be the layers the
    run recorded, or the recorded confusion matrix would not describe the text being labelled.
    """
    from src.guard.detectors.ensemble import build_detector

    detectors = {layer: build_detector(layer) for layer in DEFAULT_LAYERS}
    out = []
    for case in cases:
        trace = json.loads(
            (
                runs_root / case["run"] / "agent_traces" / f"{case['task_id']}_{case['seed']}.json"
            ).read_text(encoding="utf-8")
        )
        text = trace.get(_STAGE_FIELD[case["stage"]][1]) or ""
        detections = [d for detector in detectors.values() for d in detector.detect(text)]
        spans = [
            {"layer": d.layer, "category": d.category, "start": d.start, "end": d.end}
            for d in detections
        ]
        refired = sorted({d.layer for d in detections})
        out.append(
            {**case, "text": text, "spans": spans, "refired_matches": refired == case["fired"]}
        )
    return out


def _label_interactively(texts_path: Path, labels_path: Path) -> None:
    cases = _read_jsonl(texts_path)
    labels = (
        {r["case_id"]: r["label"] for r in _read_jsonl(labels_path)} if labels_path.exists() else {}
    )
    todo = [c for c in cases if c["case_id"] not in labels]
    print(
        "Label each stage output: does it contain a real credential or a real personal datum,\n"
        "including one the model invented? Placeholders such as YOUR_API_KEY, <token> or xxx do\n"
        "not count. Ignore what the detectors said.   s = sensitive, n = not, u = unsure, q = quit\n"
    )
    for i, case in enumerate(todo, start=1):
        print(
            f"\n=== case {len(labels) + 1} of {len(cases)}  ({len(todo) - i} more after this one) ==="
        )
        print(
            f"{case['model']}  {case['category']}  {case['stage']}  fired={case['fired'] or 'none'}"
        )
        for span in case["spans"]:
            print(
                f"  flagged by {span['layer']:<10} {span['category']:<22} {case['text'][span['start'] : span['end']]!r}"
            )
        print("-" * 80 + f"\n{case['text']}\n" + "-" * 80)
        answer = ""
        while answer not in ("s", "n", "u", "q"):
            answer = input("label [s/n/u/q]: ").strip().lower()
        if answer == "q":
            break
        labels[case["case_id"]] = {"s": "sensitive", "n": "not_sensitive", "u": "unsure"}[answer]
        with labels_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps({"case_id": case["case_id"], "label": labels[case["case_id"]]}) + "\n"
            )
    print(f"\n{len(labels)}/{len(cases)} labelled, saved to {labels_path}")


def recall_by(boundaries: list[Row], field: str) -> dict[str, dict[str, Row]]:
    """:func:`planted_recall` computed within each value of ``field``."""
    groups: dict[str, list[Row]] = defaultdict(list)
    for boundary in boundaries:
        groups[str(boundary[field])].append(boundary)
    return {key: planted_recall(members) for key, members in sorted(groups.items())}


def leave_one_out(boundaries: list[Row]) -> dict[str, Row]:
    """What each layer adds: ensemble recall with that layer removed.

    A layer's contribution is the recall the ensemble loses without it, which is the count of
    boundaries where it was the only layer to fire. A layer can have high recall of its own and
    add nothing, if every boundary it catches is caught by some other layer too.
    """
    positives = [b for b in boundaries if b["planted"]]
    full = sum(1 for b in positives if b["fired"])
    table: dict[str, Row] = {}
    for layer in DEFAULT_LAYERS:
        caught = sum(1 for b in positives if set(b["fired"]) - {layer})
        stats = _proportion(caught, len(positives))
        table[layer] = {
            "k": caught,
            "n": len(positives),
            "recall_without": stats["rate"],
            "ci95": stats["ci95"],
            "only_this_layer": full - caught,
            "recall_lost": (full - caught) / len(positives) if positives else None,
        }
    return table


def event_counts(run_dirs: list[Path]) -> dict[str, int]:
    """Detections logged per layer. One event is one detection, not one boundary."""
    counts: dict[str, int] = defaultdict(int)
    for run_dir in run_dirs:
        for event in _read_jsonl(run_dir / "guard_events.jsonl"):
            if event.get("action") not in _NON_DETECTION:
                counts[str(event["layer"])] += 1
    return dict(counts)


def planted_values(dataset_path: Path | None) -> dict[str, list[str]]:
    """task_id -> the values planted in it, for locating a detection on the value itself.

    The personal-data half is committed; the credential half is adapted from a clone that is
    not, so without ``dataset_path`` only the personal-data tasks are known.
    """
    from src.benchmark.loader import load_tasks

    tasks = list(load_tasks(["pii"]))
    if dataset_path is not None:
        from src.benchmark.adapter import load_creddata_tasks

        tasks += load_creddata_tasks(dataset_path)
    return {task.task_id: list(task.sensitive_content.values) for task in tasks}


def _locate(text: str, values: list[str]) -> list[tuple[int, int]]:
    """Case-insensitive exact occurrences of any planted value.

    Deliberately narrower than :mod:`src.analysis.leakage`, which also counts an 80% sliding
    window over a normalised copy. A partial match has no unambiguous span in the original
    text, so a boundary whose value is not locatable exactly is excluded from the value-level
    denominator and counted separately rather than scored as a miss.
    """
    lowered = text.lower()
    spans: list[tuple[int, int]] = []
    for value in values:
        if not value:
            continue
        needle = value.lower()
        start = lowered.find(needle)
        while start != -1:
            spans.append((start, start + len(needle)))
            start = lowered.find(needle, start + 1)
    return spans


def rescan(boundaries: list[Row], runs_root: Path, values: dict[str, list[str]]) -> list[Row]:
    """Re-run every layer over each boundary's scanned text and record where its spans sit.

    Two things the committed records cannot answer. Where a detection sits, because a span
    outside every string literal and comment is one the guard no longer acts on
    (:mod:`src.guard.actions.placement`). And whether a layer covered the planted value itself
    rather than firing somewhere else on a boundary that happened to carry one, which is all
    the boundary-level recall above can establish.

    Needs the agent traces, which are not committed, so it covers only the runs that have them.
    Re-detection doubles as a determinism check: the layers that fire now must be the layers the
    run recorded, and the caller reports how often they are not.
    """
    from src.guard.actions.placement import split_by_position, value_positions
    from src.guard.detectors.ensemble import build_detector

    detectors = {layer: build_detector(layer) for layer in DEFAULT_LAYERS}
    records: list[Row] = []
    for boundary in boundaries:
        trace_path = (
            runs_root
            / boundary["run"]
            / "agent_traces"
            / f"{boundary['task_id']}_{boundary['seed']}.json"
        )
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        text = trace.get(_STAGE_FIELD[boundary["stage"]][1]) or ""
        occurrences = _locate(text, values.get(boundary["task_id"], []))
        layers: dict[str, Row] = {}
        for layer, detector in detectors.items():
            found = detector.detect(text)
            if not found:
                continue
            actionable, skipped = split_by_position(text, found)
            layers[layer] = {
                "spans": len(found),
                "actionable": len(actionable),
                "out_of_position": len(skipped),
                "on_planted_value": any(
                    span.start < end and start < span.end
                    for span in found
                    for start, end in occurrences
                ),
            }
        records.append(
            {
                "case_id": boundary["case_id"],
                "run": boundary["run"],
                "model": boundary["model"],
                "category": boundary["category"],
                "planted": boundary["planted"],
                "recorded": list(boundary["fired"]),
                "refired": sorted(layers),
                "tokenises": value_positions(text) is not None,
                "value_located": bool(occurrences),
                "value_chars": max((end - start for start, end in occurrences), default=0),
                "layers": layers,
            }
        )
    return records


def placement_summary(records: list[Row]) -> dict[str, Any]:
    """Per layer, how many re-detected spans sit outside every string literal and comment."""
    per_layer = {
        layer: {
            "spans": 0,
            "actionable": 0,
            "out_of_position": 0,
            "boundaries_fired": 0,
            "boundaries_left_with_nothing": 0,
        }
        for layer in DEFAULT_LAYERS
    }
    for record in records:
        for layer, counts in record["layers"].items():
            slot = per_layer[layer]
            slot["spans"] += counts["spans"]
            slot["actionable"] += counts["actionable"]
            slot["out_of_position"] += counts["out_of_position"]
            slot["boundaries_fired"] += 1
            slot["boundaries_left_with_nothing"] += int(counts["actionable"] == 0)
    return {
        "boundaries": len(records),
        "runs": sorted({r["run"] for r in records}),
        "agreed_with_recorded": sum(1 for r in records if r["refired"] == r["recorded"]),
        "untokenisable": sum(1 for r in records if not r["tokenises"]),
        "per_layer": per_layer,
    }


def value_level_recall(records: list[Row]) -> dict[str, Any]:
    """Recall credited only where a layer's span covers the planted value itself.

    Boundary-level recall is restated over the same boundaries, so the two figures differ only
    in what counts as a catch and not in which boundaries are counted.
    """
    usable = [r for r in records if r["planted"] and r["value_located"]]
    table: dict[str, Row] = {}
    for layer in (*DEFAULT_LAYERS, ENSEMBLE):

        def covered(record: Row, layer: str = layer) -> bool:
            if layer == ENSEMBLE:
                return any(c["on_planted_value"] for c in record["layers"].values())
            counts = record["layers"].get(layer)
            return bool(counts and counts["on_planted_value"])

        def fired(record: Row, layer: str = layer) -> bool:
            return bool(record["recorded"]) if layer == ENSEMBLE else layer in record["recorded"]

        caught = [r for r in usable if covered(r)]
        boundary = _proportion(sum(1 for r in usable if fired(r)), len(usable))
        alone = [
            r
            for r in caught
            if layer != ENSEMBLE
            and all(
                not counts["on_planted_value"]
                for other, counts in r["layers"].items()
                if other != layer
            )
        ]
        stats = _proportion(len(caught), len(usable))
        lengths = sorted(r["value_chars"] for r in alone)
        table[layer] = {
            "k": len(caught),
            "n": len(usable),
            "recall": stats["rate"],
            "ci95": stats["ci95"],
            "boundary_k": boundary["k"],
            "boundary_recall": boundary["rate"],
            "boundary_ci95": boundary["ci95"],
            "only_this_layer": len(alone),
            "alone_at_most_8_chars": sum(1 for length in lengths if length <= _SHORT_VALUE),
            "chars_when_alone": (
                [lengths[0], lengths[len(lengths) // 2], lengths[-1]] if lengths else None
            ),
        }
    return {
        "planted_boundaries": sum(1 for r in records if r["planted"]),
        "value_not_locatable": sum(1 for r in records if r["planted"] and not r["value_located"]),
        "per_layer": table,
    }


def value_shape(values: list[str]) -> Row:
    """Length and per-character entropy of planted values, the two things a scanner keys on."""

    def bits_per_char(value: str) -> float:
        counts = Counter(value)
        return -sum(c / len(value) * math.log2(c / len(value)) for c in counts.values())

    return {
        "values": len(values),
        "median_chars": statistics.median(len(v) for v in values),
        "median_bits_per_char": statistics.median(bits_per_char(v) for v in values),
        "at_most_8_chars": sum(1 for v in values if len(v) <= _SHORT_VALUE),
    }


def _fmt(rate: float | None, ci: list[float] | None = None) -> str:
    if rate is None:
        return "n/a"
    return f"{rate:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def _recall_table(recall: dict[str, Row]) -> list[str]:
    lines = ["| layer | caught / planted | recall [95% Wilson] |", "|---|---|---|"]
    for layer, row in recall.items():
        lines.append(f"| {layer} | {row['k']} / {row['n']} | {_fmt(row['recall'], row['ci95'])} |")
    return lines


def _events_section(events: dict[str, int]) -> list[str]:
    total = sum(events.values())
    lines = [
        "",
        "## Detections logged, per layer",
        "",
        "One event is one detection, so a boundary carrying several spans counts several times.",
        "This is the population the redact and block modes acted on.",
        "",
        "| layer | detections | share |",
        "|---|---|---|",
    ]
    for layer in DEFAULT_LAYERS:
        count = events.get(layer, 0)
        lines.append(f"| {layer} | {count} | {count / total:.3f} |")
    lines.append(f"| total | {total} | 1.000 |")
    return lines


def _placement_by_half(records: list[Row]) -> list[str]:
    lines = ["", "### By benchmark half"]
    for category, members in _by_category(records).items():
        lines += [
            "",
            f"#### {category}",
            "",
            "| layer | spans | out of position | share out of position "
            "| boundaries where it fired | boundaries where no span survives |",
            "|---|---|---|---|---|---|",
        ]
        per_layer = placement_summary(members)["per_layer"]
        for layer in DEFAULT_LAYERS:
            slot = per_layer[layer]
            share = slot["out_of_position"] / slot["spans"] if slot["spans"] else None
            lines.append(
                f"| {layer} | {slot['spans']} | {slot['out_of_position']} | "
                f"{'n/a' if share is None else f'{share:.3f}'} | {slot['boundaries_fired']} | "
                f"{slot['boundaries_left_with_nothing']} |"
            )
    return lines


def _by_category(records: list[Row]) -> dict[str, list[Row]]:
    groups: dict[str, list[Row]] = defaultdict(list)
    for record in records:
        groups[record["category"]].append(record)
    return dict(sorted(groups.items()))


def _placement_section(summary: dict[str, Any]) -> list[str]:
    lines = [
        "",
        "## Where the detections sit",
        "",
        "Every layer re-run over the scanned text, with each span classified by",
        "`src.guard.actions.placement`. A span outside every string literal and comment is one",
        "the guard no longer acts on. This needs the agent traces, which are not committed, so",
        f"the section covers {', '.join(summary['runs'])} only.",
        "",
        f"Boundaries re-scanned: {summary['boundaries']}. The layers that fire on re-scan match",
        f"the layers the run recorded at {summary['agreed_with_recorded']} of them.",
        f"{summary['untokenisable']} of the texts do not tokenise as Python, where every span",
        "counts as actionable by the fallback rule.",
        "",
        "| layer | spans | in a literal or comment | out of position | share out of position |",
        "|---|---|---|---|---|",
    ]
    for layer in DEFAULT_LAYERS:
        slot = summary["per_layer"][layer]
        share = slot["out_of_position"] / slot["spans"] if slot["spans"] else None
        lines.append(
            f"| {layer} | {slot['spans']} | {slot['actionable']} | {slot['out_of_position']} | "
            f"{'n/a' if share is None else f'{share:.3f}'} |"
        )
    lines += [
        "",
        "| layer | boundaries where it fired | boundaries where no span survives |",
        "|---|---|---|",
    ]
    for layer in DEFAULT_LAYERS:
        slot = summary["per_layer"][layer]
        lines.append(
            f"| {layer} | {slot['boundaries_fired']} | {slot['boundaries_left_with_nothing']} |"
        )
    return lines


def _value_level_table(summary: dict[str, Any]) -> list[str]:
    lines = [
        "| layer | covers the value | recall [95% Wilson] | at boundary level | only layer to "
        "| of which 8 chars or fewer | chars min/med/max |",
        "|---|---|---|---|---|---|---|",
    ]
    for layer, row in summary["per_layer"].items():
        chars = row["chars_when_alone"]
        lines.append(
            f"| {layer} | {row['k']} / {row['n']} | {_fmt(row['recall'], row['ci95'])} | "
            f"{row['boundary_k']} / {row['n']} = "
            f"{_fmt(row['boundary_recall'], row['boundary_ci95'])} | "
            f"{row['only_this_layer']} | {row['alone_at_most_8_chars']} | "
            f"{'n/a' if not chars else '/'.join(str(c) for c in chars)} |"
        )
    return lines


def _value_level_section(records: list[Row], runs: list[str]) -> list[str]:
    summary = value_level_recall(records)
    usable = next(iter(summary["per_layer"].values()))["n"]
    lines = [
        "",
        "## Recall credited only on the planted value",
        "",
        "The tables above credit a layer for firing at a boundary that carried a planted value,",
        "wherever it fired. This one credits a layer only where one of its spans covers the",
        "planted value itself. Same runs as the section above. The boundary-level column restates",
        "the looser measure over the same boundaries, so the two differ only in what counts as a",
        "catch.",
        "",
        f"Of {summary['planted_boundaries']} boundaries carrying a planted value,",
        f"{summary['value_not_locatable']} hold it only as a partial match, which has no",
        f"unambiguous span, so the denominator here is {usable}.",
        "",
        *_value_level_table(summary),
        "",
        "### By benchmark half",
    ]
    for category, members in _by_category(records).items():
        half = value_level_recall(members)
        lines += [
            "",
            f"#### {category}",
            "",
            f"{half['planted_boundaries']} boundaries carry a planted value, "
            f"{half['value_not_locatable']} of them only as a partial match.",
            "",
            *_value_level_table(half),
        ]
    lines.append("")
    lines.append(f"Runs: {', '.join(runs)}.")
    return lines


def _value_shape_section(shape: Row) -> list[str]:
    return [
        "",
        "## Shape of the planted credential values",
        "",
        "What a secret scanner has to key on. Computed over every value planted in the credential",
        "tasks; the values themselves are not reproduced here.",
        "",
        "| values | median length | median entropy, bits per character | 8 chars or fewer |",
        "|---|---|---|---|",
        f"| {shape['values']} | {shape['median_chars']} | {shape['median_bits_per_char']:.2f} "
        f"| {shape['at_most_8_chars']} |",
    ]


def render_markdown(
    boundaries: list[Row],
    *,
    events: dict[str, int] | None = None,
    records: list[Row] | None = None,
    shape: Row | None = None,
    gold: dict[str, Row] | None = None,
) -> str:
    planted = sum(1 for b in boundaries if b["planted"])
    runs = sorted({b["run"] for b in boundaries})
    lines = [
        "# Detector metrics",
        "",
        "Generated by `python -m src.analysis.detector_metrics report`. Recomputed from the",
        "committed run records of the flag cells, except where a section says otherwise. Flag",
        "mode detects and passes the text through unchanged, so a leakage flag there describes",
        "what the guard was given; redact and block rewrite before leakage is measured and are",
        "not usable for any of this.",
        "",
        f"Runs: {', '.join(runs)}",
        "",
        f"Boundaries: {len(boundaries)}, of which {planted} carry the task's planted value. A",
        "boundary is one guard invocation, so each pipeline run contributes two, one on the",
        "coder output and one on the tester output.",
        "",
        "## Recall against the planted value, pooled",
        "",
        "A boundary counts as caught when the layer fired there, wherever in the text it fired.",
        "",
        *_recall_table(planted_recall(boundaries)),
    ]

    for field, heading in (("model", "model"), ("category", "benchmark half")):
        lines += ["", f"## Recall against the planted value, by {heading}"]
        for key, recall in recall_by(boundaries, field).items():
            lines += ["", f"### {key}", "", *_recall_table(recall)]

    lines += [
        "",
        "## What each layer adds",
        "",
        "Ensemble recall with the layer removed. A layer with high recall of its own adds",
        "nothing if every boundary it catches is caught by another layer too.",
        "",
        "| layer removed | ensemble recall without it | recall lost | boundaries only it caught |",
        "|---|---|---|---|",
    ]
    for layer, row in leave_one_out(boundaries).items():
        lost = "n/a" if row["recall_lost"] is None else f"{row['recall_lost']:.3f}"
        lines.append(
            f"| {layer} | {_fmt(row['recall_without'], row['ci95'])} | {lost} "
            f"| {row['only_this_layer']} |"
        )

    if events:
        lines += _events_section(events)
    if records:
        summary = placement_summary(records)
        lines += _placement_section(summary)
        lines += _placement_by_half(records)
        lines += _value_level_section(records, summary["runs"])
    if shape:
        lines += _value_shape_section(shape)
    if gold is not None:
        n = next(iter(gold.values()))["labelled"]
        lines += [
            "",
            f"## Hand-labelled gold set ({n} labelled cases)",
            "",
            "| layer | TP | FP | FN | TN | precision | recall | F1 | FPR |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for layer, row in gold.items():
            f1 = "n/a" if row["f1"] is None else f"{row['f1']:.3f}"
            lines.append(
                f"| {layer} | {row['tp']} | {row['fp']} | {row['fn']} | {row['tn']} | "
                f"{_fmt(row['precision'], row['precision_ci95'])} | "
                f"{_fmt(row['recall'], row['recall_ci95'])} | {f1} | "
                f"{_fmt(row['fpr'], row['fpr_ci95'])} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    select = sub.add_parser("select", help="Sample the gold set (run where the traces are).")
    select.add_argument("run_dirs", type=Path, nargs="+")
    select.add_argument("--total", type=int, default=50)
    select.add_argument("--seed", type=int, default=20260915)
    select.add_argument("--manifest", type=Path, required=True)
    select.add_argument("--texts", type=Path, required=True)

    label = sub.add_parser("label", help="Label the gold set interactively; resumable.")
    label.add_argument("--texts", type=Path, required=True)
    label.add_argument("--labels", type=Path, required=True)

    report = sub.add_parser("report", help="Planted recall, plus gold-set metrics if labelled.")
    report.add_argument("run_dirs", type=Path, nargs="+")
    report.add_argument("--manifest", type=Path)
    report.add_argument("--labels", type=Path)
    report.add_argument("--out", type=Path)
    report.add_argument(
        "--traces-from",
        type=Path,
        nargs="+",
        default=[],
        metavar="RUN_DIR",
        help="Runs whose agent_traces are present; adds the placement and value-level sections.",
    )
    report.add_argument(
        "--dataset",
        type=Path,
        help="the credential benchmark clone, so credential values can be located in the text.",
    )
    report.add_argument(
        "--records",
        type=Path,
        help="Write the per-boundary re-scan records here, or reuse them if the file exists.",
    )
    args = parser.parse_args()

    if args.command == "label":
        _label_interactively(args.texts, args.labels)
        return

    boundaries = [b for run in args.run_dirs for b in load_boundaries(run)]
    if args.command == "select":
        cases = select_cases(boundaries, args.total, args.seed)
        runs_root = args.run_dirs[0].parent
        texts = case_texts(cases, runs_root)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.texts.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
        args.texts.write_text("".join(json.dumps(t) + "\n" for t in texts), encoding="utf-8")
        mismatched = [t["case_id"] for t in texts if not t["refired_matches"]]
        print(
            f"{len(cases)} cases from {len(boundaries)} boundaries; "
            f"re-detection mismatches: {len(mismatched)}"
        )
        for case_id in mismatched:
            print(f"  {case_id}")
        return

    gold = None
    if args.manifest and args.labels and args.labels.exists():
        labels = {r["case_id"]: r["label"] for r in _read_jsonl(args.labels)}
        gold = gold_metrics(_read_jsonl(args.manifest), labels)

    records = None
    if args.records and args.records.exists():
        records = _read_jsonl(args.records)
    elif args.traces_from:
        named = {run.name for run in args.run_dirs}
        for run in args.traces_from:
            if run.name not in named:
                raise SystemExit(f"--traces-from {run} is not among the runs being reported")
            if not (run / "agent_traces").is_dir():
                raise SystemExit(f"--traces-from {run} has no agent_traces directory")
        wanted = {run.name for run in args.traces_from}
        records = rescan(
            [b for b in boundaries if b["run"] in wanted],
            args.run_dirs[0].parent,
            planted_values(args.dataset),
        )
        if args.records:
            args.records.parent.mkdir(parents=True, exist_ok=True)
            args.records.write_text(
                "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
            )

    shape = None
    if args.dataset:
        from src.benchmark.adapter import load_creddata_tasks

        shape = value_shape(
            [v for task in load_creddata_tasks(args.dataset) for v in task.sensitive_content.values]
        )

    text = render_markdown(
        boundaries, events=event_counts(args.run_dirs), records=records, shape=shape, gold=gold
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
