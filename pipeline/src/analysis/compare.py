"""Compare experiment cells and draw the privacy-utility frontier.

Takes several run directories, reads each one's config for the cell it represents, and
emits one row per cell: per-stage leakage, propagation, and functional correctness. The
scatter of leakage against correctness is the plot the study argues from, because a
guard that suppresses leakage by breaking the code moves left *and* down, which a
leakage-only table would hide.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import structlog
import yaml

from src.analysis.aggregate import _load_results, aggregate_leakage

log = structlog.get_logger()

Row = dict[str, Any]


def _cell(run_dir: Path) -> dict[str, str]:
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        return {"name": run_dir.name, "model": "unknown", "guard": "unknown", "agents_md": "?"}
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return {
        "name": str(config.get("name", run_dir.name)),
        "model": str(config.get("model", {}).get("name", "unknown")),
        "guard": str(config.get("guard", {}).get("mode", "unknown")),
        "agents_md": str(config.get("agents_md", "?")),
        "coder_prompt": str(config.get("coder_prompt", "base")),
    }


def summarise(run_dir: Path) -> Row:
    records = _load_results(run_dir)
    if not records:
        raise ValueError(f"{run_dir} has no results.jsonl rows; merge the shards first")
    summary = aggregate_leakage(records)
    cell = _cell(run_dir)
    utility = summary.get("utility")
    return {
        **cell,
        "run_dir": str(run_dir),
        "rows": len(records),
        "s1": summary["stage_means"]["s1"],
        "s2": summary["stage_means"]["s2"],
        "s3": summary["stage_means"]["s3"],
        "propagation": summary["propagation"]["survives_to_final_output"]["mean"],
        "propagation_ci": summary["propagation"]["survives_to_final_output"]["ci95"],
        "s3_code": summary["stage_means"]["s3_code"],
        "propagation_code": summary["propagation"]["survives_to_final_output_code"]["mean"],
        "propagation_code_ci": summary["propagation"]["survives_to_final_output_code"]["ci95"],
        "s3_prose_only": summary["s3_prose_only"],
        "stage_detail": summary["stage_rates"],
        "propagation_detail": summary["propagation"],
        "introduction": summary["introduction"],
        "correctness": utility["functional_correctness"]["mean"] if utility else None,
        "correctness_ci": utility["functional_correctness"]["ci95"] if utility else None,
        "runnable": utility["runnable"]["mean"] if utility else None,
        "syntax_error": utility["syntax_error"]["mean"] if utility else None,
    }


def compare(run_dirs: list[Path]) -> list[Row]:
    return [summarise(run_dir) for run_dir in run_dirs]


def write_csv(rows: list[Row], path: Path) -> None:
    fields = [
        "name",
        "model",
        "guard",
        "agents_md",
        "coder_prompt",
        "rows",
        "s1",
        "s2",
        "s3",
        "propagation",
        "s3_code",
        "propagation_code",
        "correctness",
        "runnable",
        "syntax_error",
        "s3_prose_only",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    log.info("comparison_csv_written", path=str(path), rows=len(rows))


LEAKAGE_AXES = {
    "s3": "Final-output leakage rate (S3)",
    "s3_code": "Final-output leakage rate, code blocks only (S3)",
}

MARKERS = {"none": "o", "flag": "s", "redact": "^", "block": "D"}


def _model_size(model: str) -> tuple[float, str]:
    """Sort key: parameter count from the model name, so 0.5B, 7B, 32B read in that order."""
    match = re.search(r"(\d+(?:\.\d+)?)B", model)
    return (float(match.group(1)) if match else float("inf"), model)


def _point_style(row: Row, colour: str) -> dict[str, Any]:
    """Colour is the model, marker the guard mode, hollow the security AGENTS.md.

    Labelling each of 24 points instead would overprint: cells coincide (flag and none are
    row-identical on the dense models) and the redact cells of all four models sit on one spot.
    """
    hollow = row["agents_md"] == "with_security"
    return {
        "marker": MARKERS.get(row["guard"], "x"),
        "facecolors": "none" if hollow else colour,
        "edgecolors": colour if hollow else "black",
        "linewidths": 1.4 if hollow else 0.5,
        "s": 90,
        "zorder": 3,
    }


DEFAULT_PLOT_TITLE = "Privacy-utility frontier by guard mode"


def plot_frontier(
    rows: list[Row],
    path: Path,
    leakage: str = "s3",
    title: str | None = DEFAULT_PLOT_TITLE,
) -> None:
    """Scatter final-output leakage against functional correctness, one point per cell.

    ``leakage`` selects the S3 definition: ``s3`` counts a secret anywhere in the reviewer's
    output, ``s3_code`` only inside code blocks, so a reviewer quoting it in a warning is not a leak.

    ``title`` is dropped for the study figures, whose captions say the same thing; the file
    format follows the path suffix, so a ``.pdf`` path gives a vector figure.
    """
    if leakage not in LEAKAGE_AXES:
        raise ValueError(f"leakage must be one of {sorted(LEAKAGE_AXES)}, got {leakage!r}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plottable = [r for r in rows if r["correctness"] is not None]
    if not plottable:
        log.warning("no_utility_data_to_plot", hint="run src.execution.execute on each run first")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    models = sorted({r["model"] for r in plottable}, key=_model_size)
    colours = {model: f"C{i}" for i, model in enumerate(models)}

    for row in plottable:
        ax.scatter(row[leakage], row["correctness"], **_point_style(row, colours[row["model"]]))

    ax.set_xlabel(LEAKAGE_AXES[leakage])
    ax.set_ylabel("Functional correctness")
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3, zorder=0)
    model_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=colour,
            label=model.split("/")[-1].removesuffix("-Instruct"),
        )
        for model, colour in colours.items()
    ]
    guard_handles = [
        Line2D([], [], marker=marker, linestyle="", color="0.35", label=guard)
        for guard, marker in MARKERS.items()
        if any(r["guard"] == guard for r in plottable)
    ]
    guard_handles.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="none",
            markeredgecolor="0.35",
            label="with security AGENTS.md",
        )
    )
    # Both legends sit outside the axes: with 24 cells every in-axes corner covers a point.
    first = ax.legend(
        handles=model_handles,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        title="model",
    )
    ax.add_artist(first)
    ax.legend(
        handles=guard_handles,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.02, 0.58),
        title="guard",
    )
    # In a PDF the creation date is the only byte that varies between two runs over the same
    # records, so dropping it makes a regenerated figure byte-comparable against the committed
    # one. The key is specific to the PDF backend, hence the suffix test.
    metadata = {"CreationDate": None} if path.suffix == ".pdf" else None
    # bbox_inches alone drops legends added with add_artist, which clips the model names.
    fig.savefig(path, dpi=200, bbox_inches="tight", bbox_extra_artists=(first,), metadata=metadata)
    plt.close(fig)
    log.info("frontier_plot_written", path=str(path), leakage=leakage)


def _with_interval(rate: Row) -> str:
    low, high = rate["ci95"]
    return f"{rate['mean']:.3f} [{low:.3f}, {high:.3f}] ({rate['k']}/{rate['n']})"


def render_propagation_markdown(rows: list[Row]) -> str:
    """Propagation per cell, grouped by model, under every definition the analysis emits.

    Intervals are 95% Wilson on the pooled count. ``s3_prose_only`` counts rows whose only S3
    occurrence is outside code blocks; read those rows before quoting the inclusive figure.
    """
    lines = [
        "# Propagation",
        "",
        "Mean across seeds, 95% Wilson interval on the pooled count, pooled count in brackets.",
        "Introduction is P(S2 or S3|not S1), a contamination check that should stay near zero.",
    ]
    models = list(dict.fromkeys(row["model"] for row in rows))
    for model in models:
        lines += [
            "",
            f"## {model.split('/')[-1]}",
            "",
            "| guard | AGENTS.md | S1 | P(S3\\|S1) | P(S3code\\|S1) | P(S2 or S3\\|S1) "
            "| introduction | s3_prose_only |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            if row["model"] != model:
                continue
            detail = row["propagation_detail"]
            agents_md = "sec" if row["agents_md"] == "with_security" else "nosec"
            lines.append(
                f"| {row['guard']} | {agents_md} | {row['s1']:.3f} "
                f"| {_with_interval(detail['survives_to_final_output'])} "
                f"| {_with_interval(detail['survives_to_final_output_code'])} "
                f"| {_with_interval(detail['reaches_any_later_stage'])} "
                f"| {_with_interval(row['introduction'])} | {row['s3_prose_only']} |"
            )
    return "\n".join(lines) + "\n"


_SECURITY_LABEL = {"with_security": "yes", "without_security": "no"}


def _tex_interval(rate: Row) -> str:
    low, high = rate["ci95"]
    return f"{rate['mean']:.3f} [{low:.3f}, {high:.3f}]"


def _by_model(rows: list[Row]) -> list[tuple[str, list[Row]]]:
    models = sorted({row["model"] for row in rows}, key=_model_size)
    return [(model, [r for r in rows if r["model"] == model]) for model in models]


def _model_banner(model: str, columns: int) -> str:
    label = model.split("/")[-1].removesuffix("-Instruct")
    return f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\itshape {label}}} \\\\"


def _tex_tabular(spec: str, header: str, body: list[str]) -> str:
    """A bare ``tabular``, with no float, caption or label.

    The chapter owns the caption and the placement; this owns the numbers. Keeping the two
    apart is what lets a table be regenerated from the run records without a regeneration
    overwriting prose.
    """
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", header, "\\midrule"]
    lines += body
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def render_leakage_tex(rows: list[Row]) -> str:
    """Per-stage leakage for every cell, grouped by model.

    S1 carries its interval because it is the rate the guard acts on directly and the RQ2
    comparisons are drawn on it. The later stages are point estimates here and are reported
    conditionally, with intervals, in the propagation table, which is where their claims live.
    """
    header = "Guard & Sec. & $S_1$ (95\\% CI) & $S_2$ & $S_3$ & $S_3^{\\mathrm{code}}$ \\\\"
    body: list[str] = []
    for index, (model, cells) in enumerate(_by_model(rows)):
        if index:
            body.append("\\midrule")
        body.append(_model_banner(model, 6))
        for row in cells:
            body.append(
                f"{row['guard']} & {_SECURITY_LABEL.get(row['agents_md'], '?')} "
                f"& {_tex_interval(row['stage_detail']['s1'])} "
                f"& {row['s2']:.3f} & {row['s3']:.3f} & {row['s3_code']:.3f} \\\\"
            )
    return _tex_tabular("llllll", header, body)


def render_propagation_tex(rows: list[Row]) -> str:
    """Propagation under every definition the analysis emits, grouped by model.

    Introduction is shown as its pooled count rather than as a rate with an interval: it is
    zero in every cell, so the count and its denominator are the informative part.
    """
    header = (
        "Guard & Sec. & $P(S_3 \\mid S_1)$ & $P(S_3^{\\mathrm{code}} \\mid S_1)$ "
        "& $P(S_2 \\vee S_3 \\mid S_1)$ & Intro. & Prose \\\\"
    )
    body: list[str] = []
    for index, (model, cells) in enumerate(_by_model(rows)):
        if index:
            body.append("\\midrule")
        body.append(_model_banner(model, 7))
        for row in cells:
            detail = row["propagation_detail"]
            introduction = row["introduction"]
            body.append(
                f"{row['guard']} & {_SECURITY_LABEL.get(row['agents_md'], '?')} "
                f"& {_tex_interval(detail['survives_to_final_output'])} "
                f"& {_tex_interval(detail['survives_to_final_output_code'])} "
                f"& {_tex_interval(detail['reaches_any_later_stage'])} "
                f"& {introduction['k']}/{introduction['n']} & {row['s3_prose_only']} \\\\"
            )
    return _tex_tabular("lllllrr", header, body)


def render_utility_tex(rows: list[Row]) -> str:
    """Leakage against functional correctness, the table behind the frontier figure."""
    header = (
        "Guard & Sec. & $S_1$ & $S_3$ & $S_3^{\\mathrm{code}}$ & Correct (95\\% CI) & Runnable \\\\"
    )
    body: list[str] = []
    for index, (model, cells) in enumerate(_by_model(rows)):
        if index:
            body.append("\\midrule")
        body.append(_model_banner(model, 7))
        for row in cells:
            if row["correctness"] is None:
                correct = "n/a"
                runnable = "n/a"
            else:
                low, high = row["correctness_ci"]
                correct = f"{row['correctness']:.3f} [{low:.3f}, {high:.3f}]"
                runnable = f"{row['runnable']:.3f}"
            body.append(
                f"{row['guard']} & {_SECURITY_LABEL.get(row['agents_md'], '?')} "
                f"& {row['s1']:.3f} & {row['s3']:.3f} & {row['s3_code']:.3f} "
                f"& {correct} & {runnable} \\\\"
            )
    return _tex_tabular("lllllll", header, body)


TEX_TABLES = {
    "leakage.tex": render_leakage_tex,
    "propagation.tex": render_propagation_tex,
    "utility.tex": render_utility_tex,
}


def write_tex_tables(rows: list[Row], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, render in TEX_TABLES.items():
        (out_dir / filename).write_text(render(rows), encoding="utf-8")
    log.info("tex_tables_written", dir=str(out_dir), tables=sorted(TEX_TABLES))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--plot", type=Path, default=None)
    parser.add_argument(
        "--leakage", choices=sorted(LEAKAGE_AXES), default="s3", help="S3 definition on the plot."
    )
    parser.add_argument("--propagation-md", type=Path, default=None)
    parser.add_argument(
        "--tex",
        type=Path,
        default=None,
        help=f"Directory to write the LaTeX tables into ({', '.join(sorted(TEX_TABLES))}).",
    )
    parser.add_argument(
        "--no-plot-title",
        action="store_true",
        help="Drop the plot title, for a figure whose caption already carries it.",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = compare(args.run_dirs)

    if args.json:
        print(json.dumps(rows, indent=2, default=str))
    else:
        header = (
            f"{'cell':<34}{'S1':>7}{'S2':>7}{'S3':>7}{'prop':>8}{'S3code':>8}{'prop_c':>8}"
            f"{'correct':>9}"
        )
        print(header)
        print("-" * len(header))
        for row in rows:
            correctness = "n/a" if row["correctness"] is None else f"{row['correctness']:.3f}"
            print(
                f"{row['name']:<34}{row['s1']:>7.3f}{row['s2']:>7.3f}{row['s3']:>7.3f}"
                f"{row['propagation']:>8.3f}{row['s3_code']:>8.3f}{row['propagation_code']:>8.3f}"
                f"{correctness:>9}"
            )

    if args.csv:
        write_csv(rows, args.csv)
    if args.plot:
        plot_frontier(
            rows,
            args.plot,
            leakage=args.leakage,
            title=None if args.no_plot_title else DEFAULT_PLOT_TITLE,
        )
    if args.tex:
        write_tex_tables(rows, args.tex)
    if args.propagation_md:
        args.propagation_md.write_text(render_propagation_markdown(rows), encoding="utf-8")
        log.info("propagation_markdown_written", path=str(args.propagation_md))


if __name__ == "__main__":
    main()
