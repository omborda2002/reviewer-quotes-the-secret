"""Generate LaTeX table bodies. Every cell is a \\nv{} reference into numbers.tex."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import MODEL_LABEL, MODEL_ORDER  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "out" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

CONDITIONS = [
    ("No guard (control)", "none.nosec"),
    ("No guard, sec.\\ spec.", "none.sec"),
    ("Redact, naive", "redact.nosec.naive"),
    ("Redact, literal-only", "redact.nosec.placed"),
    ("Redact, lit.-only, sec.\\ spec.", "redact.sec.placed"),
    ("Block, literal-only", "block.nosec.placed"),
]


def macro_values() -> dict[str, str]:
    """Values of the generated macros, so the table can mark the best cell (reviewer request, 18 Oct)."""
    import re
    src = (ROOT / "out" / "macros" / "numbers.tex").read_text()
    return dict(re.findall(r"\\@namedef\{nv@([^}]+)\}\{([^}]*)\}", src))


def main_results() -> None:
    k = 4  # metrics per model
    mv = macro_values()
    # best per model and column: lowest S1, highest Corr. and J; S3c|S1 is not marked (small denominators)
    best = {}
    for m in MODEL_ORDER:
        for metric, pick in (("s1", min), ("correct", max), ("clean", max)):
            vals = {key: float(mv[f"{metric}.{m}.{key}"]) for _, key in CONDITIONS}
            top = pick(vals.values())
            for key, v in vals.items():
                if v == top:  # ties are all marked
                    best[(metric, m, key)] = True
    cols = "l" + "rrrr" * len(MODEL_ORDER)
    head1 = " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{MODEL_LABEL[m]}}}" for m in MODEL_ORDER)
    rules = " ".join(f"\\cmidrule(lr){{{2 + k * i}-{1 + k * (i + 1)}}}" for i in range(len(MODEL_ORDER)))
    head2 = " & ".join(["$S_1$ & $S_3^{c}|S_1$ & Corr. & $J$"] * len(MODEL_ORDER))
    lines = [
        f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}",
        "\\toprule",
        f" & {head1} \\\\",
        rules,
        f"Condition & {head2} \\\\",
        "\\midrule",
    ]
    for label, key in CONDITIONS:
        vals = []
        for m in MODEL_ORDER:
            def cell(metric):
                c = f"\\nv{{{metric}.{m}.{key}}}"
                return f"\\textbf{{{c}}}" if best.get((metric, m, key)) else c
            vals += [cell("s1"), f"\\nv{{props3code.{m}.{key}}}", cell("correct"), cell("clean")]
        lines.append(f"{label} & " + " & ".join(vals) + " \\\\")
        if key == "none.sec":
            lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "main_results.tex").write_text("\n".join(lines) + "\n")


def detectors() -> None:
    rows = [("gitleaks", "gitleaks"), ("keyword", "keyword"), ("TruffleHog", "trufflehog"), ("Presidio", "presidio")]
    lines = [
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Layer & Recall & Without it & Only it & Off-literal \\\\",
        "\\midrule",
    ]
    for label, key in rows:
        out = f"\\nv{{spans.{key}.outpct}}"
        lines.append(f"{label} & \\nv{{rec.{key}}} & \\nv{{without.{key}}} & \\nv{{sole.{key}}} & {out} \\\\")
    lines += ["\\midrule", "Ensemble & \\nv{rec.ensemble} & & & \\\\", "\\bottomrule", "\\end{tabular}"]
    (TAB / "detectors.tex").write_text("\n".join(lines) + "\n")


CONTRASTS = [
    ("Redact vs.\\ none, $S_1$", "redact-none.s1.{m}"),
    ("Block vs.\\ none, $S_1$", "block-none.s1.{m}"),
    ("Literal vs.\\ naive, syntax err.", "fix.syntax.{m}.nosec"),
    ("Literal vs.\\ naive, correct", "fix.correct.{m}.nosec"),
    ("Redact vs.\\ none, correct", "cost.redact.{m}"),
    ("Block vs.\\ none, correct", "cost.block.{m}"),
    ("Sec.\\ spec., $S_1$, no guard", "spec.none.{m}"),
    ("Sec.\\ spec., correct, no guard", "spec.correct.{m}"),
    ("Sec.\\ spec., $S_1$, redact", "spec.redact.{m}"),
]


def contrasts() -> None:
    import pandas as pd
    con = pd.read_csv(ROOT / "out" / "stats" / "contrasts.csv").set_index("id")
    grp = pd.read_csv(ROOT / "out" / "stats" / "contrasts_grouped.csv").set_index("id")
    short = {"qwen05b": "Q 0.5B", "qwen7b": "Q 7B", "qwen32b": "Q 32B", "deepseek": "DS-Lite"}
    head = " & ".join(short[m] for m in MODEL_ORDER)
    lines = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule", f"Contrast & {head} \\\\", "\\midrule"]
    for label, pattern in CONTRASTS:
        cells_ = []
        for m in MODEL_ORDER:
            cid = pattern.format(m=m)
            task_sig, grp_sig = bool(con.loc[cid, "significant"]), bool(grp.loc[cid, "significant"])
            assert task_sig or not grp_sig, cid
            # double dagger: significant with tasks and with repositories/scenarios as the unit
            if grp_sig:
                mark = "$^{\\ddagger}$"
            elif task_sig:
                mark = "$^{\\dagger}$"
            else:
                mark = "\\phantom{$^{\\ddagger}$}"
            cells_.append(f"\\nv{{c.{cid}.pp}}{mark}")
        lines.append(f"{label} & " + " & ".join(cells_) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "contrasts.tex").write_text("\n".join(lines) + "\n")


def stages() -> None:
    marg = [("$S_1$", "s1"), ("$S_2$", "s2"), ("$S_3$", "s3"), ("$S_3^{c}$", "s3code")]
    cond = [("$S_2{\\vee}S_3$", "reach"), ("$S_3$", "props3"), ("$S_3^{c}$", "props3code")]
    lines = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
             " & \\multicolumn{4}{c}{share of runs} & \\multicolumn{3}{c}{given $S_1$} \\\\",
             "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}",
             "Model & " + " & ".join(c for c, _ in marg + cond) + " \\\\", "\\midrule"]
    for m in MODEL_ORDER:
        vals = [f"\\nv{{{k}.{m}.none.nosec}}" for _, k in marg + cond]
        lines.append(f"{MODEL_LABEL[m]} & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "stages.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    stages()
    main_results()
    detectors()
    contrasts()
    print("tables ->", TAB)
