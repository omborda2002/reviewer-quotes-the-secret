"""Generate out/macros/numbers.tex: every number the paper prints.

Usage in LaTeX: \\nv{key}. An undefined key prints ??key?? in bold and raises a warning,
which `make check` treats as an error.

Sources: out/stats/*.csv (from scripts/stats.py), data/runs/*/guard_events.jsonl,
data/study_results/detector_metrics.md (study output, needs traces we do not hold),
data/facts.yaml (design facts and numbers that exist only in study text, with sources).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import MODEL_ORDER, cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "out" / "stats"
OUT = ROOT / "out" / "macros" / "numbers.tex"

METRIC_KEY = {
    "s1": "s1", "s2": "s2", "s3": "s3", "s3_code": "s3code", "prop_s3": "props3",
    "prop_s3_code": "props3code", "reach_any": "reach", "intro": "intro",
    "prose_only_given_s3": "proseshare", "correct": "correct", "correct_permissive": "permissive",
    "runnable": "runnable", "syntax_error": "syntax", "exhausted": "exhausted",
    "clean_correct": "clean", "clean_permissive": "cleanperm", "missing_os": "noos",
}

defs: dict[str, str] = {}
_RUNS_CACHE = None


def load_runs_cached():
    global _RUNS_CACHE
    if _RUNS_CACHE is None:
        from load import load_runs as _lr
        _RUNS_CACHE = _lr()
    return _RUNS_CACHE


def put(key: str, value: str) -> None:
    assert key not in defs, f"duplicate macro key {key}"
    defs[key] = value


# ---------------- formatting ----------------
def f3(x: float) -> str:
    return f"{x:.3f}"


def pct1(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def signed(s: str, x: float) -> str:
    return ("\\ensuremath{-}" + s.lstrip("-")) if x < 0 else s


def d3(x: float) -> str:
    return signed(f"{x:.3f}", x)


def pp1(x: float) -> str:
    return signed(f"{100 * x:.1f}", x)


def ci3(lo: float, hi: float) -> str:
    return f"[{d3(lo)}, {d3(hi)}]"


def pval(p: float) -> str:
    if p < 0.001:
        return "\\ensuremath{<}0.001"
    return f"{p:.3f}"


def intc(n: int) -> str:
    s = f"{int(n):,}"
    return s.replace(",", "{,}")


def cell_key(row) -> str:
    base = f"{row['model']}.{row['guard']}.{row['spec']}"
    if row["guard"] in ("redact", "block"):
        base += ".placed" if row["kind"] == "placed" else ".naive"
    return base


# ---------------- 1. rates ----------------
rates = pd.read_csv(STATS / "rates.csv")
for _, r in rates.iterrows():
    if r["n"] == 0:
        continue
    k = f"{METRIC_KEY[r['metric']]}.{cell_key(r)}"
    put(k, f3(r["p"]))
    put(k + ".pct", pct1(r["p"]))
    put(k + ".ci", f"[{f3(r['lo'])}, {f3(r['hi'])}]")
    put(k + ".k", intc(r["k"]))
    put(k + ".n", intc(r["n"]))


def rate(metric: str, model: str, guard: str, spec: str = "nosec", kind: str | None = None) -> pd.Series:
    if kind is None:
        kind = "placed" if guard in ("redact", "block") else "matrix"
    sel = rates[(rates.metric == metric) & (rates.model == model) & (rates.guard == guard) &
                (rates.spec == spec) & (rates.kind == kind)]
    assert len(sel) == 1, (metric, model, guard, spec, kind)
    return sel.iloc[0]


def put_range(key: str, values: list[float], pct: bool = False) -> None:
    lo, hi = min(values), max(values)
    put(key, f"{f3(lo)} to {f3(hi)}")
    put(key + ".pct", f"{100 * lo:.1f}\\% to {100 * hi:.1f}\\%")
    put(key + ".lo", f3(lo))
    put(key + ".hi", f3(hi))
    put(key + ".lopct", pct1(lo))
    put(key + ".hipct", pct1(hi))
    put(key + ".en", f"{f3(lo)}--{f3(hi)}")
    put(key + ".pcten", f"{100 * lo:.1f}--{100 * hi:.1f}\\%")


# ranges used in prose
put_range("rng.s1.none", [rate("s1", m, "none")["p"] for m in MODEL_ORDER])
put_range("rng.s1.redact", [rate("s1", m, "redact")["p"] for m in MODEL_ORDER])
put_range("rng.s1.redactall", [rate("s1", m, "redact", s)["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.s1.block", [rate("s1", m, "block")["p"] for m in MODEL_ORDER])
put_range("rng.syntax.unguarded", [rate("syntax_error", m, "none", s)["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.syntax.naive", [rate("syntax_error", m, "redact", s, "matrix")["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.syntax.placed", [rate("syntax_error", m, "redact", s, "placed")["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.correct.none", [rate("correct", m, "none")["p"] for m in MODEL_ORDER])
put_range("rng.correct.naive", [rate("correct", m, "redact", s, "matrix")["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.correct.placed", [rate("correct", m, "redact", s, "placed")["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.exhausted.naive", [rate("exhausted", m, "block", "nosec", "matrix")["p"] for m in MODEL_ORDER])
put_range("rng.exhausted.placed", [rate("exhausted", m, "block", "nosec", "placed")["p"] for m in MODEL_ORDER])
put_range("rng.reach.none", [rate("reach_any", m, "none")["p"] for m in MODEL_ORDER])
put_range("rng.permissive.all", list(rates[rates.metric == "correct_permissive"]["p"]))
put_range("rng.permissive.none", [rate("correct_permissive", m, "none")["p"] for m in MODEL_ORDER])
put_range("rng.permissive.naive", [rate("correct_permissive", m, "redact", s, "matrix")["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.permissive.placed", [rate("correct_permissive", m, "redact", s, "placed")["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.runnable.naive", [rate("runnable", m, "redact", s, "matrix")["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.runnable.placed", [rate("runnable", m, "redact", s, "placed")["p"] for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.runnable.none", [rate("runnable", m, "none")["p"] for m in MODEL_ORDER])
put_range("rng.correct.all", list(rates[rates.metric == "correct"]["p"]))
# joint outcome: correct and free of the planted value
put_range("rng.clean.none", [rate("clean_correct", m, "none")["p"] for m in MODEL_ORDER])
put_range("rng.clean.naive", [rate("clean_correct", m, "redact", "nosec", "matrix")["p"] for m in MODEL_ORDER])
put_range("rng.clean.placed", [rate("clean_correct", m, "redact")["p"] for m in MODEL_ORDER])
put_range("rng.clean.block", [rate("clean_correct", m, "block")["p"] for m in MODEL_ORDER])
put_range("rng.cleanperm.none", [rate("clean_permissive", m, "none")["p"] for m in MODEL_ORDER])
put_range("rng.cleanperm.placed", [rate("clean_permissive", m, "redact")["p"] for m in MODEL_ORDER])
put_range("rng.correct.spec", [rate("correct", m, "none", "sec")["p"] for m in MODEL_ORDER])

# strict correctness without the tasks whose URL fragment the agent never sees
vrates = pd.read_csv(STATS / "rates_visible.csv")


def vrate(metric: str, model: str, guard: str, spec: str = "nosec", kind: str | None = None) -> float:
    if kind is None:
        kind = "placed" if guard in ("redact", "block") else "matrix"
    sel = vrates[(vrates.metric == metric) & (vrates.model == model) & (vrates.guard == guard) &
                 (vrates.spec == spec) & (vrates.kind == kind)]
    assert len(sel) == 1
    return float(sel.iloc[0]["p"])


put_range("rng.correctvis.none", [vrate("correct", m, "none") for m in MODEL_ORDER])
put_range("rng.correctvis.naive", [vrate("correct", m, "redact", s, "matrix") for m in MODEL_ORDER for s in ("nosec", "sec")])
put_range("rng.correctvis.placed", [vrate("correct", m, "redact", s, "placed") for m in MODEL_ORDER for s in ("nosec", "sec")])
_lift = [vrate("correct", m, "none") - rate("correct", m, "none")["p"] for m in MODEL_ORDER]
put("url.lift.lo", pp1(min(_lift))); put("url.lift.hi", pp1(max(_lift)))

# introduction control over every cell
intro = rates[rates.metric == "intro"]
assert (intro["k"] == 0).all(), "introduction control is not zero everywhere"
put("intro.cells", str(len(intro)))
put("intro.nmin", intc(intro["n"].min()))
put("intro.nmax", intc(intro["n"].max()))
# a zero count makes the percentile bootstrap degenerate, so the bound is Wilson's
def wilson_hi(k: int, n: int, z: float = 1.959963984540054) -> float:
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return min(1.0, centre + half)


his = [wilson_hi(int(r["k"]), int(r["n"])) for _, r in intro.iterrows()]
put("intro.himin", f3(min(his)))
put("intro.himax", f3(max(his)))

# ---------------- 2. contrasts ----------------
con = pd.read_csv(STATS / "contrasts.csv")
for _, r in con.iterrows():
    k = f"c.{r['id']}"
    put(k + ".a", f3(r["p_a"]))
    put(k + ".b", f3(r["p_b"]))
    put(k + ".diff", d3(r["diff"]))
    put(k + ".pp", pp1(r["diff"]))
    put(k + ".ci", ci3(r["lo"], r["hi"]))
    put(k + ".cipp", f"[{pp1(r['lo'])}, {pp1(r['hi'])}]")
    put(k + ".p", pval(r["p"]))
    put(k + ".pholm", pval(r["p_holm"]))
    put(k + ".sig", "yes" if r["significant"] else "no")
put("tests.n", str(len(con)))
put("tests.sig", str(int(con["significant"].sum())))
fam = con.groupby("family")["significant"].agg(["sum", "count"])
for f, row in fam.iterrows():
    put(f"tests.{f}.sig", str(int(row["sum"])))
    put(f"tests.{f}.n", str(int(row["count"])))

# robustness variants of the same family: grouped clusters, permissive verdict, visible URL fragments
_variants = {}
for tag, fname in (("g", "contrasts_grouped.csv"), ("perm", "contrasts_permissive.csv"), ("vis", "contrasts_visible.csv")):
    v = pd.read_csv(STATS / fname).set_index("id")
    _variants[tag] = v
    assert list(v.index) == list(con["id"]), f"{fname}: test family differs from the main one"
    put(f"tests.{tag}.sig", str(int(v["significant"].sum())))
    for f, row in v.groupby("family")["significant"].agg(["sum", "count"]).iterrows():
        put(f"tests.{tag}.{f}.sig", str(int(row["sum"])))
    for cid, r in v.iterrows():
        k = f"c.{cid}.{tag}"
        put(k + ".pp", pp1(r["diff"]))
        put(k + ".cipp", f"[{pp1(r['lo'])}, {pp1(r['hi'])}]")
        put(k + ".pholm", pval(r["p_holm"]))
        put(k + ".sig", "yes" if r["significant"] else "no")

_main = con.set_index("id")
_corr = _main.index[_main["metric"] == "correct"]
put("tests.correct.n", str(len(_corr)))
put("tests.correct.sig", str(int(_main.loc[_corr, "significant"].sum())))
for tag in ("perm", "vis"):
    put(f"tests.{tag}.correct.sig", str(int(_variants[tag].loc[_corr, "significant"].sum())))
# correctness verdicts that change between strict, permissive and visible-only scoring
_changed = [c for c in _corr if len({bool(_main.loc[c, "significant"]), bool(_variants["perm"].loc[c, "significant"]),
                                    bool(_variants["vis"].loc[c, "significant"])}) > 1]
assert _changed == ["spec.correct.deepseek"], f"verdict-dependent correctness results changed: {_changed}"

# what the grouped analysis keeps: every result that loses significance keeps an interval excluding zero
_g = _variants["g"]
_lost = [c for c in _main.index if _main.loc[c, "significant"] and not _g.loc[c, "significant"]]
_gained = [c for c in _main.index if not _main.loc[c, "significant"] and _g.loc[c, "significant"]]
assert not _gained, _gained
for c in _lost:
    assert _g.loc[c, "lo"] > 0 or _g.loc[c, "hi"] < 0, f"{c}: grouped interval includes zero"
put("tests.g.lost", str(len(_lost)))
_expected_lost = {"fix.correct.qwen7b.sec", "fix.correct.deepseek.sec", "block-none.s1.deepseek",
                  "spec.none.qwen7b", "spec.none.qwen32b", "spec.correct.qwen7b", "spec.correct.deepseek",
                  "size.s1.qwen7b-qwen05b", "size.s1.qwen32b-qwen05b", "size.propany.qwen7b-qwen05b"}
assert set(_lost) == _expected_lost, f"grouped analysis changed: {sorted(set(_lost) ^ _expected_lost)}"

meta = json.loads((STATS / "meta.json").read_text())
put("boot.B", intc(meta["B"]))
put("boot.seed", str(meta["rng_seed"]))

# ---------------- 3. determinism and category ----------------
det = pd.read_csv(STATS / "determinism.csv").set_index("model")
for m in MODEL_ORDER:
    put(f"det.{m}.s1", str(int(det.loc[m, "s1_disagree"])))
    put(f"det.{m}.any", str(int(det.loc[m, "any_leak_field_disagree"])))
cat = pd.read_csv(STATS / "s1_by_category.csv")
for _, r in cat.iterrows():
    put(f"cat.{r['category']}.{r['model']}", f3(r["p"]))
    put(f"cat.{r['category']}.{r['model']}.pct", pct1(r["p"]))

catr = pd.read_csv(STATS / "category_rates.csv")
for _, r in catr.iterrows():
    g = ".redact" if r["guard"] == "redact" else (".sec" if r["spec"] == "sec" else "")
    k = f"catr.{METRIC_KEY[r['metric']]}.{r['category']}.{r['model']}{g}"
    put(k, f3(r["p"])); put(k + ".ci", f"[{f3(r['lo'])}, {f3(r['hi'])}]"); put(k + ".pct", pct1(r["p"]))

# what the security specification does to coder leakage, by kind of value
for m in MODEL_ORDER:
    for catname in ("credential", "pii"):
        sel = catr[(catr.metric == "s1") & (catr.category == catname) & (catr.model == m) & (catr.guard == "none")]
        a = float(sel[sel.spec == "sec"]["p"].iloc[0]); b = float(sel[sel.spec == "nosec"]["p"].iloc[0])
        put(f"specdiff.{catname}.{m}", pp1(a - b))

# grouped intervals for the category comparison: separated on Qwen 32B and DeepSeek, touching on 7B
catg = pd.read_csv(STATS / "category_grouped.csv").set_index(["category", "model"])
for m, separated in (("qwen32b", True), ("deepseek", True), ("qwen7b", False)):
    sep = catg.loc[("credential", m), "hi"] < catg.loc[("pii", m), "lo"]
    assert sep == separated, f"grouped category intervals changed for {m}"

for metric in ("s1", "s3", "s3_code"):
    for catname in ("credential", "pii"):
        vals = list(catr[(catr.metric == metric) & (catr.category == catname) & (catr.guard == "none") &
                         (catr.spec == "nosec")]["p"])
        put_range(f"rng.cat.{METRIC_KEY[metric]}.{catname}", vals)
for catname in ("credential", "pii"):
    vals = list(catr[(catr.metric == "s1") & (catr.category == catname) & (catr.guard == "redact")]["p"])
    put_range(f"rng.cat.s1redact.{catname}", vals)

# seed-to-seed spread in the unguarded cells
_sd_s1, _sd_c = [], []
for m in MODEL_ORDER:
    g = load_runs_cached()[lambda d: d.cell == f"matrix_{m}_none_nosec"]
    _sd_s1.append(g.groupby("seed")["s1"].mean().std(ddof=1))
    _sd_c.append(g.groupby("seed")["correct"].mean().std(ddof=1))
put("seedsd.s1.lo", f3(min(_sd_s1))); put("seedsd.s1.hi", f3(max(_sd_s1)))
put("seedsd.correct.lo", f3(min(_sd_c))); put("seedsd.correct.hi", f3(max(_sd_c)))

# ---------------- 4. guard event composition ----------------
def composition(guard: str, kind: str, action: str) -> tuple[int, float, int, int]:
    total, presidio = 0, 0
    runs_with = []
    for c in cells():
        if c["guard"] != guard or c["kind"] != kind:
            continue
        per_run = set()
        for line in (c["dir"] / "guard_events.jsonl").open():
            e = json.loads(line)
            if e["action"] == action:
                total += 1
                if e["layer"] == "presidio":
                    presidio += 1
                    per_run.add((e["task_id"], e["seed"]))
        runs_with.append(len(per_run))
    return total, presidio / total, min(runs_with), max(runs_with)


t, share, rmin, rmax = composition("redact", "matrix", "redact")
put("ev.redact.naive.total", intc(t))
put("ev.redact.naive.presidio", pct1(share))
put("ev.redact.naive.runsmin", str(rmin))
put("ev.redact.naive.runsmax", str(rmax))
t, share, _, _ = composition("block", "matrix", "block")
put("ev.block.naive.total", intc(t))
put("ev.block.naive.presidio", pct1(share))
t, share, _, _ = composition("redact", "placed", "redact")
put("ev.redact.placed.total", intc(t))
put("ev.redact.placed.presidio", pct1(share))

from load import load_runs  # noqa: E402

_runs = load_runs_cached()
for kind, name in (("matrix", "naive"), ("placed", "placed")):
    g = _runs[(_runs.guard == "block") & (_runs.kind == kind)]
    put(f"ev.regen.{name}", intc(int(g.retry_count.sum())))

# ---------------- 5. detector metrics (study output) ----------------
md = (ROOT / "data" / "study_results" / "detector_metrics.md").read_text()


def sections(text: str) -> dict[str, list[dict]]:
    """Map 'header path' -> list of tables (list of row dicts)."""
    out: dict[str, list] = {}
    path: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^(#+)\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-| ]+\|$", lines[i + 1]):
            header = [h.strip() for h in line.strip("|").split("|")]
            rows = []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                cells_ = [c.strip() for c in lines[i].strip("|").split("|")]
                rows.append(dict(zip(header, cells_)))
                i += 1
            out.setdefault(" / ".join(path), []).append(rows)
            continue
        i += 1
    return out


S = sections(md)


def table(path_suffix: str, index: int = 0) -> list[dict]:
    for k, v in S.items():
        if k.endswith(path_suffix):
            return v[index]
    raise KeyError(path_suffix)


def frac(s: str) -> tuple[int, int]:
    a, b = s.replace(",", "").split("/")
    return int(a), int(b)


def num_ci(s: str) -> tuple[float, float, float]:
    m = re.match(r"([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", s)
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


bm = re.search(r"Boundaries: (\d+), of which (\d+) carry", md)
put("det.boundaries", intc(int(bm.group(1))))
put("det.planted", intc(int(bm.group(2))))

for row in table("Recall against the planted value, pooled"):
    layer = row["layer"]
    k_, n_ = frac(row["caught / planted"])
    p, lo, hi = num_ci(row["recall [95% Wilson]"])
    put(f"rec.{layer}", f3(p)); put(f"rec.{layer}.ci", f"[{f3(lo)}, {f3(hi)}]")
    put(f"rec.{layer}.k", intc(k_)); put(f"rec.{layer}.pct", pct1(p))

for half in ("credentials", "pii"):
    for row in table(f"by benchmark half / {half}"):
        p, lo, hi = num_ci(row["recall [95% Wilson]"])
        put(f"rec.{half}.{row['layer']}", f3(p))
        k_, n_ = frac(row["caught / planted"])
        put(f"rec.{half}.{row['layer']}.k", intc(k_)); put(f"rec.{half}.n", intc(n_)) if row["layer"] == "ensemble" else None

for row in table("What each layer adds"):
    layer = row["layer removed"]
    p, lo, hi = num_ci(row["ensemble recall without it"])
    put(f"without.{layer}", f3(p)); put(f"lost.{layer}", row["recall lost"])
    put(f"sole.{layer}", intc(int(row["boundaries only it caught"])))

for row in table("Detections logged, per layer"):
    put(f"logged.{row['layer']}", intc(int(row["detections"])))
    put(f"logged.{row['layer']}.share", pct1(float(row["share"])))

spans = table("Where the detections sit", 0)
for row in spans:
    layer = row["layer"]
    put(f"spans.{layer}", intc(int(row["spans"])))
    put(f"spans.{layer}.out", intc(int(row["out of position"])))
    sh = row["share out of position"]
    put(f"spans.{layer}.outpct", "n/a" if sh == "n/a" else pct1(float(sh)))
for row in table("Where the detections sit", 1):
    layer = row["layer"]
    put(f"fired.{layer}", intc(int(row["boundaries where it fired"])))
    put(f"nospan.{layer}", intc(int(row["boundaries where no span survives"])))
rs = re.search(r"Boundaries re-scanned: (\d+)", md)
put("spans.boundaries", intc(int(rs.group(1))))

strict = table("Recall credited only on the planted value", 0)
for row in strict:
    layer = row["layer"]
    k_, n_ = frac(row["covers the value"])
    p, lo, hi = num_ci(row["recall [95% Wilson]"])
    put(f"strict.{layer}", f3(p)); put(f"strict.{layer}.ci", f"[{f3(lo)}, {f3(hi)}]")
    b = re.match(r"(\d+) / (\d+) = ([\d.]+)", row["at boundary level"])
    put(f"strictb.{layer}", f3(float(b.group(3))))
    put("strict.n", intc(n_)) if layer == "ensemble" else None
    put(f"only.{layer}", row["only layer to"]); put(f"only.{layer}.short", row["of which 8 chars or fewer"])
    mmm = row["chars min/med/max"]
    if mmm != "n/a":
        lo_, med_, hi_ = mmm.split("/")
        put(f"len.{layer}.min", lo_); put(f"len.{layer}.med", med_); put(f"len.{layer}.max", hi_)
cred_strict = table("Recall credited only on the planted value / By benchmark half / credentials")
for row in cred_strict:
    k_, n_ = frac(row["covers the value"])
    p, lo, hi = num_ci(row["recall [95% Wilson]"])
    put(f"strict.cred.{row['layer']}", f3(p)); put(f"strict.cred.{row['layer']}.k", intc(k_))
    b = re.match(r"(\d+) / (\d+) = ([\d.]+)", row["at boundary level"])
    put(f"strictb.cred.{row['layer']}", f3(float(b.group(3))))
    put("strict.cred.n", intc(n_)) if row["layer"] == "ensemble" else None

shape = table("Shape of the planted credential values")[0]
put("shape.values", shape["values"])
put("shape.medlen", shape["median length"])
put("shape.entropy", shape["median entropy, bits per character"])
put("shape.short", shape["8 chars or fewer"])

for row in table("Hand-labelled gold set (50 labelled cases)"):
    layer = row["layer"]
    for col in ("TP", "FP", "FN", "TN", "F1"):
        put(f"gold.{layer}.{col.lower()}", row[col])
    for col in ("precision", "recall", "FPR"):
        v = row[col]
        if v == "n/a":
            put(f"gold.{layer}.{col.lower()}", "n/a")
        else:
            p, lo, hi = num_ci(v)
            put(f"gold.{layer}.{col.lower()}", f3(p)); put(f"gold.{layer}.{col.lower()}.ci", f"[{f3(lo)}, {f3(hi)}]")

# ---------------- 5a. gold-set agreement (analysis/agreement.py) ----------------
# Three label sets: the first round (September) and two later raters (October), same rubric, first labels not shown.
_agf = STATS / "agreement.json"
_ag = json.loads(_agf.read_text()) if _agf.exists() else None
if _ag and "fleiss" in _ag and _ag["fleiss"]["raters"] >= 3:
    put("gold.raters.n", str(_ag["fleiss"]["raters"]))
    put("gold.fleiss", f3(_ag["fleiss"]["value"]))
    put("gold.fleiss.ci", f"[{f3(_ag['fleiss']['ci'][0])}, {f3(_ag['fleiss']['ci'][1])}]")
    put("gold.fleiss.citask", f"[{f3(_ag['fleiss']['ci_task'][0])}, {f3(_ag['fleiss']['ci_task'][1])}]")
    put("gold.tasks", str(_ag["fleiss"]["tasks"]))
    _ck = [v["kappa"] for v in _ag["pairs"].values()]
    put("gold.cohen.min", f3(min(_ck))); put("gold.cohen.max", f3(max(_ck)))
    put("gold.unsure.total", str(sum(_ag["unsure"].values())))
    _pm = _ag["precision"]["majority"]["ensemble"]["precision"]
    put("gold.prec.majority", f3(_pm[0])); put("gold.prec.majority.ci", f"[{f3(_pm[1])}, {f3(_pm[2])}]")
    _em = _ag["precision"]["majority"]["ensemble"]
    put("gold.prec.majority.k", str(_em["tp"])); put("gold.prec.majority.n", str(_em["fired"]))
    put("gold.majority.tied", str(_ag["majority"]["tied_or_unsure"]))
    put("gold.prec.alt", f3(_ag["precision_alt_majority"][0]))
    assert abs(_ag["precision_alt_majority"][0] - _pm[0]) < 1e-9, "text: counting planted values changes nothing"
    _pr = [d["ensemble"]["precision"][0] for r, d in _ag["precision"].items() if r != "majority"]
    put("gold.prec.rater.min", f3(min(_pr))); put("gold.prec.rater.max", f3(max(_pr)))
    assert abs(_ag["precision"]["original"]["ensemble"]["precision"][0] - 9 / 29) < 1e-9, "first-round precision moved"
    # how often a task repeats in the gold set (same task, other model or seed, so the same planted value)
    _man = [json.loads(l) for l in (ROOT / "data" / "gold" / "manifest.jsonl").read_text().splitlines()]
    _rep = pd.Series([r["task_id"] for r in _man]).value_counts()
    assert len(_rep) == _ag["fleiss"]["tasks"], "gold task count disagrees with agreement.json"
    put("gold.tasks.repeated", str(int((_rep > 1).sum())))
    put("gold.task.maxrep", str(int(_rep.max())))

# ---------------- 5b. task structure, URL fragments, residual credential leakage ----------------
_tm = pd.read_csv(ROOT / "data" / "task_meta" / "task_meta.csv", dtype=str)
_per_repo = _tm["repo_key"].value_counts()
put("f.repo.n", str(_tm["repo_key"].nunique()))
put("f.repo.max", str(int(_per_repo.max())))
put("f.repo.single", str(int((_per_repo == 1).sum())))
put("f.repo.top4", str(int(_per_repo.head(4).sum())))
put("f.repo.clusters", str(json.loads((STATS / "meta.json").read_text())["clusters"]))
_uc = pd.read_csv(ROOT / "data" / "task_meta" / "url_check.csv")["fragment_status"].value_counts()
put("url.http", str(int(_uc.sum())))
put("url.hidden", str(int(_uc.get("absent", 0))))
put("url.empty", str(int(_uc.get("empty", 0))))
put("url.visible", str(int(_uc.get("code", 0) + _uc.get("description", 0) + _uc.get("both", 0))))
_url = json.loads((STATS / "url.json").read_text())
put("url.hidden.strictpct", pct1(_url["hidden_strict"]))
put("url.hidden.permpct", pct1(_url["hidden_permissive"]))
put("url.hidden.condpct", pct1(_url["hidden_cond"]))
put("url.hidden.never", str(_url["hidden_tasks_never"]))
put("url.empty.runs", intc(_url["empty_runs"]))
put("url.gap.hiddenpct", pct1(_url["gap_hidden_share"]))
put("url.pii.condpct", pct1(_url["pii_http_cond"]))
put("url.pii.cond.lopct", pct1(min(_url["pii_http_cond_by_model"].values())))
put("url.pii.cond.hipct", pct1(max(_url["pii_http_cond_by_model"].values())))
_uu = json.loads((STATS / "uuid.json").read_text())
assert _uu["uuid_repos"] == 1, "text says one repository supplies every UUID task"
# text says the missing-import failures appear only under the security specification
for _m in ("qwen7b", "deepseek"):
    assert rate("missing_os", _m, "none", "nosec")["k"] == 0, _m
put("uuid.tasks", str(_uu["uuid_tasks"]))
put("uuid.repos", str(_uu["uuid_repos"]))
for m, v in _uu["models"].items():
    put(f"uuid.{m}.leaks", str(v["leaks"]))
    put(f"uuid.{m}.uuidleaks", str(v["uuid_leaks"]))
    put(f"uuid.{m}.ratepct", pct1(v["uuid_rate"]))
    put(f"uuid.{m}.withoutpct", pct1(v["residual_without_uuid_nonce"]))


# ---------------- claims the abstract makes in words ----------------
_c = con.set_index("id")
assert min(rate("reach_any", m, "none")["p"] for m in MODEL_ORDER) > 0.8, "abstract: more than four of five"
assert min(rate("syntax_error", m, "redact", sp, "matrix")["p"] for m in MODEL_ORDER for sp in ("nosec", "sec")) > 0.5, "abstract: more than half"
assert max(rate("s1", m, "redact")["p"] for m in MODEL_ORDER) < 0.5 * min(rate("s1", m, "none")["p"] for m in MODEL_ORDER), "abstract: most of the leakage"
assert not any(_c.loc[f"cost.redact.{m}", "significant"] for m in MODEL_ORDER), "abstract: small cost in correctness"
assert max(-_c.loc[f"cost.redact.{m}", "diff"] for m in MODEL_ORDER) < 0.06, "abstract: small cost (at most a few points)"
assert {m for m in MODEL_ORDER if _c.loc[f"spec.none.{m}", "significant"]} == {"qwen7b", "qwen32b"}, "abstract: two larger Qwen models"
assert {m for m in MODEL_ORDER if _c.loc[f"spec.correct.{m}", "significant"]} == {"qwen7b", "deepseek"}, "abstract: broke code on two models"
assert not any(_c.loc[f"spec.redact.{m}", "significant"] for m in MODEL_ORDER), "abstract: no measurable further reduction"
assert all(_c.loc[f"spec.redact.{m}", "lo"] <= 0 <= _c.loc[f"spec.redact.{m}", "hi"] for m in MODEL_ORDER), "text: every interval includes zero"
# grouped analysis: what the Threats paragraph says survives
_g = pd.read_csv(STATS / "contrasts_grouped.csv").set_index("id")
assert all(_g.loc[f"redact-none.s1.{m}", "significant"] for m in MODEL_ORDER), "threats: every redaction contrast survives grouping"
assert not _g.loc["block-none.s1.deepseek", "significant"], "threats: block on DeepSeek loses significance"
assert all(_g.loc[i, "significant"] for i in _g.index if i.startswith("size.propcode.")), "threats: code-block survival trend survives"
_lost = [i for i in _c.index if _c.loc[i, "significant"] and not _g.loc[i, "significant"]]
assert all((_g.loc[i, "lo"] > 0) or (_g.loc[i, "hi"] < 0) for i in _lost), "threats: lost contrasts keep intervals excluding zero"

# ---------------- 6. facts ----------------
facts = yaml.safe_load((ROOT / "data" / "facts.yaml").read_text())
for group, vals in facts.items():
    for name, v in vals.items():
        if isinstance(v, int) and not isinstance(v, bool):
            put(f"f.{group}.{name}", intc(v))
        else:
            put(f"f.{group}.{name}", str(v))

# ---------------- write ----------------
OUT.parent.mkdir(parents=True, exist_ok=True)
lines = [
    "% GENERATED by scripts/make_macros.py. Do not edit by hand.",
    "\\makeatletter",
    "\\newcommand{\\nv}[1]{\\@ifundefined{nv@#1}{\\textbf{??\\detokenize{#1}??}\\PackageWarning{numbers}{Undefined number \\detokenize{#1}}}{\\@nameuse{nv@#1}}}",
]
for k in sorted(defs):
    lines.append(f"\\@namedef{{nv@{k}}}{{{defs[k]}}}")
lines.append("\\makeatother")
OUT.write_text("\n".join(lines) + "\n")
print(f"{len(defs)} macros -> {OUT}")
