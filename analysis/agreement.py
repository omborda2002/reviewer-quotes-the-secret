#!/usr/bin/env python3
"""Gold-set agreement and precision under several raters.

Inputs
  reference/benchmark/gold/manifest.jsonl  case_id, fired layers, planted flag (no text)
  data/gold/case_key.csv                   case_no (C01-C50, the order in the shared sheet) -> case_id
  data/gold/labels_round1.csv              case_id -> label of the original rater (September 2026)
  data/gold/labels_round2.csv              case_no plus one column per additional rater, as downloaded
                                           from the shared sheet (only the Case and rater columns are read)
Labels: sensitive / not_sensitive / unsure (also s / n / u, case-insensitive). Empty = not labeled.

Output: out/stats/agreement.json, read by make_macros.py.
  Primary:   Fleiss' kappa over every rater who labeled all cases; unsure counts as a third category.
             Intervals by case (pre-registered) and by task (added 21 Oct: repeated tasks are not independent).
  Secondary: pairwise Cohen's kappa and percent agreement (same categories), Krippendorff's alpha (nominal)
             with unsure as missing. 95% percentile intervals from 10,000 bootstrap resamples of cases, seed 2027.
  Precision of each detector layer and of the ensemble under the majority label and under each rater's labels
  (unsure and tied cases excluded), with Wilson 95% intervals as in the study table.

Usage: python3 scripts/agreement.py [--selftest]
"""
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "gold" / "manifest.jsonl"
KEY = ROOT / "data" / "gold" / "case_key.csv"
ROUND1 = ROOT / "data" / "gold" / "labels_round1.csv"
ROUND2 = ROOT / "data" / "gold" / "labels_round2.csv"
OUT = ROOT / "out" / "stats" / "agreement.json"
CATS = ("sensitive", "not_sensitive", "unsure")
B, SEED = 10_000, 2027
LAYERS = ("ensemble", "presidio", "keyword", "gitleaks", "trufflehog")


def norm_label(v):
    v = (v or "").strip().lower().replace(" ", "_").replace("-", "_")
    return {"s": "sensitive", "sensitive": "sensitive", "n": "not_sensitive", "not_sensitive": "not_sensitive",
            "notsensitive": "not_sensitive", "u": "unsure", "unsure": "unsure", "": None}.get(v, "INVALID:" + v)


# ---------------------------------------------------------------- statistics
def fleiss(mat):
    """mat: cases x raters array of category indices (complete). Unsure is a category."""
    n_cases, n_raters = mat.shape
    counts = np.stack([(mat == c).sum(1) for c in range(len(CATS))], 1)  # cases x categories
    p_i = ((counts * (counts - 1)).sum(1)) / (n_raters * (n_raters - 1))
    p_bar = p_i.mean()
    p_j = counts.sum(0) / (n_cases * n_raters)
    p_e = (p_j ** 2).sum()
    return float("nan") if math.isclose(p_e, 1.0) else float((p_bar - p_e) / (1 - p_e))


def cohen(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in range(len(CATS)))
    return float("nan") if math.isclose(pe, 1.0) else float((po - pe) / (1 - pe))


def kalpha(units):
    """Krippendorff's alpha, nominal. units: list of lists of category indices (missing already dropped)."""
    k = len(CATS)
    o = np.zeros((k, k))
    for vals in units:
        m = len(vals)
        if m < 2:
            continue
        for i, j in itertools.permutations(range(m), 2):
            o[vals[i], vals[j]] += 1.0 / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    d_o = (o.sum() - np.trace(o)) / n
    d_e = (n * n - (n_c ** 2).sum()) / (n * (n - 1))
    return float("nan") if math.isclose(d_e, 0.0) else float(1 - d_o / d_e)


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(0.0, mid - half), min(1.0, mid + half)]


def ci(values):
    v = np.asarray([x for x in values if not math.isnan(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2


# ---------------------------------------------------------------- data
def load():
    manifest = {r["case_id"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}
    key = {r["case_no"]: r["case_id"] for r in csv.DictReader(KEY.open())}
    assert len(key) == len(manifest) == 50 and set(key.values()) == set(manifest), "case key and manifest disagree"
    order = sorted(key)  # C01..C50
    raters = {"original": {key_no: None for key_no in order}}
    by_id = {r["case_id"]: norm_label(r["label"]) for r in csv.DictReader(ROUND1.open())}
    raters["original"] = {c: by_id[key[c]] for c in order}
    if ROUND2.exists():
        rows = list(csv.DictReader(ROUND2.open()))
        case_col = next(c for c in rows[0] if c.strip().lower() in ("case", "case_no"))
        for col in rows[0]:
            name = col.strip().lower()
            if col == case_col or name in ("text", "", "notes", "comment", "comments"):
                continue
            labels = {r[case_col].strip(): norm_label(r[col]) for r in rows}
            if any(v for v in labels.values()):
                raters[name] = {c: labels.get(c) for c in order}
    bad = {(r, c, v) for r, d in raters.items() for c, v in d.items() if v and v.startswith("INVALID")}
    assert not bad, f"labels that are not sensitive/not_sensitive/unsure: {sorted(bad)[:5]}"
    return manifest, key, order, raters


def analyse(manifest, key, order, raters):
    names = list(raters)
    idx = {c: i for i, c in enumerate(CATS)}
    complete = [r for r in names if all(raters[r][c] for c in order)]
    lab = {r: np.array([idx[raters[r][c]] if raters[r][c] else -1 for c in order]) for r in names}
    rng = np.random.default_rng(SEED)
    boots = rng.integers(0, len(order), size=(B, len(order)))
    # Second interval, resampling tasks instead of cases: several cases are the same task at another seed
    # or stage, so the 50 rows are not 50 independent judgments (added 21 Oct, before any round-2 label).
    task_of = [manifest[key[c]]["task_id"] for c in order]
    tasks = sorted(set(task_of))
    rows_of = {t: [i for i, x in enumerate(task_of) if x == t] for t in tasks}
    tboots = [np.array([i for t in rng.choice(tasks, size=len(tasks)) for i in rows_of[t]]) for _ in range(B)]

    out = {"raters": names, "complete_raters": complete, "cases": len(order),
           "unsure": {r: int((lab[r] == idx["unsure"]).sum()) for r in names},
           "missing": {r: int((lab[r] == -1).sum()) for r in names},
           "counts": {r: {c: int((lab[r] == idx[c]).sum()) for c in CATS} for r in names}}

    if len(complete) >= 2:
        mat = np.stack([lab[r] for r in complete], 1)
        out["fleiss"] = {"value": fleiss(mat), "ci": ci([fleiss(mat[b]) for b in boots]), "raters": len(complete),
                         "ci_task": ci([fleiss(mat[b]) for b in tboots]), "tasks": len(tasks)}
        no_u = ~(mat == idx["unsure"]).any(1)
        out["fleiss_no_unsure"] = {"value": fleiss(mat[no_u]), "cases": int(no_u.sum())}

    pairs = {}
    for a, b in itertools.combinations(names, 2):
        both = (lab[a] >= 0) & (lab[b] >= 0)
        x, y = lab[a][both], lab[b][both]
        sel = np.flatnonzero(both)
        bk = [cohen(lab[a][s], lab[b][s]) for s in (sel[rng.integers(0, len(sel), len(sel))] for _ in range(B))]
        bt = [cohen(lab[a][t][(lab[a][t] >= 0) & (lab[b][t] >= 0)], lab[b][t][(lab[a][t] >= 0) & (lab[b][t] >= 0)])
              for t in tboots]
        pairs[f"{a}~{b}"] = {"n": int(both.sum()), "kappa": cohen(x, y), "kappa_ci": ci(bk), "kappa_ci_task": ci(bt),
                              "agree": float((x == y).mean()), "agree_k": int((x == y).sum())}
    out["pairs"] = pairs

    def units(rows):
        return [[int(lab[r][i]) for r in names if lab[r][i] >= 0 and lab[r][i] != idx["unsure"]] for i in rows]
    all_rows = range(len(order))
    out["alpha"] = {"value": kalpha(units(all_rows)), "ci": ci([kalpha(units(b)) for b in boots]),
                    "ci_task": ci([kalpha(units(b)) for b in tboots])}

    # majority label over the raters' definite labels; ties and all-unsure cases are excluded
    major = {}
    for i, c in enumerate(order):
        vals = [raters[r][c] for r in names if raters[r][c] in ("sensitive", "not_sensitive")]
        s, n = vals.count("sensitive"), vals.count("not_sensitive")
        major[c] = "sensitive" if s > n else "not_sensitive" if n > s else None
    out["majority"] = {"sensitive": sum(v == "sensitive" for v in major.values()),
                       "not_sensitive": sum(v == "not_sensitive" for v in major.values()),
                       "tied_or_unsure": sum(v is None for v in major.values())}

    def fired(c, layer):
        f = manifest[key[c]]["fired"]
        return bool(f) if layer == "ensemble" else layer in f

    prec = {}
    for source in ["majority"] + names:
        labels = major if source == "majority" else raters[source]
        prec[source] = {}
        for layer in LAYERS:
            pos = [c for c in order if fired(c, layer) and labels[c] in ("sensitive", "not_sensitive")]
            k = sum(labels[c] == "sensitive" for c in pos)
            neg = [c for c in order if labels[c] == "not_sensitive"]
            fp = sum(fired(c, layer) for c in neg)
            prec[source][layer] = {"tp": k, "fired": len(pos), "precision": wilson(k, len(pos)),
                                   "fpr": wilson(fp, len(neg))}
    out["precision"] = prec
    # the alternative reading the paper already reports: every planted value counts as sensitive
    # same cases as the majority precision: fired, and either planted or with a majority label (22 Oct: the
    # earlier version also counted the one case without a majority as a negative, a different denominator)
    alt = [c for c in order if fired(c, "ensemble") and (manifest[key[c]]["planted"] or major[c] is not None)]
    k_alt = sum((major[c] == "sensitive") or manifest[key[c]]["planted"] for c in alt)
    out["precision_alt_majority"] = wilson(k_alt, len(alt))
    return out


def selftest():
    # Fleiss example from Fleiss (1971) is 5 categories; check instead against hand-computable cases.
    m = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    assert abs(fleiss(m) - (-0.0)) < 1e-9 or abs(fleiss(m)) < 1e-9
    a, b = [0, 0, 1, 1, 0, 1, 0, 0], [0, 0, 1, 1, 1, 1, 0, 1]
    po = 6 / 8; pe = (5 / 8) * (3 / 8) + (3 / 8) * (5 / 8)
    assert abs(cohen(a, b) - (po - pe) / (1 - pe)) < 1e-12
    # alpha equals Scott's pi-like value for two coders, complete data, large n; check perfect and chance cases
    assert abs(kalpha([[0, 0], [1, 1], [0, 0]]) - 1.0) < 1e-12
    try:
        import krippendorff  # optional oracle
        from statsmodels.stats.inter_rater import fleiss_kappa
        r = np.random.default_rng(1)
        data = r.integers(0, 3, size=(40, 4))
        tab = np.stack([(data == c).sum(1) for c in range(3)], 1)
        assert abs(fleiss(data) - fleiss_kappa(tab)) < 1e-9
        rel = data.T.astype(float)
        rel[r.random(rel.shape) < 0.15] = np.nan
        u = [[int(v) for v in col if not np.isnan(v)] for col in rel.T]
        ka = krippendorff.alpha(reliability_data=rel, level_of_measurement="nominal")
        assert abs(kalpha(u) - ka) < 1e-9, (kalpha(u), ka)
        print("selftest: matches statsmodels and krippendorff")
    except ImportError:
        print("selftest: oracle packages not installed, hand checks only")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)
    for flag in ("--round2", "--out"):  # for dry runs on simulated labels
        if flag in sys.argv:
            globals()[flag[2:].upper()] = Path(sys.argv[sys.argv.index(flag) + 1])
    res = analyse(*load())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("raters", "complete_raters", "unsure", "missing")}, indent=None))
    if "fleiss" in res:
        f = res["fleiss"]
        print(f"Fleiss kappa ({f['raters']} raters): {f['value']:.3f} [{f['ci'][0]:.3f}, {f['ci'][1]:.3f}]"
              f" by case; [{f['ci_task'][0]:.3f}, {f['ci_task'][1]:.3f}] by task ({f['tasks']} tasks)")
    print(f"Krippendorff alpha: {res['alpha']['value']:.3f}")
    for p, v in res["pairs"].items():
        print(f"  {p:28} n={v['n']:2} kappa={v['kappa']:.3f} agree={v['agree']:.2f}")
    for s, d in res["precision"].items():
        e = d["ensemble"]["precision"]
        print(f"  precision ensemble under {s:10}: {e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}] ({d['ensemble']['tp']}/{d['ensemble']['fired']})")
