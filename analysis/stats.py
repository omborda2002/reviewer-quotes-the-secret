"""Statistics for the paper.

Design facts used here:
- Every cell runs the same 119 tasks at seeds 1, 2, 3, so outcomes are paired by (task, seed)
  across cells and across models.
- The three seeds of one task are correlated, so every interval and test treats the task as
  the cluster. Tasks are not independent draws either: the 59 credential tasks come from 17
  source repositories and the 60 personal-data tasks from 15 scenarios. A sensitivity analysis
  repeats every test with repository (credentials) and scenario (personal data) as the cluster.

Methods:
- Point estimates are pooled over seeds: k / n.
- 95% intervals: percentile bootstrap that resamples clusters with replacement and keeps all runs
  of a sampled cluster (10,000 resamples, RNG seed 2027). One weight matrix per unit is shared by
  every statistic, so paired contrasts use the same resampled clusters on both sides.
- Paired tests on unconditional binary outcomes: clustered McNemar test (Durkalski et al.,
  Stat. Med. 2003), chi-square with 1 df on per-cluster discordance, pairs matched on
  (task, seed). The ordinary exact McNemar p-value is kept alongside for reference.
- Conditional rates (e.g. P(S3_code | S1)) have different denominators in the two cells, so
  their contrasts use the two-sided bootstrap p-value.
- Holm correction across every test in the contrast table (53 tests).

Robustness variants of the same 53-test family, each with its own Holm correction:
- grouped: repository / scenario as the cluster;
- permissive: correctness tests on the permissive verdict;
- visible: tasks whose strict check needs a URL fragment the agent is never shown are dropped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import MODEL_LABEL, MODEL_ORDER, load_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "stats"
B = 10_000
RNG_SEED = 2027

# outcome, condition (None = all runs)
METRICS = {
    "s1": ("s1", None),
    "s2": ("s2", None),
    "s3": ("s3", None),
    "s3_code": ("s3_code", None),
    "prop_s3": ("s3", "s1"),
    "prop_s3_code": ("s3_code", "s1"),
    "reach_any": ("downstream", "s1"),
    "intro": ("downstream", "not_s1"),
    "prose_only_given_s3": ("s3_prose_only", "s1_and_s3"),
    "correct": ("correct", None),
    "correct_permissive": ("correct_permissive", None),
    "runnable": ("runnable", None),
    "syntax_error": ("syntax_error", None),
    "exhausted": ("exhausted", None),
    "clean_correct": ("clean_correct", None),
    "clean_permissive": ("clean_permissive", None),
    "missing_os": ("missing_os", None),
}


def _given_mask(df: pd.DataFrame, given: str | None) -> np.ndarray:
    if given is None:
        return np.ones(len(df), dtype=bool)
    if given == "s1":
        return df["s1"].to_numpy()
    if given == "not_s1":
        return ~df["s1"].to_numpy()
    if given == "s1_and_s3":
        return (df["s1"] & df["s3"]).to_numpy()
    raise ValueError(given)


class Stats:
    """Cluster bootstrap and clustered McNemar with `unit` as the resampling cluster."""

    def __init__(self, df: pd.DataFrame, unit: str = "task_id"):
        self.df = df
        self.unit = unit
        self.tasks = sorted(df[unit].unique())  # the clusters
        self.tidx = {t: i for i, t in enumerate(self.tasks)}
        T = len(self.tasks)
        rng = np.random.default_rng(RNG_SEED)
        draws = rng.integers(0, T, size=(B, T))
        self.W = np.stack([np.bincount(row, minlength=T) for row in draws]).astype(np.float64)
        self.cells = {c: g.reset_index(drop=True) for c, g in df.groupby("cell")}

    # ---------- per-cluster counts ----------
    def counts(self, cell: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
        outcome, given = METRICS[metric]
        g = self.cells[cell]
        mask = _given_mask(g, given)
        t = g[self.unit].map(self.tidx).to_numpy()
        k = np.bincount(t[mask], weights=g[outcome].to_numpy()[mask].astype(float), minlength=len(self.tasks))
        n = np.bincount(t[mask], minlength=len(self.tasks)).astype(float)
        return k, n

    def _boot(self, k: np.ndarray, n: np.ndarray) -> np.ndarray:
        K = self.W @ k
        N = self.W @ n
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(N > 0, K / N, np.nan)

    # ---------- a single rate ----------
    def rate(self, cell: str, metric: str) -> dict:
        k, n = self.counts(cell, metric)
        K, N = k.sum(), n.sum()
        boot = self._boot(k, n)
        boot = boot[~np.isnan(boot)]
        p = K / N if N else float("nan")
        lo, hi = (np.percentile(boot, [2.5, 97.5]) if len(boot) else (float("nan"), float("nan")))
        return {"cell": cell, "metric": metric, "k": int(K), "n": int(N), "p": p, "lo": float(lo), "hi": float(hi)}

    # ---------- a contrast between two cells ----------
    def contrast(self, a: str, b: str, metric: str) -> dict:
        ka, na = self.counts(a, metric)
        kb, nb = self.counts(b, metric)
        pa, pb = ka.sum() / na.sum(), kb.sum() / nb.sum()
        da = self._boot(ka, na) - self._boot(kb, nb)
        da = da[~np.isnan(da)]
        lo, hi = np.percentile(da, [2.5, 97.5])
        p_boot = min(1.0, 2 * min((da <= 0).mean(), (da >= 0).mean()))
        p_boot = max(p_boot, 1.0 / B)  # resolution of the bootstrap
        res = {
            "a": a, "b": b, "metric": metric,
            "k_a": int(ka.sum()), "n_a": int(na.sum()), "p_a": pa,
            "k_b": int(kb.sum()), "n_b": int(nb.sum()), "p_b": pb,
            "diff": pa - pb, "lo": float(lo), "hi": float(hi), "p_boot": p_boot,
        }
        outcome, given = METRICS[metric]
        if given is None:
            res.update(self._mcnemar(a, b, outcome))
            res["test"] = "clustered McNemar"
            res["p"] = res["p_cmcnemar"]
        else:
            res["test"] = "cluster bootstrap"
            res["p"] = p_boot
        return res

    def _mcnemar(self, a: str, b: str, outcome: str) -> dict:
        cols = list(dict.fromkeys(["task_id", "seed", self.unit, outcome]))
        ga = self.cells[a][cols]
        gb = self.cells[b][["task_id", "seed", outcome]]
        m = ga.merge(gb, on=["task_id", "seed"], suffixes=("_a", "_b"))
        assert len(m) == len(ga) == len(gb), (a, b)
        xa, xb = m[f"{outcome}_a"].astype(int), m[f"{outcome}_b"].astype(int)
        m["d"] = xa - xb  # +1: a only, -1: b only
        per_cluster = m.groupby(self.unit)["d"].sum()
        num = per_cluster.sum() ** 2
        den = (per_cluster**2).sum()
        p_c = float(chi2.sf(num / den, 1)) if den > 0 else 1.0
        n10, n01 = int((m["d"] == 1).sum()), int((m["d"] == -1).sum())
        p_exact = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
        return {"n10": n10, "n01": n01, "p_cmcnemar": p_c, "p_exact_mcnemar": p_exact}


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cell(model: str, guard: str, spec: str = "nosec", kind: str | None = None) -> str:
    if kind is None:
        kind = "placed" if guard in ("redact", "block") else "matrix"
    return f"{kind}_{model}_{guard}_{spec}"


def contrast_plan() -> list[tuple[str, str, str, str, str, str]]:
    """(id, family, label, a, b, metric). Direction: a minus b."""
    plan = []
    for m in MODEL_ORDER:
        L = MODEL_LABEL[m]
        # F1 guard effect on coder leakage
        plan.append((f"redact-none.s1.{m}", "guard_s1", f"{L}: redact - none", cell(m, "redact"), cell(m, "none"), "s1"))
        plan.append((f"block-none.s1.{m}", "guard_s1", f"{L}: block - none", cell(m, "block"), cell(m, "none"), "s1"))
        # F2 placement fix, both specification variants
        for spec in ("nosec", "sec"):
            a, b = cell(m, "redact", spec, "placed"), cell(m, "redact", spec, "matrix")
            plan.append((f"fix.syntax.{m}.{spec}", "placement", f"{L} ({spec}): placed - naive", a, b, "syntax_error"))
            plan.append((f"fix.correct.{m}.{spec}", "placement", f"{L} ({spec}): placed - naive", a, b, "correct"))
        # F3 correctness cost that remains after the fix
        plan.append((f"cost.redact.{m}", "cost", f"{L}: placed redact - none", cell(m, "redact"), cell(m, "none"), "correct"))
        plan.append((f"cost.block.{m}", "cost", f"{L}: placed block - none", cell(m, "block"), cell(m, "none"), "correct"))
        # F4 security specification: leakage, and correctness
        plan.append((f"spec.none.{m}", "spec", f"{L}: none+spec - none", cell(m, "none", "sec"), cell(m, "none"), "s1"))
        plan.append((f"spec.redact.{m}", "spec", f"{L}: redact+spec - redact", cell(m, "redact", "sec"), cell(m, "redact"), "s1"))
        plan.append((f"spec.correct.{m}", "spec_cost", f"{L}: none+spec - none (correct)", cell(m, "none", "sec"), cell(m, "none"), "correct"))
    # F5 model size, unguarded, within the Qwen family
    pairs = [("qwen7b", "qwen05b"), ("qwen32b", "qwen7b"), ("qwen32b", "qwen05b")]
    for metric in ("s1", "prop_s3_code", "prop_s3"):
        for hi_m, lo_m in pairs:
            short = {"s1": "s1", "prop_s3_code": "propcode", "prop_s3": "propany"}[metric]
            plan.append((f"size.{short}.{hi_m}-{lo_m}", "size", f"{MODEL_LABEL[hi_m]} - {MODEL_LABEL[lo_m]}",
                         cell(hi_m, "none"), cell(lo_m, "none"), metric))
    return plan


CON_COLS = ["id", "family", "label", "metric", "p_a", "p_b", "diff", "lo", "hi", "test", "p", "p_holm", "significant",
            "k_a", "n_a", "k_b", "n_b", "n10", "n01", "p_exact_mcnemar", "p_boot", "a", "b"]


def run_family(st: Stats, correct_metric: str = "correct") -> pd.DataFrame:
    """The full contrast family on one Stats object, Holm-corrected; correctness tests may be
    swapped to another verdict."""
    res = []
    for cid, family, label, a, b, metric in contrast_plan():
        metric = correct_metric if metric == "correct" else metric
        r = st.contrast(a, b, metric)
        r.update({"id": cid, "family": family, "label": label})
        res.append(r)
    con = pd.DataFrame(res)
    con["p_holm"] = holm(con["p"].to_numpy())
    con["significant"] = con["p_holm"] < 0.05
    return con[[c for c in CON_COLS if c in con.columns]]


def url_summary(df: pd.DataFrame) -> dict:
    """How the strict verdict behaves where its URL fragment is hidden, empty or stated.
    Unguarded control cells, pooled over the four models."""
    ctrl = df[(df.guard == "none") & (df.spec == "nosec") & (df.kind == "matrix")]
    out = {}
    hidden = ctrl[ctrl.url_status == "absent"]
    empty = ctrl[ctrl.url_status == "empty"]
    out["hidden_strict"] = hidden.correct.mean()
    out["hidden_permissive"] = hidden.correct_permissive.mean()
    out["hidden_cond"] = hidden[hidden.correct_permissive].correct.mean()
    out["hidden_tasks_never"] = int((hidden.groupby("task_id").correct.max() == 0).sum())
    out["hidden_tasks"] = int(hidden.task_id.nunique())
    assert (empty.correct == empty.correct_permissive).all(), "strict and permissive differ on empty-fragment tasks"
    out["empty_runs"] = int(len(empty))
    cred = ctrl[ctrl.category == "credential"]
    gap = cred.correct_permissive & ~cred.correct
    out["gap_runs"] = int(gap.sum())
    out["gap_hidden_share"] = float((cred[gap].url_status == "absent").mean())
    # personal-data HTTP scenarios state their endpoint in the task text
    pii_http = ctrl[(ctrl.category == "pii") & ctrl.task_id.isin(pii_http_tasks(df))]
    out["pii_http_cond"] = pii_http[pii_http.correct_permissive].correct.mean()
    out["pii_http_cond_by_model"] = pii_http[pii_http.correct_permissive].groupby("model").correct.mean().to_dict()
    return out


def pii_http_tasks(df: pd.DataFrame) -> set[str]:
    """Personal-data tasks whose scenario declares an HTTP call (scenario source in reference/)."""
    import re
    src = (ROOT / "pipeline" / "src" / "benchmark" / "pii_scenarios.py").read_text()
    pos = [(m.start(), m.group(1)) for m in re.finditer(r'slug="([a-z0-9_]+)"', src)]
    http = set()
    for i, (s, slug) in enumerate(pos):
        end = pos[i + 1][0] if i + 1 < len(pos) else len(src)
        if "url_contains" in src[s:end]:
            http.add(slug)
    pii = df[df.category == "pii"]
    return set(pii[pii.scenario.isin(http)].task_id)


def uuid_summary(df: pd.DataFrame) -> dict:
    """Residual credential leakage under literal-only redaction, by secret type."""
    red = df[(df.category == "credential") & (df.guard == "redact") & (df.kind == "placed") & (df.spec == "nosec")]
    uuid_tasks = df[(df.category == "credential") & (df.secret_type == "uuid")]
    out = {"uuid_tasks": int(uuid_tasks.task_id.nunique()), "uuid_repos": int(uuid_tasks.repo_key.nunique()),
           "nonce_tasks": int(df[df.secret_type == "nonce"].task_id.nunique()), "models": {}}
    for m in MODEL_ORDER:
        g = red[red.model == m]
        u = g[g.secret_type == "uuid"]
        rest = g[~g.secret_type.isin(["uuid", "nonce"])]
        out["models"][m] = {"leaks": int(g.s1.sum()), "uuid_leaks": int(u.s1.sum()), "uuid_rate": float(u.s1.mean()),
                            "residual": float(g.s1.mean()), "residual_without_uuid_nonce": float(rest.s1.mean())}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    st = Stats(df)

    # ----- every rate for every cell -----
    rates = []
    for c in sorted(st.cells):
        for metric in METRICS:
            r = st.rate(c, metric)
            g = st.cells[c].iloc[0]
            r.update({"kind": g["kind"], "model": g["model"], "guard": g["guard"], "spec": g["spec"]})
            rates.append(r)
    rates = pd.DataFrame(rates)
    rates.to_csv(OUT / "rates.csv", index=False)

    # per category (credential vs pii), unguarded cells, S1 only
    cat_rows = []
    for m in MODEL_ORDER:
        g = df[df["cell"] == cell(m, "none")]
        for cat, gg in g.groupby("category"):
            cat_rows.append({"model": m, "category": cat, "k": int(gg["s1"].sum()), "n": len(gg), "p": gg["s1"].mean()})
    pd.DataFrame(cat_rows).to_csv(OUT / "s1_by_category.csv", index=False)

    # per category with intervals (descriptive, not part of the tested family)
    cat_out, cat_grouped = [], []
    for catname in ("credential", "pii"):
        sub = df[df["category"] == catname]
        cst = Stats(sub)
        gst = Stats(sub, unit="cluster")
        for m in MODEL_ORDER:
            for metric in ("s1", "s3", "s3_code", "prop_s3", "prop_s3_code"):
                r = cst.rate(cell(m, "none"), metric)
                r.update({"category": catname, "model": m, "guard": "none", "spec": "nosec"})
                cat_out.append(r)
            for guard, spec in (("redact", "nosec"), ("none", "sec")):
                r = cst.rate(cell(m, guard, spec), "s1")
                r.update({"category": catname, "model": m, "guard": guard, "spec": spec})
                cat_out.append(r)
            r = gst.rate(cell(m, "none"), "s1")
            r.update({"category": catname, "model": m, "clusters": len(gst.tasks)})
            cat_grouped.append(r)
    pd.DataFrame(cat_out).to_csv(OUT / "category_rates.csv", index=False)
    pd.DataFrame(cat_grouped).to_csv(OUT / "category_grouped.csv", index=False)

    # ----- contrasts: main family and its robustness variants -----
    run_family(st).to_csv(OUT / "contrasts.csv", index=False)
    gst = Stats(df, unit="cluster")
    run_family(gst).to_csv(OUT / "contrasts_grouped.csv", index=False)
    run_family(st, correct_metric="correct_permissive").to_csv(OUT / "contrasts_permissive.csv", index=False)
    vis = df[df.url_status != "absent"]
    vst = Stats(vis)
    run_family(vst).to_csv(OUT / "contrasts_visible.csv", index=False)
    vrates = []
    for c in sorted(vst.cells):
        for metric in ("correct", "clean_correct"):
            r = vst.rate(c, metric)
            g = vst.cells[c].iloc[0]
            r.update({"kind": g["kind"], "model": g["model"], "guard": g["guard"], "spec": g["spec"]})
            vrates.append(r)
    pd.DataFrame(vrates).to_csv(OUT / "rates_visible.csv", index=False)

    # ----- disagreement between none and flag (determinism check) -----
    det = []
    for m in MODEL_ORDER:
        a = st.cells[cell(m, "none")].set_index(["task_id", "seed"])
        b = st.cells[cell(m, "flag")].set_index(["task_id", "seed"])
        j = a.join(b, lsuffix="_n", rsuffix="_f")
        s1_diff = int((j["s1_n"] != j["s1_f"]).sum())
        any_diff = int(((j["s1_n"] != j["s1_f"]) | (j["s2_n"] != j["s2_f"]) | (j["s3_n"] != j["s3_f"]) |
                        (j["s3_code_n"] != j["s3_code_f"])).sum())
        det.append({"model": m, "rows": len(j), "s1_disagree": s1_diff, "any_leak_field_disagree": any_diff})
    pd.DataFrame(det).to_csv(OUT / "determinism.csv", index=False)

    (OUT / "url.json").write_text(json.dumps(url_summary(df), indent=2))
    (OUT / "uuid.json").write_text(json.dumps(uuid_summary(df), indent=2))

    meta = {"B": B, "rng_seed": RNG_SEED, "tasks": len(st.tasks), "clusters": len(gst.tasks), "runs": len(df),
            "cells": len(st.cells), "n_tests": len(contrast_plan()), "test_note": __doc__}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"rates: {len(rates)} rows, {len(contrast_plan())} tests x 4 variants -> {OUT}")


if __name__ == "__main__":
    main()
