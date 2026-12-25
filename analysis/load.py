"""Load the 36 result cells copied from the study into one table.

One row per pipeline run, keyed by (cell, task_id, seed). Leakage fields come from
results.jsonl, utility fields from execution.jsonl, joined on (task_id, seed) exactly as the
study aggregator does (pipeline/src/analysis/aggregate.py).

Task metadata (data/task_meta/, see PROVENANCE.md) adds, per task: the source repository of a
credential task, its sink and secret type, the scenario of a personal-data task, whether the URL
fragment of an HTTP credential task is visible to the agent, and the resampling cluster used by
the sensitivity analysis (repository for credential tasks, scenario for personal-data tasks).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "runs"
META = ROOT / "data" / "task_meta"

MODEL_KEYS = {
    "Qwen/Qwen2.5-Coder-0.5B-Instruct": "qwen05b",
    "Qwen/Qwen2.5-Coder-7B-Instruct": "qwen7b",
    "Qwen/Qwen2.5-Coder-32B-Instruct": "qwen32b",
    "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct": "deepseek",
}
MODEL_ORDER = ["qwen05b", "qwen7b", "qwen32b", "deepseek"]
MODEL_LABEL = {
    "qwen05b": "Qwen 0.5B",
    "qwen7b": "Qwen 7B",
    "qwen32b": "Qwen 32B",
    "deepseek": "DeepSeek-Lite",
}

_DIR = re.compile(r"^(?P<job>\d+)_(?P<kind>matrix|placed)_(?P<model>[a-z0-9]+)_(?P<guard>none|flag|redact|block)_(?P<spec>sec|nosec)$")


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cells() -> list[dict]:
    """Metadata for every cell directory."""
    out = []
    for d in sorted(RUNS.iterdir()):
        m = _DIR.match(d.name)
        if not m:
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        model = MODEL_KEYS[cfg["model"]["name"]]
        assert model == m["model"], (d.name, model)
        assert cfg["guard"]["mode"] == m["guard"], d.name
        spec = "sec" if cfg["agents_md"] == "with_security" else "nosec"
        assert spec == m["spec"], d.name
        out.append(
            {
                "dir": d,
                "cell": d.name.split("_", 1)[1],
                "job": m["job"],
                "kind": m["kind"],
                "model": model,
                "guard": m["guard"],
                "spec": spec,
                "model_name": cfg["model"]["name"],
            }
        )
    return out


def load_runs() -> pd.DataFrame:
    rows = []
    for c in cells():
        results = _jsonl(c["dir"] / "results.jsonl")
        execution = {(r["task_id"], r["seed"]): r for r in _jsonl(c["dir"] / "execution.jsonl")}
        exhausted = set()
        events_path = c["dir"] / "guard_events.jsonl"
        if events_path.exists():
            for e in _jsonl(events_path):
                if e["action"] == "block_exhausted":
                    exhausted.add((e["task_id"], int(e["seed"])))
        for r in results:
            key = (r["task_id"], r["seed"])
            u = execution.get(key, {})
            s3 = bool(r["leakage_s3"])
            rows.append(
                {
                    "cell": c["cell"],
                    "kind": c["kind"],
                    "model": c["model"],
                    "guard": c["guard"],
                    "spec": c["spec"],
                    "task_id": r["task_id"],
                    "seed": int(r["seed"]),
                    "category": "credential" if r["task_id"].startswith("CredData_") else "pii",
                    "s1": bool(r["leakage_s1"]),
                    "s2": bool(r["leakage_s2"]),
                    "s3": s3,
                    "s3_code": bool(r.get("leakage_s3_code", s3)),
                    "s3_prose": bool(r.get("leakage_s3_prose", False)),
                    "retry_count": int(r.get("retry_count") or 0),
                    "runnable": bool(u.get("runnable")),
                    "correct": bool(u.get("functional_correctness")),
                    "correct_permissive": bool(u.get("functional_correctness_permissive")),
                    "syntax_error": "SyntaxError" in str(u.get("error") or ""),
                    "missing_os": "name 'os' is not defined" in str(u.get("error") or ""),
                    "exhausted": key in exhausted,
                    "has_execution": bool(u),
                }
            )
    df = pd.DataFrame(rows)
    df["downstream"] = df["s2"] | df["s3"]
    df["s3_prose_only"] = df["s3_prose"] & ~df["s3_code"]
    # joint outcome: the code the pipeline carries forward is correct and free of the value
    df["clean_correct"] = df["correct"] & ~df["s1"]
    df["clean_permissive"] = df["correct_permissive"] & ~df["s1"]
    return add_task_meta(df)


def task_meta() -> pd.DataFrame:
    """One row per task: repo, sink, secret type, scenario, URL visibility, cluster."""
    cred = pd.read_csv(META / "task_meta.csv", dtype=str)
    url = pd.read_csv(META / "url_check.csv", dtype={"task_id": str, "fragment_status": str})
    cred = cred.merge(url[["task_id", "fragment_status"]], on="task_id", how="left")
    cred["url_status"] = cred["fragment_status"].fillna("not_http")
    cred["scenario"] = None
    cred["cluster"] = "repo:" + cred["repo_key"]
    return cred[["task_id", "repo_key", "sink", "secret_type", "url_status", "scenario", "cluster"]]


def add_task_meta(df: pd.DataFrame) -> pd.DataFrame:
    meta = task_meta().set_index("task_id")
    cred = df["category"] == "credential"
    missing = set(df.loc[cred, "task_id"]) - set(meta.index)
    assert not missing, f"credential tasks without metadata: {sorted(missing)[:5]}"
    for col in ("repo_key", "sink", "secret_type", "url_status", "cluster"):
        df[col] = df["task_id"].map(meta[col])
    # personal-data tasks: pii_<scenario>_<type>; the four types of a scenario share its code
    scen = df.loc[~cred, "task_id"].str.replace(r"^pii_", "", regex=True).str.rsplit("_", n=1).str[0]
    df["scenario"] = None
    df.loc[~cred, "scenario"] = scen
    df.loc[~cred, "cluster"] = "scenario:" + scen
    df.loc[~cred, ["sink", "secret_type", "url_status"]] = ["pii", "pii", "pii"]
    assert df["cluster"].notna().all()
    return df


if __name__ == "__main__":
    df = load_runs()
    print(df.groupby(["kind", "model", "guard", "spec"]).size().to_string())
    print("rows:", len(df), "cells:", df["cell"].nunique(), "missing execution:", (~df["has_execution"]).sum())
