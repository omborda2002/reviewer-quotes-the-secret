# Replication package: leakage in a sequential LLM coding pipeline

This package goes with the paper *The Reviewer Quotes the Secret: Credential and Personal-Data Leakage in a
Sequential LLM Coding Pipeline* by Om Borda and Ivan Yamshchikov (Technical University of Applied
Sciences Würzburg-Schweinfurt), submitted to *Electronics* (MDPI). It contains the pipeline, the guard, the
personal-data task generator, the outcome of every run, and the scripts that produce each number,
table and figure in the paper.

## What is here

| Path | Content |
|---|---|
| `pipeline/src/agents/` | coder, tester and reviewer, with their prompts, and the model wrappers (vLLM) |
| `pipeline/src/pipeline/` | the LangGraph state graph that connects the three stages and the two guards |
| `pipeline/src/guard/` | detectors (gitleaks, TruffleHog, Presidio, keyword rule; the LLM judge was disabled in every run), the flag, redact and block actions, and literal-only placement |
| `pipeline/src/execution/` | the sandbox (mocked libraries, environment lookups answered) and the strict and permissive verdicts |
| `pipeline/src/benchmark/` | the seeded personal-data task generator and the adapter that reads the credential tasks |
| `pipeline/src/experiments/` | run configuration and driver |
| `pipeline/src/analysis/` | the leakage predicate and the original aggregation and reports |
| `data/runs/<cell>/` | one folder per cell (36): `results.jsonl` (leakage at each stage), `execution.jsonl` (runnable, strict and permissive verdicts, error type), `guard_events.jsonl` (detector events; the matched text is stored only as a hash), `config.yaml`, run metadata |
| `data/task_meta/` | source repository, sink and secret type of the 59 credential tasks; whether the URL fragment the strict verdict checks is visible to the model |
| `data/agents_md/` | the control and the security `AGENTS.md` |
| `data/gold/` | the 50 hand-labeled handoffs: which layers fired and whether the planted value is present (`manifest.jsonl`), the three label sets (`labels_round1.csv`, by case id; `labels_round2.csv`, two later raters by sheet number) and the key between the two numberings (`case_key.csv`) |
| `data/facts.yaml` | constants and numbers that the run files cannot produce |
| `data/study_results/detector_metrics.md` | detector metrics computed from the stage texts |
| `analysis/` | `stats.py` (pooled rates, task-clustered bootstrap intervals, clustered McNemar tests, Holm correction, grouped sensitivity analysis), `make_macros.py` (every number printed in the paper), `make_tables.py`, `make_figures.py`, `agreement.py` (agreement between the gold-set raters) |

Cells named `placed_*` run the guard as designed, with literal-only placement. The `matrix_*` redact and
block cells are the comparison with naive placement; the `matrix_*` none and flag cells are unguarded.

## Reproduce the paper's numbers

```
pip install -r requirements.txt
python analysis/stats.py         # out/stats/
python analysis/agreement.py     # out/stats/agreement.json (agreement between the three label sets)
python analysis/make_macros.py   # out/macros/numbers.tex, one macro per number in the paper
python analysis/make_tables.py   # out/tables/
python analysis/make_figures.py  # out/figures/
```

`make_macros.py` also checks the claims the abstract makes in words (for example, that redaction removes
most coder leakage) and stops if the data no longer support them.

## Run the pipeline

The pipeline needs a GPU, vLLM and the credential tasks (see below). From `pipeline/`:

```
pip install -r requirements.txt
python -m src.benchmark.pii_generator                       # regenerates the 60 personal-data tasks
python -m src.experiments.run --config ../data/runs/<cell>/config.yaml
```

**Safety.** The pipeline executes code that the models generate. `pipeline/src/execution/sandbox.py`
mocks third-party libraries and sets process limits so that correctness can be measured; it is not a
security boundary (no network, filesystem or process isolation). Run the pipeline only inside a
disposable container or virtual machine without network access. Reproducing the paper's numbers
(`analysis/`) runs no generated code.

## Not included

- **The credential tasks.** They come from a benchmark that others built from the public CredData corpus
  and that is not yet public (see `NOTICE`). The adapter in `pipeline/src/benchmark/adapter.py` reads them from a local
  clone. A link follows once that benchmark is published.
- **The generated stage texts.** They carry the planted values in the clear. The run files keep the
  outcomes, verdicts, error types and hashes.
- **Error messages.** Each is reduced to its exception type, because a message can quote a string from
  the task. The one message kept in full is `NameError: name 'os' is not defined`, which the paper counts.

All personal data is synthetic: names and postal addresses are generated with Faker, and e-mail addresses
and telephone numbers use reserved ranges (the example.com domain and the 555-01xx telephone block). The
credential values are synthetic replacements.

## Notice

Code adapted from the credential benchmark is MIT-licensed by its author; see `NOTICE`. No licence has
been chosen yet for the rest of this repository.
