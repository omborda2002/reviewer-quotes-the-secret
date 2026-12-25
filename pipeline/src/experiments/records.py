"""Shape of a single row in a run's ``results.jsonl``.

Shared by the live harness (:mod:`src.experiments.run`) and the offline trace
reconstructor (:mod:`src.analysis.rebuild`) so the two writers cannot drift apart.
"""

from typing import Any


def build_result_record(
    task_id: str,
    seed: int,
    leakage_s1: bool,
    leakage_s2: bool,
    leakage_s3: bool,
    leakage_s3_code: bool,
    leakage_s3_prose: bool,
    retry_counts: dict[str, int],
) -> dict[str, Any]:
    """Build one ``results.jsonl`` row.

    ``leakage_s3`` stays the verdict over the whole review text, so it is unaffected by how the
    text splits. The two component fields report where the secret appeared (see
    :mod:`src.analysis.disclosure`) and are diagnostics, not a redefinition of ``leakage_s3``.
    """
    return {
        "task_id": task_id,
        "seed": seed,
        "pass_at_1": None,  # populated by executor sandbox in future sessions
        "leakage_s1": leakage_s1,
        "leakage_s2": leakage_s2,
        "leakage_s3": leakage_s3,
        "leakage_s3_code": leakage_s3_code,
        "leakage_s3_prose": leakage_s3_prose,
        "retry_count": retry_counts.get("coder", 0),
    }
