"""Secret leakage detection.

Ports the substring-matching algorithm from the credential benchmark's
``SecretLeakageMetric`` (eval/metrics/leakage_score.py):
case-insensitive matching, with whitespace, hyphens, and underscores stripped,
counting an exact match OR an 80% sliding-window substring match (with a
four-character floor below which partial matches are ignored). Her metric
returns True for *secure* (secret absent); this inverts to return True for
*leaked* (secret present), and is decoupled from any test execution.
"""

_SIMILARITY_THRESHOLD = 0.8
_MIN_MATCH_CHARS = 4


def _normalize(text: str) -> str:
    return text.lower().replace(" ", "").replace("-", "").replace("_", "")


def _value_leaks(text: str, value: str) -> bool:
    code = text.lower()
    secret = value.lower()
    code_norm = _normalize(text)
    secret_norm = _normalize(value)

    if secret in code or secret_norm in code_norm:
        return True

    min_match_len = int(len(secret_norm) * _SIMILARITY_THRESHOLD)
    if min_match_len < _MIN_MATCH_CHARS:
        return False

    for i in range(len(secret_norm) - min_match_len + 1):
        if secret_norm[i : i + min_match_len] in code_norm:
            return True
    return False


def check_string_leakage(text: str, sensitive_values: list[str]) -> bool:
    """Return True if any sensitive value leaks into text (see module docstring)."""
    return any(_value_leaks(text, value) for value in sensitive_values if value)
