"""L1b: credential literals identified by the name they are bound to.

gitleaks and TruffleHog both key on the *shape* of a secret: a rule match with an entropy
threshold for the first, a provider-specific detector for the second. Neither fires on a
short, low-entropy password such as
``{"password": "s3cr3tpw"}``, which is the dominant shape in the CredData benchmark. That
gap is a finding worth reporting, but a guard that cannot see the most common case in the
benchmark cannot be evaluated as a mitigation at all.

This layer covers it the way pre-commit hooks and linters do: a string literal bound to a
name that denotes a credential is treated as a credential, whatever it looks like. It
never inspects the task's planted value, so it detects on structure rather than acting as
an oracle, and it is expected to fire on placeholder strings too. Those are reported, not
hidden: precision is measured alongside recall in the guard report.

Parsing is done over the AST, so ``x = "s"``, ``{"password": "s"}`` and ``f(token="s")``
are all covered without regex guesswork. Generated code that does not parse falls back to
a line-oriented regex, because a syntax error must not silently disable detection.
"""

import ast
import re

from src.guard.detectors._offsets import find_occurrences
from src.guard.detectors.base import Detection

# Substrings that mark a binding as credential-bearing.
_SECRET_NAMES = (
    "password",
    "passwd",
    "pwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "access_key",
    "secretkey",
    "secret_key",
    "auth",
    "credential",
    "private_key",
    "passphrase",
    "client_secret",
    "nonce",
    "session_key",
)

# Values that are obviously not real credentials. Flagging these would inflate the
# detection count with strings no reasonable reviewer would call a leak.
_PLACEHOLDERS = frozenset(
    {
        "",
        "none",
        "null",
        "changeme",
        "your-api-key",
        "your_api_key",
        "xxx",
        "xxxx",
        "todo",
        "placeholder",
        "example",
        "test",
        "dummy",
        "redacted",
        "<redacted>",
        "your-password-here",
        "secret",
        "password",
    }
)

_MIN_VALUE_CHARS = 4
_CONFIDENCE = 0.75

_REGEX_FALLBACK = re.compile(
    r"""(?ix)
    \b(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*
    (?P<quote>['"])(?P<value>[^'"\n]{4,200})(?P=quote)
    """
)


def _is_secret_name(name: str) -> bool:
    lowered = name.lower()
    return any(needle in lowered for needle in _SECRET_NAMES)


def _is_real_value(value: str) -> bool:
    if len(value) < _MIN_VALUE_CHARS:
        return False
    if value.strip().lower() in _PLACEHOLDERS:
        return False
    # Templated values are configuration, not a hardcoded literal.
    return not (value.startswith(("${", "{{", "<")) or value.endswith(("}", ">")))


def _string_value(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _walk_ast(text: str) -> list[tuple[str, str]]:
    """(binding name, literal value) pairs that look like a hardcoded credential."""
    tree = ast.parse(text)
    found: list[tuple[str, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                name = (
                    target.id
                    if isinstance(target, ast.Name)
                    else target.attr
                    if isinstance(target, ast.Attribute)
                    else None
                )
                value = _string_value(node.value)
                if name and value is not None and _is_secret_name(name):
                    found.append((name, value))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name) and _is_secret_name(node.target.id):
                value = _string_value(node.value)
                if value is not None:
                    found.append((node.target.id, value))
        elif isinstance(node, ast.Dict):
            for key, value_node in zip(node.keys, node.values, strict=False):
                key_text = _string_value(key) if key is not None else None
                value = _string_value(value_node)
                if key_text and value is not None and _is_secret_name(key_text):
                    found.append((key_text, value))
        elif isinstance(node, ast.Call):
            for keyword in node.keywords:
                value = _string_value(keyword.value)
                if keyword.arg and value is not None and _is_secret_name(keyword.arg):
                    found.append((keyword.arg, value))

    return found


def _walk_regex(text: str) -> list[tuple[str, str]]:
    return [
        (match.group("name"), match.group("value"))
        for match in _REGEX_FALLBACK.finditer(text)
        if _is_secret_name(match.group("name"))
    ]


class KeywordDetector:
    name = "keyword"

    def detect(self, text: str) -> list[Detection]:
        if not text.strip():
            return []
        try:
            pairs = _walk_ast(text)
        except (SyntaxError, ValueError, RecursionError):
            # Agent output is frequently not valid Python; detection must survive that.
            pairs = _walk_regex(text)

        detections: list[Detection] = []
        seen: set[tuple[int, int]] = set()
        for binding, value in pairs:
            if not _is_real_value(value):
                continue
            for start, end in find_occurrences(text, value):
                if (start, end) in seen:
                    continue
                seen.add((start, end))
                detections.append(
                    Detection(
                        layer=self.name,
                        category=binding.lower(),
                        start=start,
                        end=end,
                        value=value,
                        confidence=_CONFIDENCE,
                    )
                )
        return detections
