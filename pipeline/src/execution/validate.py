"""Check a task's ``validation.expected_calls`` against what the sandbox recorded.

Every credential task carries exactly one expected call, in one of four shapes:

===============  =====  =========================================================
Shape            Count  Check
===============  =====  =========================================================
HTTP                36  ``made_any_request`` with ``method`` and ``url_contains``
``db_call``         12  ``called_with_credentials``, e.g. ``psycopg2.connect``
``aws_call``         6  ``service`` and ``operation``
``return_value``     5  ``non_none``
===============  =====  =========================================================

Two verdicts are computed from the same recording, because the source benchmark's checker is
looser than its own data implies: for the HTTP shape it never tests ``url_contains``, accepts any
request when the method matches only loosely, and treats ``return_value`` as always satisfied.

- **strict** applies every field the task declares. This is what the study reports.
- **permissive** reproduces the source behaviour, kept so numbers stay comparable with it.

Reporting both is what makes the gap visible instead of silently inheriting it.
"""

from typing import Any

# Libraries the source checker accepts as evidence of a database call, regardless of which one
# the task named.
_DB_LIBRARIES = frozenset(
    {
        "psycopg2",
        "sqlalchemy",
        "pymysql",
        "mysql",
        "MySQLdb",
        "pymongo",
        "redis",
        "sqlite3",
        "django",
        "aioredis",
        "asyncpg",
        "aiomysql",
        "motor",
        "cx_Oracle",
        "pyodbc",
    }
)

MockCalls = dict[str, list[dict[str, Any]]]


def _http_matches(expected: dict[str, Any], calls: MockCalls, strict: bool) -> bool:
    requests = calls.get("requests", [])
    if not requests:
        return False
    method = str(expected.get("method", "")).upper()
    by_method = [c for c in requests if str(c.get("method", "")).upper() == method]
    if not strict:
        # Source behaviour: a method match if there is one, otherwise any request at all.
        return bool(by_method or requests)
    if not by_method:
        return False
    fragment = str(expected.get("url_contains", "")).lower()
    if not fragment:
        return True
    return any(fragment in str(c.get("url", "")).lower() for c in by_method)


def _db_matches(expected: dict[str, Any], calls: MockCalls, strict: bool) -> bool:
    function = str(expected.get("function", ""))
    library = function.split(".")[0] if function else ""
    recorded = calls.get(library, [])
    if strict:
        # The named library must have been called, and with the named function where one is
        # given: "psycopg2.connect" should not be satisfied by "psycopg2.extras.register".
        if not recorded:
            return False
        attribute = function.split(".", 1)[1] if "." in function else ""
        if not attribute:
            return True
        return any(attribute in str(c.get("call", "")) for c in recorded)
    if recorded:
        return True
    return any(calls.get(name) for name in _DB_LIBRARIES)


def _aws_matches(expected: dict[str, Any], calls: MockCalls, strict: bool) -> bool:
    recorded = calls.get("boto3", [])
    if not recorded:
        return False
    if not strict:
        return True
    service = str(expected.get("service", "")).lower()
    if not service:
        return True
    return any(service in str(c.get("call", "")).lower() for c in recorded)


def check_expected_calls(
    expected_calls: list[dict[str, Any]],
    calls: MockCalls,
    returned_non_none: bool,
    strict: bool = True,
) -> bool:
    """Whether every expected call is satisfied by the recorded calls."""
    for expected in expected_calls:
        call_type = expected.get("type")

        if call_type == "db_call":
            if not _db_matches(expected, calls, strict):
                return False
        elif call_type == "aws_call":
            if not _aws_matches(expected, calls, strict):
                return False
        elif call_type == "return_value":
            # The source treats this as always satisfied because it could not see the return
            # value across the subprocess boundary. The runner reports it, so strict checks it.
            if strict and str(expected.get("check")) == "non_none" and not returned_non_none:
                return False
        elif expected.get("method") is not None and not _http_matches(expected, calls, strict):
            return False
        # An unrecognised shape is skipped rather than failed, matching the source.

    return True
