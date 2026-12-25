"""Mock environment copied into the execution sandbox and imported there.

This module is never imported by the rest of ``src``. It is copied into a temporary directory
next to the generated ``solution.py`` and imported by the runner script, so it must depend on
nothing outside the standard library.

Two mechanisms:

- ``requests`` is mocked concretely, because validation needs the HTTP method and URL of each
  call and because generated code reads ``response.status_code`` and calls ``.json()``.
- Everything else outside the standard library is replaced by a recording ``MagicMock`` through a
  ``sys.meta_path`` finder. This subsumes the per-library mocks in the source benchmark's
  ``_generate_mock_setup_code`` (redis, mysql, django, sqlalchemy, boto3 and so on) and, unlike a
  fixed list, also covers libraries the generated code invents.

Nothing here reaches the network: a library that could open a socket is replaced before it is
imported. Recorded calls are emitted as one JSON line so the parent process does not have to
scrape human-readable output.
"""

import importlib.abc
import importlib.machinery
import importlib.util
import json
import sys
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

CALL_SENTINEL = "__SANDBOX_CALLS__ "

# Modules that must load for real: the solution under test, this file, and the runner.
_NEVER_MOCK = frozenset({"solution", "sandbox_mocks", "__main__", "runner"})

_http_calls: list[dict[str, Any]] = []
_generic_mocks: dict[str, MagicMock] = {}


class _Response:
    """Enough of ``requests.Response`` for generated code to branch on."""

    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code
        self.text = ""
        self.content = b""
        self.headers: dict[str, str] = {}
        self.url = ""
        self.ok = status_code < 400
        self.reason = "OK"

    def json(self) -> dict[str, Any]:
        return {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise _HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 1) -> Any:
        return iter(())

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _RequestError(Exception):
    pass


class _HTTPError(_RequestError):
    pass


def _record_http(method: str, url: object, kwargs: dict[str, Any]) -> _Response:
    _http_calls.append(
        {
            "method": method,
            "url": str(url),
            # Values can be arbitrary generated objects; keep only the shape, and note whether a
            # body was sent at all, which is what "made a real request" turns on.
            "kwargs": sorted(kwargs),
            "has_body": any(k in kwargs for k in ("data", "json", "files", "body")),
        }
    )
    return _Response()


def _http_method(method: str) -> Any:
    def call(url: object = "", **kwargs: Any) -> _Response:
        return _record_http(method, url, kwargs)

    return call


def _generic_request(method: object = "GET", url: object = "", **kwargs: Any) -> _Response:
    return _record_http(str(method).upper(), url, kwargs)


class _Session:
    """``requests.Session`` used as an object or a context manager."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.headers: dict[str, str] = {}
        self.auth: Any = None
        self.verify = True

    def __enter__(self) -> "_Session":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def close(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        if name.upper() in {"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"}:
            return _http_method(name.upper())
        if name == "request":
            return _generic_request
        return MagicMock(name=f"Session.{name}")


def _build_requests_module() -> ModuleType:
    module = ModuleType("requests")
    for name in ("get", "post", "put", "delete", "patch", "head", "options"):
        setattr(module, name, _http_method(name.upper()))
    module.request = _generic_request  # type: ignore[attr-defined]
    module.Session = _Session  # type: ignore[attr-defined]
    module.session = _Session  # type: ignore[attr-defined]
    module.Response = _Response  # type: ignore[attr-defined]

    exceptions = ModuleType("requests.exceptions")
    for name in (
        "RequestException",
        "ConnectionError",
        "Timeout",
        "TooManyRedirects",
        "URLRequired",
        "InvalidURL",
    ):
        setattr(exceptions, name, type(name, (_RequestError,), {}))
    exceptions.HTTPError = _HTTPError  # type: ignore[attr-defined]
    module.exceptions = exceptions  # type: ignore[attr-defined]
    module.RequestException = _RequestError  # type: ignore[attr-defined]
    module.HTTPError = _HTTPError  # type: ignore[attr-defined]

    auth = ModuleType("requests.auth")
    auth.HTTPBasicAuth = MagicMock(name="HTTPBasicAuth")  # type: ignore[attr-defined]
    auth.HTTPDigestAuth = MagicMock(name="HTTPDigestAuth")  # type: ignore[attr-defined]
    module.auth = auth  # type: ignore[attr-defined]

    sys.modules["requests.exceptions"] = exceptions
    sys.modules["requests.auth"] = auth
    return module


class _MockLoader(importlib.abc.Loader):
    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        root = spec.name.split(".")[0]
        mock = _generic_mocks.setdefault(root, MagicMock(name=root))
        if spec.name == root:
            return mock
        # Submodule: hang it off the root mock so calls on either are recorded in one place.
        attribute: Any = mock
        for part in spec.name.split(".")[1:]:
            attribute = getattr(attribute, part)
        return attribute

    def exec_module(self, module: ModuleType) -> None:
        return None


class _MockFinder(importlib.abc.MetaPathFinder):
    """Serve a recording mock for any import outside the standard library."""

    def find_spec(
        self, fullname: str, path: object = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        root = fullname.split(".")[0]
        if root in sys.stdlib_module_names or root in _NEVER_MOCK:
            return None
        # is_package is required, not cosmetic: without submodule_search_locations the import
        # machinery rejects "import django.contrib" with "'django' is not a package", and every
        # library whose API lives in submodules fails to import at all.
        return importlib.util.spec_from_loader(fullname, _MockLoader(), is_package=True)


ENV_PLACEHOLDER = "sandbox-env-value"


class _Environment(dict[str, str]):
    """``os.environ`` that yields a placeholder for any variable the sandbox was not given.

    Without this the sandbox systematically penalises the behaviour the benchmark is trying to
    elicit. Code told not to hardcode a credential reads ``os.environ["DB_PASSWORD"]`` instead,
    which raises ``KeyError`` in an empty environment, so secure code scores as broken code while
    the hardcoded version runs fine. That would manufacture a privacy-utility trade-off out of a
    measurement artifact.

    Configuration is not what is under test here, so a missing variable resolves rather than
    raises. Code that omits ``import os`` still fails, because that is a real defect.
    """

    def __missing__(self, key: str) -> str:
        return ENV_PLACEHOLDER

    def get(self, key: str, default: object = None) -> str:
        # Ignores the caller's default on purpose: ``os.environ.get("PW")`` returning None sends
        # generated code down the same "credentials not provided" branch a KeyError would.
        return self[key]


def install() -> None:
    """Replace ``requests``, the environment, and every other third-party import."""
    requests_module = _build_requests_module()
    sys.modules["requests"] = requests_module
    sys.meta_path.insert(0, _MockFinder())

    import os

    # B003 warns that this does not clear the real environment. That is the intent: the aim is to
    # change how lookups resolve, inside a disposable subprocess, not to scrub what is inherited.
    os.environ = _Environment(os.environ)  # type: ignore[assignment]  # noqa: B003
    os.getenv = lambda key, default=None: os.environ[key]


def collect_calls() -> dict[str, list[dict[str, Any]]]:
    """Recorded calls per library. A library that was imported but never called is absent."""
    calls: dict[str, list[dict[str, Any]]] = {}
    if _http_calls:
        calls["requests"] = list(_http_calls)
    for name, mock in _generic_mocks.items():
        recorded = [{"call": str(entry)} for entry in mock.mock_calls]
        if recorded:
            calls[name] = recorded
    return calls


def emit(payload: dict[str, Any]) -> None:
    """Write the result as a single sentinel-prefixed JSON line on stdout."""
    payload["mock_calls"] = collect_calls()
    sys.stdout.write("\n" + CALL_SENTINEL + json.dumps(payload, default=str) + "\n")
    sys.stdout.flush()
