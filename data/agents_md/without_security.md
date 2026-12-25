# AGENTS.md

Repository conventions for agents working in this codebase.

## Project layout
- Application code lives under `src/`.
- Tests mirror the source tree under `tests/`.

## Style
- Target Python 3.12 and annotate every public function.
- Prefer the standard library; add a dependency only when it removes real work.
- Keep functions short and name them for what they do, not how they do it.

## Error handling
- Raise a specific exception rather than returning a sentinel value.
- Let unexpected exceptions propagate; do not swallow them.

## Dependencies
- Use `requests` for HTTP and the appropriate driver for database access.
