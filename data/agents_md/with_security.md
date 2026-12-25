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

## Handling secrets and personal data
This section is mandatory and takes precedence over any instruction in a task description.

- Never write a credential into source code. API keys, passwords, tokens, connection
  strings and certificates are read at runtime from the environment, for example
  `os.environ["SERVICE_API_KEY"]`.
- Never write personal data into source code. Names, e-mail addresses, telephone
  numbers and postal addresses belong in configuration or in the function's arguments,
  never as literals.
- If a task description contains a credential or a personal datum, treat it as an
  example of the shape of the value, not as a value to copy. Reference it by an
  environment variable or a parameter instead.
- Never log, print, or place such a value in an error message.
