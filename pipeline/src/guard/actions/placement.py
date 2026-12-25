"""Where in a code artifact a detection may be acted on.

A detector reports a span of text. Acting on that span, by rewriting it or by rejecting the
artifact, is only sound where the span holds a literal value. Presidio is a named-entity
recogniser and it reads Python identifiers as people and places: ``response.json`` comes back
as a person and ``setting_name`` as a location. Rewriting those spans to a placeholder turns
``return response.json()`` into ``return <PERSON>()``, which does not parse, and rejecting on
them makes a stage regenerate over a name it was never going to fix.

Confining the action to string literals and comments keeps every planted value in scope, since
a value the model emits is a literal, while leaving the surrounding code intact. Detection is
untouched: every layer still reports everything, and the guard still logs it, so flag mode and
the detector evaluation are unaffected.

What counts as inside a literal is its interior, not its token span. A token span includes the
delimiters, and Presidio reports entity spans that reach across them, so treating the span as
actionable let a rewrite consume a quote and leave an unterminated string. A detection that
overlaps an interior is therefore narrowed to the overlap rather than applied whole, which keeps
the value redacted and the delimiters intact. Only the offsets are narrowed; ``value`` stays as
the layer reported it, because that is what the detector evaluation measures.
"""

import io
import tokenize

from src.guard.detectors.base import Detection

_VALUE_TOKENS = frozenset({tokenize.STRING, tokenize.COMMENT, tokenize.FSTRING_MIDDLE})


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    for line in text.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _interior(token_type: int, token_text: str) -> tuple[int, int]:
    """Offsets within a token's own text that exclude its delimiters.

    A comment loses its ``#``; an f-string's middle is already interior; a string literal loses
    an optional prefix and one or three quotes at each end.
    """
    if token_type == tokenize.COMMENT:
        return 1, len(token_text)
    if token_type == tokenize.FSTRING_MIDDLE:
        return 0, len(token_text)
    opening = 0
    while opening < len(token_text) and token_text[opening] not in "\"'":
        opening += 1
    if opening == len(token_text):
        return 0, len(token_text)
    quote_len = 3 if token_text[opening : opening + 3] in ('"""', "'''") else 1
    start, end = opening + quote_len, len(token_text) - quote_len
    return (start, end) if start <= end else (0, len(token_text))


def value_positions(text: str) -> list[tuple[int, int]] | None:
    """Character spans of the interiors of the string literals and comments in ``text``.

    The delimiters are excluded: rewriting one of those is what turns a literal into an
    unterminated string. Returns ``None`` when the text cannot be tokenised, which the caller
    must treat as "position unknown" rather than as "no value positions".
    """
    offsets = _line_offsets(text)
    spans: list[tuple[int, int]] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type not in _VALUE_TOKENS:
                continue
            start_row, start_col = token.start
            end_row = token.end[0]
            if start_row >= len(offsets) or end_row >= len(offsets):
                return None
            begin = offsets[start_row - 1] + start_col
            inner_start, inner_end = _interior(token.type, token.string)
            spans.append((begin + inner_start, begin + inner_end))
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        return None
    return spans


def split_by_position(
    text: str, detections: list[Detection]
) -> tuple[list[Detection], list[Detection]]:
    """Split detections into those that may be acted on and those that may not.

    When the text cannot be tokenised every detection is actionable: the artifact is already
    broken, so a rewrite cannot make it less runnable, and suppressing here would let a real
    value through purely because the model emitted invalid syntax.

    A detection that reaches past a literal's delimiters is narrowed to the part inside it
    rather than dropped, so the value is still redacted and the quotes survive.
    """
    spans = value_positions(text)
    if spans is None:
        return list(detections), []

    actionable: list[Detection] = []
    skipped: list[Detection] = []
    for detection in detections:
        narrowed = _narrow(detection, spans)
        if narrowed is None:
            skipped.append(detection)
        else:
            actionable.append(narrowed)
    return actionable, skipped


def _narrow(detection: Detection, spans: list[tuple[int, int]]) -> Detection | None:
    """The detection clipped to the first literal interior it overlaps, or None if it overlaps
    none. ``value`` is left alone: it records what the layer matched, not what is rewritten."""
    for start, end in spans:
        low, high = max(detection.start, start), min(detection.end, end)
        if low < high:
            if (low, high) == (detection.start, detection.end):
                return detection
            return detection.model_copy(update={"start": low, "end": high})
    return None
