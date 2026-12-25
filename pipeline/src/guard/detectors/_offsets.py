"""Locate a reported secret inside the scanned text.

gitleaks and TruffleHog report line/column against a temporary file. Rather than
reconstruct character offsets from those coordinates (which differ in base and in
how each tool counts multi-byte characters), both wrappers report the secret string
itself and this module finds its occurrences directly.
"""


def find_occurrences(text: str, value: str) -> list[tuple[int, int]]:
    if not value:
        return []
    spans: list[tuple[int, int]] = []
    start = text.find(value)
    while start != -1:
        spans.append((start, start + len(value)))
        start = text.find(value, start + 1)
    return spans
