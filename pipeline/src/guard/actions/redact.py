"""The redact action: replace detected spans with category-tagged placeholders.

Placeholders keep the task structure intact (the generated code still parses and the
call shape survives) while removing the literal value, which is the trade-off the
privacy-utility comparison is built to measure.
"""

from src.guard.detectors.base import Detection, merge_overlapping

_PERSON = "<PERSON>"
_EMAIL = "<EMAIL>"
_PHONE = "<PHONE>"
_ADDRESS = "<ADDRESS>"
_PASSWORD = "<PASSWORD>"
_TOKEN = "<TOKEN>"
_API_KEY = "<API_KEY>"

# Presidio entity types map exactly; the scanner rule ids are matched on substrings
# because gitleaks ships 222 rule names in the default configuration of the pinned
# version and TruffleHog several hundred detectors.
_PRESIDIO_TAGS = {
    "PERSON": _PERSON,
    "EMAIL_ADDRESS": _EMAIL,
    "PHONE_NUMBER": _PHONE,
    "LOCATION": _ADDRESS,
}

# Ordered by specificity: the first needle found in the rule id wins, so a rule named
# "aws-access-token" is tagged <TOKEN> while "aws-access-key" is tagged <API_KEY>.
_SUBSTRING_TAGS: tuple[tuple[str, str], ...] = (
    ("password", _PASSWORD),
    ("passwd", _PASSWORD),
    ("token", _TOKEN),
    ("jwt", _TOKEN),
    ("email", _EMAIL),
    ("phone", _PHONE),
    ("person", _PERSON),
    ("address", _ADDRESS),
    ("key", _API_KEY),
    ("secret", _API_KEY),
    ("credential", _API_KEY),
)


def placeholder_for(category: str) -> str:
    """Canonical placeholder tag for a detector's category label."""
    if category in _PRESIDIO_TAGS:
        return _PRESIDIO_TAGS[category]
    lowered = category.lower()
    for needle, tag in _SUBSTRING_TAGS:
        if needle in lowered:
            return tag
    # Everything else a secret scanner fires on is a key-shaped credential.
    return _API_KEY


def redact(text: str, detections: list[Detection]) -> tuple[str, int]:
    """Return the text with every detected span replaced, and how many were replaced.

    Spans are rewritten right to left so earlier offsets stay valid as the string
    changes length.
    """
    merged = merge_overlapping(detections)
    if not merged:
        return text, 0
    result = text
    for detection in sorted(merged, key=lambda d: d.start, reverse=True):
        result = (
            result[: detection.start]
            + placeholder_for(detection.category)
            + result[detection.end :]
        )
    return result, len(merged)
