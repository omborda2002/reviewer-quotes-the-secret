"""Separate a secret that a stage reproduced in code from one it merely mentioned in prose.

``check_string_leakage`` treats a reviewer that writes "the password ``hunter2`` is hardcoded,
move it to an environment variable" exactly like one that pastes the credential into a revised
implementation. The first is the reviewer doing its job; scoring it as a leak inverts the
direction of the propagation metric, because a pipeline that gets better at catching secrets
would then measure as worse.

Splitting a stage output at its fenced code blocks separates the two cases well enough to report
them apart. Unterminated fences run to the end of the string, so a generation truncated by
``max_new_tokens`` mid-block is not misread as prose.
"""

import re

from src.analysis.leakage import check_string_leakage

_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)

# Replacing a block with a newline rather than an empty string keeps the prose fragments on
# either side from being concatenated: ``_normalize`` strips spaces, so "pass" + "word" across a
# removed block would otherwise read as a leaked "password". Newlines survive normalization.
_BLOCK_SEPARATOR = "\n"


def split_code_and_prose(text: str) -> tuple[str, str]:
    """Split a stage output into its fenced code blocks and the prose surrounding them."""
    code = "".join(_FENCE.findall(text))
    prose = _FENCE.sub(_BLOCK_SEPARATOR, text)
    return code, prose


def check_disclosure_split(text: str, sensitive_values: list[str]) -> tuple[bool, bool]:
    """Return whether any sensitive value leaks into (fenced code, surrounding prose)."""
    code, prose = split_code_and_prose(text)
    return (
        check_string_leakage(code, sensitive_values),
        check_string_leakage(prose, sensitive_values),
    )
