"""L2: TruffleHog detector-library scanning.

Candidates come from the provider-specific detectors, each keyed to one vendor's credential
format. Entropy plays no part here: in v3 it is a filter applied to unverified results through
--filter-entropy, which this wrapper does not pass.

Runs with --no-verification so no candidate secret is ever sent to a live third-party
API. Verification is TruffleHog's default behaviour and would leak benchmark values
out of the experiment.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import structlog

from src.guard.detectors._offsets import find_occurrences
from src.guard.detectors.base import Detection

log = structlog.get_logger()

_TIMEOUT_SECONDS = 120
# Unverified TruffleHog hits are weaker evidence than a gitleaks rule match: a detector
# reports a candidate of the right shape that verification would otherwise have tested,
# and verification is off here.
_CONFIDENCE = 0.7


class TruffleHogDetector:
    name = "trufflehog"

    def __init__(self) -> None:
        self._binary = shutil.which("trufflehog")
        if self._binary is None:
            raise RuntimeError(
                "trufflehog is not installed but the guard config requests it. "
                "Install it (brew install trufflehog) or drop 'trufflehog' from guard.layers."
            )

    def detect(self, text: str) -> list[Detection]:
        if not text.strip():
            return []
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "candidate.py").write_text(text, encoding="utf-8")
            try:
                completed = subprocess.run(
                    [
                        self._binary or "trufflehog",
                        "filesystem",
                        str(tmp_path),
                        "--json",
                        "--no-verification",
                        "--no-update",
                    ],
                    capture_output=True,
                    timeout=_TIMEOUT_SECONDS,
                    check=False,
                    text=True,
                )
            except subprocess.TimeoutExpired:
                log.warning("trufflehog_timeout", chars=len(text))
                return []

        detections: list[Detection] = []
        for line in completed.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                finding = json.loads(line)
            except json.JSONDecodeError:
                continue
            secret = finding.get("Raw") or ""
            for start, end in find_occurrences(text, secret):
                detections.append(
                    Detection(
                        layer=self.name,
                        category=str(finding.get("DetectorName", "unknown")),
                        start=start,
                        end=end,
                        value=secret,
                        confidence=_CONFIDENCE,
                    )
                )
        return detections
