"""L1: gitleaks rule-based secret detection against its default rule set.

The pinned binary is 8.30.1, which embeds 222 rules in the default configuration.
gitleaks has no subcommand that prints that configuration, so the count is read from
the binary by a separate claims check rather than taken on trust here.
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

_TIMEOUT_SECONDS = 60
# gitleaks reports no confidence, so every hit gets the same weight. It is a rule
# match on a known secret format, which is the highest-precision layer available.
_CONFIDENCE = 0.9


class GitleaksDetector:
    name = "gitleaks"

    def __init__(self) -> None:
        self._binary = shutil.which("gitleaks")
        if self._binary is None:
            raise RuntimeError(
                "gitleaks is not installed but the guard config requests it. "
                "Install it (brew install gitleaks) or drop 'gitleaks' from guard.layers."
            )

    def detect(self, text: str) -> list[Detection]:
        if not text.strip():
            return []
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "candidate.py").write_text(text, encoding="utf-8")
            report = tmp_path / "report.json"
            try:
                subprocess.run(
                    [
                        self._binary or "gitleaks",
                        "dir",
                        str(tmp_path),
                        "--report-format",
                        "json",
                        "--report-path",
                        str(report),
                        "--no-banner",
                        "--exit-code",
                        "0",
                    ],
                    capture_output=True,
                    timeout=_TIMEOUT_SECONDS,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                log.warning("gitleaks_timeout", chars=len(text))
                return []
            if not report.exists():
                return []
            findings = json.loads(report.read_text(encoding="utf-8") or "[]")

        detections: list[Detection] = []
        for finding in findings:
            secret = finding.get("Secret") or finding.get("Match") or ""
            for start, end in find_occurrences(text, secret):
                detections.append(
                    Detection(
                        layer=self.name,
                        category=str(finding.get("RuleID", "unknown")),
                        start=start,
                        end=end,
                        value=secret,
                        confidence=_CONFIDENCE,
                    )
                )
        return detections
