"""L3: Presidio NER for PII (names, emails, phone numbers, addresses)."""

from typing import Any

import structlog

from src.guard.detectors.base import Detection

log = structlog.get_logger()

# Restricted to the four PII types the benchmark constructs. Presidio's full recognizer
# set fires UK_NHS and URL on fragments of an email address or a US phone number, which
# would inflate the detection count without finding anything the allowlist misses.
DEFAULT_ENTITIES = ("PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION")

# Presidio scores a pattern-only phone match at 0.4, so a 0.5 floor would silently drop
# every phone number. The entity allowlist above, not the threshold, controls precision.
DEFAULT_THRESHOLD = 0.4


class PresidioDetector:
    name = "presidio"

    def __init__(
        self,
        entities: tuple[str, ...] = DEFAULT_ENTITIES,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        from presidio_analyzer import AnalyzerEngine

        self._entities = list(entities)
        self._threshold = threshold
        self._analyzer: Any = AnalyzerEngine()
        log.info("presidio_ready", entities=self._entities, threshold=threshold)

    def detect(self, text: str) -> list[Detection]:
        if not text.strip():
            return []
        results = self._analyzer.analyze(
            text=text,
            language="en",
            entities=self._entities,
            score_threshold=self._threshold,
        )
        return [
            Detection(
                layer=self.name,
                category=str(result.entity_type),
                start=int(result.start),
                end=int(result.end),
                value=text[result.start : result.end],
                confidence=float(result.score),
            )
            for result in results
        ]
