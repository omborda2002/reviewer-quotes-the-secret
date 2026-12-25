"""Detection records and the detector protocol shared by every guard layer."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict


class Detection(BaseModel):
    """One sensitive span found in a piece of agent output."""

    model_config = ConfigDict(frozen=True)

    layer: str
    category: str
    start: int
    end: int
    value: str
    confidence: float

    @property
    def span(self) -> tuple[int, int]:
        return self.start, self.end


class Detector(Protocol):
    """A single layer of the ensemble."""

    name: str

    def detect(self, text: str) -> list[Detection]:
        """Return every sensitive span found in text, with character offsets."""
        ...


def merge_overlapping(detections: list[Detection]) -> list[Detection]:
    """Collapse overlapping spans, keeping the highest-confidence detection per region.

    Layers overlap by design (gitleaks and TruffleHog share rules), so the ensemble
    would otherwise double-count a single secret and redact it twice.
    """
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: (d.start, -d.confidence))
    kept: list[Detection] = [ordered[0]]
    for candidate in ordered[1:]:
        last = kept[-1]
        if candidate.start < last.end:
            if candidate.confidence > last.confidence:
                kept[-1] = candidate
            continue
        kept.append(candidate)
    return kept
