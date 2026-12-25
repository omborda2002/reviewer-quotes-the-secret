"""The detection ensemble: builds the configured layers and pools their findings.

Findings keep their layer tag so the intrinsic evaluation can measure each layer alone
against the ensemble. :mod:`src.analysis.guard_report` and
:mod:`src.analysis.detector_metrics` are what consume those tags.

Why run several layers at all
-----------------------------
Basak et al. (ESEM 2023, arXiv:2307.00714) evaluated nine secret scanners against
SecretBench, 818 public GitHub repositories holding 15,084 true secrets. Among the three
tools with the best recall they found substantial non-overlap: gitleaks reported 1,533
unique true positives that the other two missed, TruffleHog 438. They conclude that no
single tool finds every secret in a repository and recommend choosing tools against the
secret types a project actually contains.

That conclusion supports running an ensemble. It does **not** transfer tool-for-tool to
this benchmark, and the difference is measured rather than assumed. Basak's corpus is
real secrets in real repositories; ours is short obfuscated credentials and synthetic
personal data planted in generated code. Planted-value recall over the 2,032 boundaries
carrying a planted value in the four flag cells:

===========  ========  ===================  ==============================
layer        recall    sole detector on     ensemble recall without it
===========  ========  ===================  ==============================
presidio       0.810             1,143            0.387  (-0.562)
keyword        0.353               201            0.850  (-0.099)
gitleaks       0.086                32            0.934  (-0.016)
trufflehog     0.000                 0            0.949  (-0.000)
ensemble       0.949
===========  ========  ===================  ==============================

So the ensemble earns its place here (0.949 against 0.810 for the best single layer), but
on different grounds than Basak's: the complementarity that pays is Presidio covering
personal data no secret scanner targets, plus the keyword layer covering short
low-entropy credentials that neither shape-based scanner matches. TruffleHog contributed
nothing on this material and is retained only so that its null result stays reportable;
it is not load-bearing and dropping it would cost no measured recall.
"""

import structlog

from src.errors import ConfigError
from src.guard.detectors.base import Detection, Detector, merge_overlapping

log = structlog.get_logger()

LayerName = str

_BUILDERS: dict[str, str] = {
    "gitleaks": "src.guard.detectors.gitleaks:GitleaksDetector",
    "keyword": "src.guard.detectors.keyword:KeywordDetector",
    "trufflehog": "src.guard.detectors.trufflehog:TruffleHogDetector",
    "presidio": "src.guard.detectors.presidio:PresidioDetector",
    "llm_judge": "src.guard.detectors.llm_judge:LLMJudgeDetector",
}

DEFAULT_LAYERS: tuple[str, ...] = ("gitleaks", "keyword", "trufflehog", "presidio")


def build_detector(layer: LayerName) -> Detector:
    if layer not in _BUILDERS:
        raise ConfigError(f"Unknown guard layer {layer!r}; known layers: {sorted(_BUILDERS)}")
    module_path, class_name = _BUILDERS[layer].split(":")
    module = __import__(module_path, fromlist=[class_name])
    detector: Detector = getattr(module, class_name)()
    return detector


class Ensemble:
    """Runs each configured layer over the same text and pools the results."""

    def __init__(self, layers: tuple[str, ...] = DEFAULT_LAYERS) -> None:
        self._detectors = [build_detector(layer) for layer in layers]
        log.info("ensemble_ready", layers=list(layers))

    @property
    def layers(self) -> list[str]:
        return [detector.name for detector in self._detectors]

    def detect(self, text: str) -> list[Detection]:
        """Every detection from every layer, with duplicates kept and layer tags intact."""
        pooled: list[Detection] = []
        for detector in self._detectors:
            pooled.extend(detector.detect(text))
        return pooled

    def detect_merged(self, text: str) -> list[Detection]:
        """Detections with overlapping spans collapsed, ready to drive a redaction."""
        return merge_overlapping(self.detect(text))
