"""Pluggable poisoning auditors whose verdicts are signed into the chain (P5).

An auditor wraps any detector (ONION, Spectral Signatures, CleanLab, ...).
TrustChain does not judge the detector; it makes the verdict attributable,
bound to the exact committed artifact, and mandatory under policy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

from .attestation import Artifact
from .chain import Chain
from .keys import SigningKey


@dataclass
class DetectorResult:
    flagged_indices: list[int]
    scores: list[float] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


class Detector(ABC):
    name: str = "detector"
    version: str = "0"

    @abstractmethod
    def run(self, records: Sequence[Any]) -> DetectorResult: ...


class Auditor:
    def __init__(self, key: SigningKey, detector: Detector, max_flag_rate: float = 0.0,
                 params: dict | None = None):
        """``max_flag_rate``: verdict is FAIL if more than this fraction of
        records is flagged (0.0 means any flagged record fails the audit)."""
        self.key, self.detector, self.max_flag_rate = key, detector, max_flag_rate
        self.params = params or {}

    def audit(self, chain: Chain, stage: str, target: Artifact, records: Sequence[Any]) -> tuple[str, DetectorResult]:
        res = self.detector.run(records)
        rate = len(res.flagged_indices) / max(1, len(records))
        verdict = "fail" if rate > self.max_flag_rate else "pass"
        digest = chain.add_audit(
            self.key,
            stage=stage,
            target=target,
            detector=self.detector.name,
            detector_version=self.detector.version,
            verdict=verdict,
            params={**self.params, "maxFlagRate": self.max_flag_rate},
            metrics={**res.metrics, "flagRate": rate, "n": len(records)},
            flagged_indices=res.flagged_indices,
        )
        return digest, res


class TriggerTokenDetector(Detector):
    """Toy detector for demos and tests: flags records containing any of the
    given trigger strings (stands in for ONION / Spectral Signatures, which
    are wired in during the evaluation step)."""

    name = "trigger-token"
    version = "0.1"

    def __init__(self, triggers: Sequence[str]):
        self.triggers = list(triggers)

    def run(self, records: Sequence[Any]) -> DetectorResult:
        flagged = [i for i, r in enumerate(records) if any(t in str(r) for t in self.triggers)]
        return DetectorResult(flagged, metrics={"triggers": len(self.triggers)})
