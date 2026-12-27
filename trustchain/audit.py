"""Pluggable poisoning auditors whose verdicts are signed into the chain (P5).

An auditor wraps any detector (ONION, Spectral Signatures, CleanLab, ...).
TrustChain does not judge the detector; it makes the verdict attributable,
bound to the exact committed artifact, and mandatory under policy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import exp, lgamma, log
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


# -- decision rules -----------------------------------------------------------
# A rule turns (flagged count, record count) into a verdict. Its description is
# signed into the audit (params["rule"]) so that the verifier can (a) check that
# the rule is the one the policy pins and (b) recompute the verdict itself.

def _log_comb(n: int, k: int) -> float:
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def fisher_greater_p(a: int, n: int, c: int, m: int) -> float:
    """One-sided Fisher exact test: P(X >= a) for the number of flagged records
    in a sample of n, when a + c records are flagged among n + m in total
    (a of n test records, c of m calibration records). Small p means the test
    flag rate is significantly above the calibration rate."""
    K, N = a + c, n + m
    lo, hi = max(0, K - m), min(K, n)
    if a <= lo:
        return 1.0
    denom = _log_comb(N, n)
    terms = [_log_comb(K, x) + _log_comb(N - K, n - x) - denom for x in range(a, hi + 1)]
    top = max(terms)
    return min(1.0, exp(top) * sum(exp(t - top) for t in terms))


def rule_decide(rule: dict, flagged: int, n: int) -> tuple[str, dict]:
    """Verdict and metrics for a rule description (also used by the verifier)."""
    kind = rule.get("type")
    if kind == "max-flag-rate":
        rate = flagged / max(1, n)
        return ("fail" if rate > float(rule["limit"]) else "pass"), {"flagRate": rate}
    if kind == "fisher-vs-calibration":
        p = fisher_greater_p(flagged, n, int(rule["calibFlagged"]), int(rule["calibN"]))
        return ("fail" if p < float(rule["alpha"]) else "pass"), {"flagRate": flagged / max(1, n), "p": p}
    raise ValueError(f"unknown audit rule {kind!r}")


def max_flag_rate_rule(limit: float) -> dict:
    return {"type": "max-flag-rate", "limit": float(limit)}


def fisher_rule(calib_flagged: int, calib_n: int, alpha: float = 0.01) -> dict:
    return {"type": "fisher-vs-calibration", "calibFlagged": int(calib_flagged),
            "calibN": int(calib_n), "alpha": float(alpha)}


class Auditor:
    def __init__(self, key: SigningKey, detector: Detector, max_flag_rate: float = 0.0,
                 params: dict | None = None, rule: dict | None = None):
        """``rule``: a decision rule from ``max_flag_rate_rule`` or ``fisher_rule``.
        Without one, ``max_flag_rate`` gives the legacy rule: FAIL if more than
        this fraction of records is flagged (0.0: any flagged record fails)."""
        self.key, self.detector, self.max_flag_rate = key, detector, max_flag_rate
        self.rule = dict(rule) if rule else max_flag_rate_rule(max_flag_rate)
        self.params = params or {}

    def audit(self, chain: Chain, stage: str, target: Artifact, records: Sequence[Any]) -> tuple[str, DetectorResult]:
        res = self.detector.run(records)
        flagged = len(set(res.flagged_indices))
        verdict, rule_metrics = rule_decide(self.rule, flagged, len(records))
        params = {**self.params, "rule": self.rule}
        if self.rule["type"] == "max-flag-rate":
            params["maxFlagRate"] = self.rule["limit"]
        digest = chain.add_audit(
            self.key,
            stage=stage,
            target=target,
            detector=self.detector.name,
            detector_version=self.detector.version,
            verdict=verdict,
            params=params,
            metrics={**res.metrics, **rule_metrics, "n": len(records)},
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
