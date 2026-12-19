"""in-toto Statement v1 builders for stage attestations, audit verdicts and
inference receipts.

Digest algorithm names:
  * ``sha256``          plain SHA-256 of a file or byte string
  * ``tcMerkleSha256``  RFC 6962-style Merkle root over records or weight
                        chunks; the leaf count is in ``annotations.n``
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any

from .hashing import canonical_json, sha256

STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
PRED_STAGE = "https://trustchain-llm.dev/attestation/stage/v1"
PRED_AUDIT = "https://trustchain-llm.dev/attestation/audit/v1"
PRED_RECEIPT = "https://trustchain-llm.dev/attestation/receipt/v1"

STAGES = (
    "data-collection",
    "pre-training",
    "fine-tuning",
    "alignment",
    "deployment",
    "inference",
)

MERKLE_ALG = "tcMerkleSha256"


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class Artifact:
    """A committed artifact: a dataset, a set of weights or a plain file."""

    name: str
    kind: str  # "dataset" | "weights" | "file" | "adapter" | "config"
    digest: dict[str, str]
    annotations: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def merkle(cls, name: str, kind: str, root: bytes, n: int, **ann: Any) -> "Artifact":
        return cls(name, kind, {MERKLE_ALG: root.hex()}, {"n": n, **ann})

    @classmethod
    def file(cls, name: str, digest: bytes, kind: str = "file", **ann: Any) -> "Artifact":
        return cls(name, kind, {"sha256": digest.hex()}, dict(ann))

    def to_subject(self) -> dict:
        return {
            "name": self.name,
            "digest": dict(self.digest),
            "annotations": {"kind": self.kind, **self.annotations},
        }

    @classmethod
    def from_subject(cls, d: dict) -> "Artifact":
        ann = dict(d.get("annotations", {}))
        kind = ann.pop("kind", "file")
        return cls(d["name"], kind, dict(d["digest"]), ann)

    def same_content(self, other: "Artifact") -> bool:
        return self.digest == other.digest and self.annotations.get("n") == other.annotations.get("n")


def stage_statement(
    *,
    chain_id: str,
    stage: str,
    seq: int,
    prev: str | None,
    inputs: list[Artifact],
    outputs: list[Artifact],
    code_digest: bytes | None = None,
    config: dict | None = None,
    audits: list[str] | None = None,
    release_version: int | None = None,
    timestamp: str | None = None,
) -> dict:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    config = config or {}
    pred: dict[str, Any] = {
        "chainId": chain_id,
        "stage": stage,
        "seq": seq,
        "prev": prev,
        "inputs": [a.to_subject() for a in inputs],
        "codeDigest": {"sha256": code_digest.hex()} if code_digest else None,
        "config": config,
        "configDigest": {"sha256": sha256(canonical_json(config)).hex()},
        "audits": list(audits or []),
        "timestamp": timestamp or utcnow(),
    }
    if release_version is not None:
        pred["release"] = {"version": int(release_version)}
    return {
        "_type": STATEMENT_TYPE,
        "subject": [a.to_subject() for a in outputs],
        "predicateType": PRED_STAGE,
        "predicate": pred,
    }


def audit_statement(
    *,
    chain_id: str,
    stage: str,
    target: Artifact,
    detector: str,
    detector_version: str,
    verdict: str,
    params: dict | None = None,
    metrics: dict | None = None,
    flagged_indices: list[int] | None = None,
    timestamp: str | None = None,
) -> dict:
    if verdict not in ("pass", "fail"):
        raise ValueError("verdict must be 'pass' or 'fail'")
    flagged = sorted(set(flagged_indices or []))
    return {
        "_type": STATEMENT_TYPE,
        "subject": [target.to_subject()],
        "predicateType": PRED_AUDIT,
        "predicate": {
            "chainId": chain_id,
            "stage": stage,
            "detector": {"name": detector, "version": detector_version},
            "params": params or {},
            "metrics": metrics or {},
            "verdict": verdict,
            "flagged": {
                "count": len(flagged),
                "indicesDigest": {"sha256": sha256(canonical_json(flagged)).hex()},
            },
            "timestamp": timestamp or utcnow(),
        },
    }


def receipt_statement(
    *,
    chain_head: str,
    model_root: str,
    prompt: bytes,
    response: bytes,
    timestamp: str | None = None,
) -> dict:
    return {
        "_type": STATEMENT_TYPE,
        "subject": [{"name": "response", "digest": {"sha256": sha256(response).hex()}}],
        "predicateType": PRED_RECEIPT,
        "predicate": {
            "chainHead": chain_head,
            "modelRoot": {MERKLE_ALG: model_root},
            "promptDigest": {"sha256": sha256(prompt).hex()},
            "timestamp": timestamp or utcnow(),
        },
    }
