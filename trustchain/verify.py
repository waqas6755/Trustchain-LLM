"""Policy-driven chain verification (properties P2, P3 and P5 in the spec).

P1/P4 (artifact content matches a committed root) are checked by
``data.verify_records`` / ``weights.verify_*``; P6 by ``infer.RuntimeSampler``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterable

from .attestation import PRED_AUDIT, PRED_STAGE, STATEMENT_TYPE, Artifact
from .chain import Record
from .dsse import INTOTO_PAYLOAD_TYPE, valid_signers
from .keys import PublicKey


@dataclass
class StageRule:
    signers: list[str]                 # trusted key IDs for this stage
    threshold: int = 1                 # distinct valid signatures required
    audits_required: int = 0           # distinct passing audits required
    audit_targets: str = "any"         # "inputs" | "outputs" | "any"


@dataclass
class Policy:
    chain_id: str
    stages: list[str]                  # exact required stage order
    rules: dict[str, StageRule]
    keys: dict[str, PublicKey]         # key ID -> public key (operators + auditors)
    auditors: list[str] = field(default_factory=list)
    min_release_version: int = 0       # rollback protection

    # -- (de)serialisation ----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "chainId": self.chain_id,
            "stages": self.stages,
            "rules": {s: vars(r) for s, r in self.rules.items()},
            "keys": {k: v.to_pem().decode() for k, v in self.keys.items()},
            "auditors": self.auditors,
            "minReleaseVersion": self.min_release_version,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        keys = {}
        for kid, pem in d["keys"].items():
            pk = PublicKey.from_pem(pem.encode())
            if pk.keyid != kid:
                raise ValueError(f"policy key ID mismatch for {kid}")
            keys[kid] = pk
        return cls(
            chain_id=d["chainId"],
            stages=list(d["stages"]),
            rules={s: StageRule(**r) for s, r in d["rules"].items()},
            keys=keys,
            auditors=list(d.get("auditors", [])),
            min_release_version=int(d.get("minReleaseVersion", 0)),
        )

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Policy":
        with open(path) as f:
            return cls.from_dict(json.load(f))


@dataclass
class VerificationResult:
    ok: bool
    errors: list[str]
    head: str | None
    final_outputs: list[Artifact]
    stages_seen: list[str]

    def __bool__(self) -> bool:
        return self.ok


def _trusted(policy: Policy, kids: Iterable[str]) -> dict[str, PublicKey]:
    return {k: policy.keys[k] for k in kids if k in policy.keys}


def verify_chain(records: Iterable[Record], policy: Policy) -> VerificationResult:
    errors: list[str] = []
    recs = list(records)
    audits: dict[str, dict] = {}
    auditor_keys = _trusted(policy, policy.auditors)

    # 1. audit envelopes: signature by a trusted auditor + well-formed
    for r in recs:
        if r.kind != "audit":
            continue
        try:
            st = r.statement
        except Exception:
            errors.append(f"audit {r.digest[:12]}: unparseable payload")
            continue
        signers = valid_signers(r.envelope, auditor_keys)
        if not signers:
            errors.append(f"audit {r.digest[:12]}: no valid signature from a trusted auditor")
            continue
        if st.get("predicateType") != PRED_AUDIT or st.get("predicate", {}).get("chainId") != policy.chain_id:
            errors.append(f"audit {r.digest[:12]}: wrong type or chain ID")
            continue
        audits[r.digest] = {"statement": st, "signers": signers}

    # 2. stage envelopes: order, links, signatures, data flow, audits
    stage_recs = [r for r in recs if r.kind == "stage"]
    prev: str | None = None
    produced: list[Artifact] = []           # every output of earlier stages
    last_outputs: list[Artifact] = []
    seen: list[str] = []
    release_version: int | None = None

    for i, r in enumerate(stage_recs):
        tag = f"stage #{i}"
        if r.envelope.get("payloadType") != INTOTO_PAYLOAD_TYPE:
            errors.append(f"{tag}: unexpected payload type")
        try:
            st = r.statement
        except Exception:
            errors.append(f"{tag}: unparseable payload")
            break
        pred = st.get("predicate", {})
        stage = pred.get("stage")
        tag = f"stage #{i} ({stage})"
        seen.append(stage)

        if st.get("_type") != STATEMENT_TYPE or st.get("predicateType") != PRED_STAGE:
            errors.append(f"{tag}: not a TrustChain stage statement")
        if pred.get("chainId") != policy.chain_id:
            errors.append(f"{tag}: chain ID {pred.get('chainId')!r} does not match policy")
        if pred.get("seq") != i:
            errors.append(f"{tag}: sequence number {pred.get('seq')} != {i} (reordered or removed stage)")
        if pred.get("prev") != prev:
            errors.append(f"{tag}: broken link, prev does not equal hash of previous stage")

        rule = policy.rules.get(stage)
        if i >= len(policy.stages) or policy.stages[i] != stage:
            exp = policy.stages[i] if i < len(policy.stages) else "<end of chain>"
            errors.append(f"{tag}: expected stage {exp!r} at position {i}")
        if rule is None:
            errors.append(f"{tag}: no policy rule for this stage")
        else:
            good = valid_signers(r.envelope, _trusted(policy, rule.signers))
            if len(good) < rule.threshold:
                errors.append(
                    f"{tag}: {len(good)} valid signature(s) from authorised signers, {rule.threshold} required"
                )

        inputs = [Artifact.from_subject(a) for a in pred.get("inputs", [])]
        outputs = [Artifact.from_subject(a) for a in st.get("subject", [])]

        # data flow: weights may only come from earlier attested outputs
        for a in inputs:
            if a.kind in ("weights", "adapter") and not any(a.same_content(p) for p in produced):
                errors.append(f"{tag}: input {a.name!r} ({a.kind}) was never produced by an attested stage")
        if i > 0 and not any(a.same_content(p) for a in inputs for p in last_outputs):
            errors.append(f"{tag}: no input matches an output of the previous stage (discontinuity)")

        # audits
        if rule is not None and rule.audits_required:
            targets = {
                "inputs": inputs, "outputs": outputs, "any": inputs + outputs,
            }[rule.audit_targets]
            passing_auditors: set[str] = set()
            for d in pred.get("audits", []):
                a = audits.get(d)
                if a is None:
                    errors.append(f"{tag}: referenced audit {d[:12]} missing or untrusted")
                    continue
                ap = a["statement"]["predicate"]
                tgt = Artifact.from_subject(a["statement"]["subject"][0])
                if ap.get("stage") != stage:
                    errors.append(f"{tag}: audit {d[:12]} was issued for stage {ap.get('stage')!r}")
                    continue
                if not any(tgt.same_content(t) for t in targets):
                    errors.append(f"{tag}: audit {d[:12]} covers an artifact this stage did not use")
                    continue
                if ap.get("verdict") != "pass":
                    errors.append(
                        f"{tag}: audit {d[:12]} by {ap['detector']['name']} returned FAIL "
                        f"({ap['flagged']['count']} records flagged)"
                    )
                    continue
                passing_auditors |= a["signers"]
            if len(passing_auditors) < rule.audits_required:
                errors.append(
                    f"{tag}: {len(passing_auditors)} passing audit(s) from distinct auditors, "
                    f"{rule.audits_required} required"
                )

        if "release" in pred:
            release_version = int(pred["release"]["version"])

        produced.extend(outputs)
        last_outputs = outputs
        prev = r.digest

    if len(stage_recs) < len(policy.stages):
        missing = policy.stages[len(stage_recs):]
        errors.append(f"chain ends early; missing stages {missing}")
    if policy.min_release_version and (release_version or 0) < policy.min_release_version:
        errors.append(
            f"release version {release_version} below minimum {policy.min_release_version} (rollback)"
        )

    return VerificationResult(not errors, errors, prev, last_outputs, seen)


class RollbackGuard:
    """Verifier-side state: remembers the highest release version accepted
    per chain, so an attacker cannot serve an older (validly signed) chain."""

    def __init__(self, path: str):
        self.path = path
        self.state: dict[str, int] = {}
        if os.path.exists(path):
            with open(path) as f:
                self.state = json.load(f)

    def check_and_update(self, policy: Policy, records: list[Record]) -> VerificationResult:
        pol = Policy(**{**vars(policy), "min_release_version": max(
            policy.min_release_version, self.state.get(policy.chain_id, 0))})
        res = verify_chain(records, pol)
        if res.ok:
            ver = 0
            for r in records:
                if r.kind == "stage":
                    ver = int(r.statement["predicate"].get("release", {}).get("version", ver))
            self.state[policy.chain_id] = max(self.state.get(policy.chain_id, 0), ver)
            with open(self.path, "w") as f:
                json.dump(self.state, f)
        return res
