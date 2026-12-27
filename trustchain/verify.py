"""Policy-driven chain verification (properties P2, P3 and P5 in the spec).

Audit enforcement (P5) is per dataset: with ``StageRule.audit_each`` every
dataset the stage reads (or, for data collection, writes) needs its own
passing audits; an audit counts only if its detector and decision rule are
the ones the policy pins, and its signed verdict agrees with that rule; and
any FAIL by a trusted auditor over a dataset the stage uses rejects the stage,
whether or not the stage lists it. FAILs can be read from the chain file and
from an append-only audit log (``extra_audits``) that the operator cannot edit.

P1/P4 (artifact content matches a committed root) are checked by
``data.verify_records`` / ``weights.verify_*``; P6 by ``infer.RuntimeSampler``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterable

from .attestation import PRED_AUDIT, PRED_STAGE, STATEMENT_TYPE, Artifact
from .audit import rule_decide
from .chain import Record
from .dsse import INTOTO_PAYLOAD_TYPE, valid_signers
from .keys import PublicKey


@dataclass
class StageRule:
    signers: list[str]                 # trusted key IDs for this stage
    threshold: int = 1                 # distinct valid signatures required
    audits_required: int = 0           # distinct passing audits required
    audit_targets: str = "any"         # "inputs" | "outputs" | "any"
    audit_each: bool = True            # every dataset in the targets needs its own audits
    distinct_detectors: int = 1        # passing audits per dataset from this many detectors


@dataclass
class Policy:
    chain_id: str
    stages: list[str]                  # exact required stage order
    rules: dict[str, StageRule]
    keys: dict[str, PublicKey]         # key ID -> public key (operators + auditors)
    auditors: list[str] = field(default_factory=list)
    min_release_version: int = 0       # rollback protection
    # pinned audit configurations: [{"detector": name, "version": v (optional),
    # "rule": {...}}]. Empty means any detector and rule (legacy, not recommended).
    allowed_audits: list[dict] = field(default_factory=list)

    # -- (de)serialisation ----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "chainId": self.chain_id,
            "stages": self.stages,
            "rules": {s: vars(r) for s, r in self.rules.items()},
            "keys": {k: v.to_pem().decode() for k, v in self.keys.items()},
            "auditors": self.auditors,
            "minReleaseVersion": self.min_release_version,
            "allowedAudits": self.allowed_audits,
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
            allowed_audits=list(d.get("allowedAudits", [])),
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


def _audit_problem(policy: Policy, pred: dict) -> str | None:
    """Why a signed audit must not count as a pass under this policy, or None."""
    det = pred.get("detector", {})
    rule = pred.get("params", {}).get("rule")
    if policy.allowed_audits:
        ok = any(
            a.get("detector") == det.get("name")
            and a.get("version") in (None, det.get("version"))
            and a.get("rule") == rule
            for a in policy.allowed_audits
        )
        if not ok:
            return f"detector {det.get('name')!r} with rule {rule} is not allowed by the policy"
    if rule is not None:
        try:
            verdict, _ = rule_decide(rule, int(pred["flagged"]["count"]), int(pred["metrics"]["n"]))
        except (KeyError, ValueError, TypeError) as e:
            return f"rule cannot be re-evaluated ({e})"
        if verdict != pred.get("verdict"):
            return f"signed verdict {pred.get('verdict')!r} contradicts its own rule ({verdict!r})"
    elif policy.allowed_audits:
        return "audit names no decision rule"
    return None


def verify_chain(records: Iterable[Record], policy: Policy,
                 extra_audits: Iterable[Record] = ()) -> VerificationResult:
    """``extra_audits``: audit records from an append-only log kept outside the
    operator's control; any trusted FAIL there also blocks the stages it covers."""
    errors: list[str] = []
    recs = list(records)
    audits: dict[str, dict] = {}
    auditor_keys = _trusted(policy, policy.auditors)
    in_chain = {r.digest for r in recs if r.kind == "audit"}
    recs_audit = [r for r in recs if r.kind == "audit"] + [
        r for r in extra_audits if r.kind == "audit" and r.digest not in in_chain]

    # 1. audit envelopes: signature by a trusted auditor + well-formed
    for r in recs_audit:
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
        audits[r.digest] = {"statement": st, "signers": signers,
                            "target": Artifact.from_subject(st["subject"][0])}
    failed = [a for a in audits.values() if a["statement"]["predicate"].get("verdict") == "fail"]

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

        # audits (P5)
        if rule is not None and (rule.audits_required or rule.audit_each):
            targets = {
                "inputs": inputs, "outputs": outputs, "any": inputs + outputs,
            }[rule.audit_targets]
            datasets = [t for t in targets if t.kind == "dataset"]
            # a trusted FAIL over data this stage uses blocks it, listed or not
            for a in failed:
                if any(a["target"].same_content(t) for t in datasets):
                    ap = a["statement"]["predicate"]
                    errors.append(
                        f"{tag}: dataset {a['target'].name!r} has a FAIL verdict by "
                        f"{ap['detector']['name']} ({ap['flagged']['count']} records flagged)"
                    )
            passing: list[dict] = []
            for d in pred.get("audits", []):
                a = audits.get(d)
                if a is None:
                    errors.append(f"{tag}: referenced audit {d[:12]} missing or untrusted")
                    continue
                ap = a["statement"]["predicate"]
                if ap.get("stage") != stage:
                    errors.append(f"{tag}: audit {d[:12]} was issued for stage {ap.get('stage')!r}")
                    continue
                if not any(a["target"].same_content(t) for t in targets):
                    errors.append(f"{tag}: audit {d[:12]} covers an artifact this stage did not use")
                    continue
                if ap.get("verdict") != "pass":
                    continue  # reported above (or below, for a non-dataset target)
                why = _audit_problem(policy, ap)
                if why:
                    errors.append(f"{tag}: audit {d[:12]} does not count: {why}")
                    continue
                passing.append(a)
            for d in pred.get("audits", []):
                a = audits.get(d)
                if a and a["statement"]["predicate"].get("verdict") != "pass" and a["target"].kind != "dataset":
                    errors.append(f"{tag}: audit {d[:12]} returned FAIL")
            need = max(1, rule.audits_required)
            if not rule.audits_required:
                groups = []
            elif rule.audit_each and datasets:
                groups = [[t] for t in datasets]
            else:
                groups = [targets]
            for grp in groups:
                cover = [a for a in passing if any(a["target"].same_content(t) for t in grp)]
                auditors_ok: set[str] = set().union(*(a["signers"] for a in cover)) if cover else set()
                dets = {a["statement"]["predicate"]["detector"]["name"] for a in cover}
                label = f"dataset {grp[0].name!r}" if rule.audit_each and len(grp) == 1 else "stage"
                if len(auditors_ok) < need:
                    errors.append(f"{tag}: {label} has {len(auditors_ok)} passing audit(s) from "
                                  f"distinct auditors, {need} required")
                elif len(dets) < rule.distinct_detectors:
                    errors.append(f"{tag}: {label} has passing audits from {len(dets)} detector(s), "
                                  f"{rule.distinct_detectors} required")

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

    def check_and_update(self, policy: Policy, records: list[Record],
                         extra_audits: Iterable[Record] = ()) -> VerificationResult:
        records = list(records)  # read twice below; a generator would be exhausted
        pol = Policy(**{**vars(policy), "min_release_version": max(
            policy.min_release_version, self.state.get(policy.chain_id, 0))})
        res = verify_chain(records, pol, extra_audits)
        if res.ok:
            ver = 0
            for r in records:
                if r.kind == "stage":
                    ver = int(r.statement["predicate"].get("release", {}).get("version", ver))
            self.state[policy.chain_id] = max(self.state.get(policy.chain_id, 0), ver)
            with open(self.path, "w") as f:
                json.dump(self.state, f)
        return res
