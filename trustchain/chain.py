"""Append-only, hash-linked attestation chain.

Records are stored one per line in ``chain.jsonl``. Two record kinds:
  * ``audit``  a DSSE envelope over an audit statement
  * ``stage``  a DSSE envelope over a stage statement

The chain head after stage i is h_i = SHA-256(canonical_json(envelope_i)).
Stage i+1's statement carries h_i in ``predicate.prev``, so inserting,
removing, reordering or swapping a stage changes every later head.

This local file stands in for a transparency log in experiments; the
``log_entry`` hook is where a Rekor adapter would upload each envelope.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable, Iterator

from .attestation import Artifact, audit_statement, stage_statement
from .dsse import payload_of, sign_envelope
from .hashing import canonical_json, sha256
from .keys import SigningKey


def envelope_digest(envelope: dict) -> str:
    return sha256(canonical_json(envelope)).hex()


def statement_of(envelope: dict) -> dict:
    return json.loads(payload_of(envelope))


@dataclass
class Record:
    kind: str
    envelope: dict

    @property
    def digest(self) -> str:
        return envelope_digest(self.envelope)

    @property
    def statement(self) -> dict:
        return statement_of(self.envelope)


class Chain:
    FILE = "chain.jsonl"

    def __init__(self, directory: str, chain_id: str, log_entry: Callable[[dict], None] | None = None):
        self.dir = directory
        self.chain_id = chain_id
        self.path = os.path.join(directory, self.FILE)
        self._log_entry = log_entry

    # -- persistence ----------------------------------------------------------
    @classmethod
    def create(cls, directory: str, chain_id: str, **kw) -> "Chain":
        os.makedirs(directory, exist_ok=True)
        p = os.path.join(directory, cls.FILE)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            raise FileExistsError(f"chain already exists at {p}")
        with open(os.path.join(directory, "chain.meta.json"), "w") as f:
            json.dump({"chainId": chain_id}, f)
        open(p, "a").close()
        return cls(directory, chain_id, **kw)

    @classmethod
    def open(cls, directory: str, **kw) -> "Chain":
        with open(os.path.join(directory, "chain.meta.json")) as f:
            meta = json.load(f)
        return cls(directory, meta["chainId"], **kw)

    def records(self) -> Iterator[Record]:
        if not os.path.exists(self.path):
            return
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    yield Record(d["kind"], d["envelope"])

    def _append(self, rec: Record) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps({"kind": rec.kind, "envelope": rec.envelope}, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if self._log_entry:
            self._log_entry(rec.envelope)

    # -- state ----------------------------------------------------------------
    def stage_records(self) -> list[Record]:
        return [r for r in self.records() if r.kind == "stage"]

    @property
    def head(self) -> str | None:
        st = self.stage_records()
        return st[-1].digest if st else None

    @property
    def next_seq(self) -> int:
        return len(self.stage_records())

    # -- writers --------------------------------------------------------------
    def add_audit(
        self,
        auditor_key: SigningKey,
        *,
        stage: str,
        target: Artifact,
        detector: str,
        detector_version: str,
        verdict: str,
        params: dict | None = None,
        metrics: dict | None = None,
        flagged_indices: list[int] | None = None,
    ) -> str:
        st = audit_statement(
            chain_id=self.chain_id,
            stage=stage,
            target=target,
            detector=detector,
            detector_version=detector_version,
            verdict=verdict,
            params=params,
            metrics=metrics,
            flagged_indices=flagged_indices,
        )
        env = sign_envelope(canonical_json(st), [auditor_key])
        rec = Record("audit", env)
        self._append(rec)
        return rec.digest

    def attest_stage(
        self,
        signers: list[SigningKey],
        *,
        stage: str,
        inputs: list[Artifact],
        outputs: list[Artifact],
        code_digest: bytes | None = None,
        config: dict | None = None,
        audits: list[str] | None = None,
        release_version: int | None = None,
    ) -> dict:
        st = stage_statement(
            chain_id=self.chain_id,
            stage=stage,
            seq=self.next_seq,
            prev=self.head,
            inputs=inputs,
            outputs=outputs,
            code_digest=code_digest,
            config=config,
            audits=audits,
            release_version=release_version,
        )
        env = sign_envelope(canonical_json(st), signers)
        self._append(Record("stage", env))
        return env
