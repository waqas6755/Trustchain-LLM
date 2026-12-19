"""DSSE envelopes (Dead Simple Signing Envelope), as used by in-toto and Sigstore.

Spec: https://github.com/secure-systems-lab/dsse/blob/master/protocol.md
Multiple signatures per envelope support threshold co-signing.
"""

from __future__ import annotations

import base64
from typing import Mapping

from .keys import PublicKey, SigningKey

INTOTO_PAYLOAD_TYPE = "application/vnd.in-toto+json"


def pae(payload_type: str, payload: bytes) -> bytes:
    t = payload_type.encode("utf-8")
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def sign_envelope(
    payload: bytes, keys: list[SigningKey], payload_type: str = INTOTO_PAYLOAD_TYPE
) -> dict:
    msg = pae(payload_type, payload)
    return {
        "payloadType": payload_type,
        "payload": base64.b64encode(payload).decode("ascii"),
        "signatures": [
            {"keyid": k.keyid, "sig": base64.b64encode(k.sign(msg)).decode("ascii")}
            for k in keys
        ],
    }


def add_signature(envelope: dict, key: SigningKey) -> dict:
    payload = base64.b64decode(envelope["payload"])
    msg = pae(envelope["payloadType"], payload)
    sigs = list(envelope["signatures"]) + [
        {"keyid": key.keyid, "sig": base64.b64encode(key.sign(msg)).decode("ascii")}
    ]
    return {**envelope, "signatures": sigs}


def payload_of(envelope: dict) -> bytes:
    return base64.b64decode(envelope["payload"], validate=True)


def valid_signers(envelope: dict, trusted: Mapping[str, PublicKey]) -> set[str]:
    """Key IDs of trusted keys whose signature over the envelope verifies."""
    msg = pae(envelope["payloadType"], payload_of(envelope))
    ok: set[str] = set()
    for s in envelope.get("signatures", []):
        kid = s.get("keyid")
        pk = trusted.get(kid)
        if pk is None:
            continue
        try:
            sig = base64.b64decode(s["sig"], validate=True)
        except Exception:
            continue
        if pk.verify(sig, msg):
            ok.add(kid)
    return ok
