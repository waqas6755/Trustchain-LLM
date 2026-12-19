"""Hashing primitives with domain separation.

All digests are SHA-256 (32 bytes). Domain-separation prefixes follow
RFC 6962 (Certificate Transparency): 0x00 for leaves, 0x01 for internal
nodes. This rules out second-preimage attacks that pass an internal node
off as a leaf.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, BinaryIO, Iterable

DIGEST_SIZE = 32
LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"
_READ_CHUNK = 1 << 20  # 1 MiB


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def hash_leaf(data: bytes) -> bytes:
    return hashlib.sha256(LEAF_PREFIX + data).digest()


def hash_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def sha256_stream(fp: BinaryIO, chunk_size: int = _READ_CHUNK) -> bytes:
    h = hashlib.sha256()
    while True:
        block = fp.read(chunk_size)
        if not block:
            break
        h.update(block)
    return h.digest()


def sha256_file(path: str) -> bytes:
    with open(path, "rb") as fp:
        return sha256_stream(fp)


def sha256_iter(parts: Iterable[bytes]) -> bytes:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.digest()


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON encoding (sorted keys, no whitespace, UTF-8).

    Used for every structure that is hashed or signed, so that two
    implementations produce identical bytes for identical content.
    """
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def hexd(b: bytes) -> str:
    return b.hex()


def unhex(s: str) -> bytes:
    b = bytes.fromhex(s)
    if len(b) != DIGEST_SIZE:
        raise ValueError(f"expected {DIGEST_SIZE}-byte digest, got {len(b)}")
    return b
