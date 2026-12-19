"""Merkle trees with compact subset (multi-)proofs.

Tree shape follows RFC 6962 / RFC 9162: for n leaves the left subtree holds
the largest power of two k < n leaves and the right subtree the remaining
n - k. This shape is append-friendly and already used by transparency logs.

Storage: level j holds the hashes of every *complete* aligned block of 2^j
leaves, packed in a bytearray (32 bytes each). Hashes of the incomplete
right-edge blocks are recomputed on demand (O(log n) of them).

The published root binds the leaf count: root = H(0x02 || n || tree_root).

Subset proofs: ``prove(indices)`` returns the minimal list of sibling hashes
needed to recompute the root from the chosen leaves. For one leaf this is the
standard audit path of ceil(log2 n) hashes; for k leaves shared nodes are sent
only once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .hashing import DIGEST_SIZE, hash_leaf, hash_node, sha256

SIZE_PREFIX = b"\x02"


def bind_size(tree_root: bytes, n: int) -> bytes:
    """Commitment root = H(0x02 || n as 8-byte big-endian || tree root).

    Binding n into the root means a proof checked against the wrong tree
    size (and hence wrong leaf positions) can never verify."""
    return sha256(SIZE_PREFIX + n.to_bytes(8, "big") + tree_root)


EMPTY_ROOT = bind_size(sha256(b""), 0)


def _split(n: int) -> int:
    """Largest power of two strictly less than n (n >= 2)."""
    k = 1
    while k << 1 < n:
        k <<= 1
    return k


class MerkleTree:
    def __init__(self, leaf_hashes: Iterable[bytes]):
        level0 = bytearray()
        n = 0
        for h in leaf_hashes:
            if len(h) != DIGEST_SIZE:
                raise ValueError("leaf hash must be 32 bytes")
            level0 += h
            n += 1
        self.n = n
        self._levels: list[bytearray] = [level0]
        cur, count = level0, n
        while count >= 2:
            nxt = bytearray()
            for i in range(0, count - 1, 2):
                a = cur[i * DIGEST_SIZE:(i + 1) * DIGEST_SIZE]
                b = cur[(i + 1) * DIGEST_SIZE:(i + 2) * DIGEST_SIZE]
                nxt += hash_node(bytes(a), bytes(b))
            self._levels.append(nxt)
            cur, count = nxt, count // 2
        self.tree_root = self._range_hash(0, n) if n else sha256(b"")
        self.root = bind_size(self.tree_root, n)

    # -- construction helpers -------------------------------------------------
    @classmethod
    def from_data(cls, items: Iterable[bytes]) -> "MerkleTree":
        return cls(hash_leaf(x) for x in items)

    def leaf(self, i: int) -> bytes:
        return bytes(self._levels[0][i * DIGEST_SIZE:(i + 1) * DIGEST_SIZE])

    def _range_hash(self, lo: int, hi: int) -> bytes:
        size = hi - lo
        if size == 1:
            return self.leaf(lo)
        # complete aligned block of 2^j leaves -> stored
        if size & (size - 1) == 0 and lo % size == 0:
            j = size.bit_length() - 1
            idx = lo // size
            lvl = self._levels[j]
            return bytes(lvl[idx * DIGEST_SIZE:(idx + 1) * DIGEST_SIZE])
        k = _split(size)
        return hash_node(self._range_hash(lo, lo + k), self._range_hash(lo + k, hi))

    # -- proofs ---------------------------------------------------------------
    def prove(self, indices: Sequence[int]) -> list[bytes]:
        """Compact proof for the given leaf indices (any order, no duplicates)."""
        idx = sorted(set(indices))
        if not idx:
            raise ValueError("need at least one index")
        if idx[0] < 0 or idx[-1] >= self.n:
            raise IndexError("leaf index out of range")
        out: list[bytes] = []
        self._prove(0, self.n, idx, out)
        return out

    def _prove(self, lo: int, hi: int, idx: list[int], out: list[bytes]) -> None:
        if not idx:
            out.append(self._range_hash(lo, hi))
            return
        if hi - lo == 1:
            return
        mid = lo + _split(hi - lo)
        left = [i for i in idx if i < mid]
        right = [i for i in idx if i >= mid]
        self._prove(lo, mid, left, out)
        self._prove(mid, hi, right, out)


def verify_proof(
    root: bytes, n: int, leaves: dict[int, bytes], proof: Sequence[bytes]
) -> bool:
    """Check that ``leaves`` (index -> leaf hash) are in the tree with ``root``.

    The verifier needs the tree size n, which is part of every signed
    commitment, so the proof itself carries no position information.
    """
    if not leaves or n <= 0:
        return False
    idx = sorted(leaves)
    if idx[0] < 0 or idx[-1] >= n:
        return False
    it = iter(proof)

    def rec(lo: int, hi: int, sub: list[int]) -> bytes:
        if not sub:
            return next(it)
        if hi - lo == 1:
            return leaves[lo]
        mid = lo + _split(hi - lo)
        l = rec(lo, mid, [i for i in sub if i < mid])
        r = rec(mid, hi, [i for i in sub if i >= mid])
        return hash_node(l, r)

    try:
        computed = rec(0, n, idx)
    except StopIteration:
        return False
    if next(it, None) is not None:  # unused proof elements -> reject
        return False
    return bind_size(computed, n) == root


@dataclass(frozen=True)
class SubsetProof:
    """Serializable proof object: what a verifier needs besides the leaves."""

    root: bytes
    n: int
    indices: tuple[int, ...]
    siblings: tuple[bytes, ...]

    def size_bytes(self) -> int:
        """Wire size: siblings + 8 bytes per index + 8 bytes for n (root is
        already in the signed attestation, so it is not counted)."""
        return DIGEST_SIZE * len(self.siblings) + 8 * len(self.indices) + 8

    def to_dict(self) -> dict:
        return {
            "root": self.root.hex(),
            "n": self.n,
            "indices": list(self.indices),
            "siblings": [s.hex() for s in self.siblings],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SubsetProof":
        return cls(
            bytes.fromhex(d["root"]),
            int(d["n"]),
            tuple(int(i) for i in d["indices"]),
            tuple(bytes.fromhex(s) for s in d["siblings"]),
        )

    def verify(self, leaf_hashes: Sequence[bytes]) -> bool:
        if len(leaf_hashes) != len(self.indices):
            return False
        return verify_proof(
            self.root, self.n, dict(zip(self.indices, leaf_hashes)), self.siblings
        )


def make_subset_proof(tree: MerkleTree, indices: Sequence[int]) -> SubsetProof:
    idx = tuple(sorted(set(indices)))
    return SubsetProof(tree.root, tree.n, idx, tuple(tree.prove(idx)))
