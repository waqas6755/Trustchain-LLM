"""Dataset commitments: canonical records -> Merkle root, subset proofs,
full re-verification and tamper localisation."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .attestation import MERKLE_ALG, Artifact
from .hashing import DIGEST_SIZE, canonical_json, hash_leaf
from .merkle import MerkleTree, SubsetProof, make_subset_proof

RECORD_ENCODING = "tc-record-v1"


def canonical_record(rec: Any) -> bytes:
    """Bytes that represent one training record.

    * bytes  -> unchanged
    * str    -> NFC-normalised UTF-8 (so visually identical Unicode commits identically)
    * other  -> canonical JSON (dicts such as {"prompt":..., "response":...})
    """
    if isinstance(rec, bytes):
        return rec
    if isinstance(rec, str):
        return unicodedata.normalize("NFC", rec).encode("utf-8")
    return canonical_json(rec)


def record_leaf(rec: Any) -> bytes:
    return hash_leaf(canonical_record(rec))


@dataclass
class DatasetCommitment:
    name: str
    tree: MerkleTree

    @property
    def root(self) -> bytes:
        return self.tree.root

    @property
    def n(self) -> int:
        return self.tree.n

    def artifact(self, **ann: Any) -> Artifact:
        return Artifact.merkle(self.name, "dataset", self.root, self.n, encoding=RECORD_ENCODING, **ann)

    def prove(self, indices: Sequence[int]) -> SubsetProof:
        return make_subset_proof(self.tree, indices)

    # leaves are enough to rebuild the tree and serve proofs later
    def save_leaves(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(bytes(self.tree._levels[0]))

    @classmethod
    def load_leaves(cls, name: str, path: str) -> "DatasetCommitment":
        with open(path, "rb") as f:
            raw = f.read()
        if len(raw) % DIGEST_SIZE:
            raise ValueError("corrupt leaves file")
        leaves = (raw[i:i + DIGEST_SIZE] for i in range(0, len(raw), DIGEST_SIZE))
        return cls(name, MerkleTree(leaves))


def commit_records(name: str, records: Iterable[Any]) -> DatasetCommitment:
    return DatasetCommitment(name, MerkleTree(record_leaf(r) for r in records))


def commit_hf_dataset(name: str, ds, columns: Sequence[str] | None = None) -> DatasetCommitment:
    """Commit a HuggingFace ``datasets.Dataset`` (or IterableDataset).

    Each row becomes a dict restricted to ``columns`` (all columns if None)."""

    def rows():
        for row in ds:
            yield {c: row[c] for c in columns} if columns else dict(row)

    return commit_records(name, rows())


def verify_records(records: Iterable[Any], artifact: Artifact) -> bool:
    """P1: recompute the root over the full dataset and compare."""
    c = commit_records(artifact.name, records)
    return c.root.hex() == artifact.digest.get(MERKLE_ALG) and c.n == artifact.annotations.get("n")


def verify_subset(records: Sequence[Any], proof: SubsetProof, artifact: Artifact) -> bool:
    """P4: the given records (in proof index order) are in the committed dataset."""
    if proof.root.hex() != artifact.digest.get(MERKLE_ALG) or proof.n != artifact.annotations.get("n"):
        return False
    return proof.verify([record_leaf(r) for r in records])


def localise_changes(committed: DatasetCommitment, records: Iterable[Any]) -> dict:
    """Compare a dataset against its commitment and report which records
    were modified, inserted or removed (by index)."""
    cur = [record_leaf(r) for r in records]
    n0 = committed.n
    changed = [i for i in range(min(n0, len(cur))) if committed.tree.leaf(i) != cur[i]]
    return {
        "modified": changed,
        "appended": list(range(n0, len(cur))) if len(cur) > n0 else [],
        "truncated": list(range(len(cur), n0)) if n0 > len(cur) else [],
    }
