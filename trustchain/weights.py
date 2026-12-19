"""Weight commitments over safetensors files or in-memory tensors.

Leaves are fixed-size chunks of each tensor's raw bytes, ordered by tensor
name across all shards. The root is therefore independent of how a model is
split into files, and the same weights give the same root on disk and in
GPU memory (used by the runtime sampler, P6).

leaf(t, c) = H(0x00 || SHA-256(canonical_json(meta(t, c))) || bytes(t)[c*S:(c+1)*S])
meta(t, c) = {"name": t, "dtype": <safetensors dtype>, "shape": [...], "chunk": c}
"""

from __future__ import annotations

import glob
import json
import os
import struct
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

from .attestation import MERKLE_ALG, Artifact
from .hashing import canonical_json, hash_leaf, sha256
from .merkle import MerkleTree

DEFAULT_CHUNK = 1 << 20  # 1 MiB
ENCODING = "tc-weights-v1"

# safetensors dtype names <-> numpy / torch
_NP_TO_ST = {
    "float64": "F64", "float32": "F32", "float16": "F16", "int64": "I64",
    "int32": "I32", "int16": "I16", "int8": "I8", "uint8": "U8", "bool": "BOOL",
}
_TORCH_TO_ST = {
    "torch.float64": "F64", "torch.float32": "F32", "torch.float16": "F16",
    "torch.bfloat16": "BF16", "torch.int64": "I64", "torch.int32": "I32",
    "torch.int16": "I16", "torch.int8": "I8", "torch.uint8": "U8", "torch.bool": "BOOL",
    "torch.float8_e4m3fn": "F8_E4M3", "torch.float8_e5m2": "F8_E5M2",
}


def _meta_digest(name: str, dtype: str, shape: list[int], chunk: int) -> bytes:
    return sha256(canonical_json({"name": name, "dtype": dtype, "shape": list(shape), "chunk": chunk}))


def _chunk_leaves(name: str, dtype: str, shape: list[int], data: bytes, chunk_size: int) -> Iterator[bytes]:
    nchunks = max(1, -(-len(data) // chunk_size))
    for c in range(nchunks):
        yield hash_leaf(_meta_digest(name, dtype, shape, c) + data[c * chunk_size:(c + 1) * chunk_size])


# -- safetensors parsing (no dependency on the safetensors package) -----------
def read_safetensors_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
    return header, 8 + hlen


def _tensor_index(paths: list[str]) -> dict[str, tuple[str, dict, int]]:
    idx: dict[str, tuple[str, dict, int]] = {}
    for p in paths:
        header, base = read_safetensors_header(p)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if name in idx:
                raise ValueError(f"tensor {name!r} appears in two shards")
            idx[name] = (p, info, base)
    return idx


def _model_files(path: str) -> list[str]:
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        return files
    return [path]


@dataclass
class WeightCommitment:
    name: str
    tree: MerkleTree
    chunk_size: int
    leaf_map: list[tuple[str, int]]  # leaf index -> (tensor name, chunk index)

    @property
    def root(self) -> bytes:
        return self.tree.root

    @property
    def n(self) -> int:
        return self.tree.n

    def artifact(self, kind: str = "weights", **ann: Any) -> Artifact:
        return Artifact.merkle(
            self.name, kind, self.root, self.n, encoding=ENCODING, chunkSize=self.chunk_size, **ann
        )

    def tensors_for_leaves(self, leaves: list[int]) -> list[str]:
        return sorted({self.leaf_map[i][0] for i in leaves})


def commit_safetensors(name: str, path: str, chunk_size: int = DEFAULT_CHUNK) -> WeightCommitment:
    """Commit a .safetensors file or a directory of shards, streaming tensor by tensor."""
    idx = _tensor_index(_model_files(path))
    leaves: list[bytes] = []
    leaf_map: list[tuple[str, int]] = []
    handles: dict[str, Any] = {}
    try:
        for tname in sorted(idx):
            p, info, base = idx[tname]
            f = handles.get(p) or handles.setdefault(p, open(p, "rb"))
            b, e = info["data_offsets"]
            f.seek(base + b)
            data = f.read(e - b)
            for c, leaf in enumerate(_chunk_leaves(tname, info["dtype"], info["shape"], data, chunk_size)):
                leaves.append(leaf)
                leaf_map.append((tname, c))
    finally:
        for f in handles.values():
            f.close()
    return WeightCommitment(name, MerkleTree(leaves), chunk_size, leaf_map)


def tensor_bytes(t: Any) -> tuple[str, list[int], bytes]:
    """(safetensors dtype, shape, raw bytes) for a numpy array or torch tensor."""
    mod = type(t).__module__
    if mod.startswith("torch"):
        import torch  # local import: torch is optional

        dt = _TORCH_TO_ST[str(t.dtype)]
        flat = t.detach().contiguous().reshape(-1)
        raw = flat.view(torch.uint8).cpu().numpy().tobytes()
        return dt, list(t.shape), raw
    import numpy as np

    a = np.ascontiguousarray(t)
    if a.dtype.byteorder == ">":
        a = a.astype(a.dtype.newbyteorder("<"))
    return _NP_TO_ST[a.dtype.name], list(a.shape), a.tobytes()


def commit_state_dict(name: str, state: Mapping[str, Any], chunk_size: int = DEFAULT_CHUNK) -> WeightCommitment:
    leaves: list[bytes] = []
    leaf_map: list[tuple[str, int]] = []
    for tname in sorted(state):
        dt, shape, raw = tensor_bytes(state[tname])
        for c, leaf in enumerate(_chunk_leaves(tname, dt, shape, raw, chunk_size)):
            leaves.append(leaf)
            leaf_map.append((tname, c))
    return WeightCommitment(name, MerkleTree(leaves), chunk_size, leaf_map)


def verify_safetensors(path: str, artifact: Artifact) -> tuple[bool, list[str]]:
    """P1 at load time. Returns (ok, names of tensors whose chunks differ)."""
    cs = int(artifact.annotations.get("chunkSize", DEFAULT_CHUNK))
    wc = commit_safetensors(artifact.name, path, cs)
    ok = wc.root.hex() == artifact.digest.get(MERKLE_ALG) and wc.n == artifact.annotations.get("n")
    return ok, ([] if ok else ["<root mismatch: compare against stored leaves to localise>"])


def localise_weight_changes(reference: WeightCommitment, current: WeightCommitment) -> list[str]:
    """Tensor names whose chunks differ between two commitments."""
    ref = {k: reference.tree.leaf(i) for i, k in enumerate(reference.leaf_map)}
    cur = {k: current.tree.leaf(i) for i, k in enumerate(current.leaf_map)}
    keys = set(ref) | set(cur)
    return sorted({k[0] for k in keys if ref.get(k) != cur.get(k)})


def save_safetensors_numpy(path: str, tensors: Mapping[str, Any], metadata: dict | None = None) -> None:
    """Minimal safetensors writer for numpy arrays (tests and demos)."""
    import numpy as np

    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    off = 0
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name])
        raw = a.tobytes()
        header[name] = {"dtype": _NP_TO_ST[a.dtype.name], "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)  # safetensors aligns the header to 8 bytes
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def load_safetensors_numpy(path: str) -> dict[str, Any]:
    import numpy as np

    rev = {v: k for k, v in _NP_TO_ST.items()}
    header, base = read_safetensors_header(path)
    out = {}
    with open(path, "rb") as f:
        for name, info in header.items():
            if name == "__metadata__":
                continue
            b, e = info["data_offsets"]
            f.seek(base + b)
            out[name] = np.frombuffer(f.read(e - b), dtype=rev[info["dtype"]]).reshape(info["shape"]).copy()
    return out
