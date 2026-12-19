"""Deployment and inference integrity (property P6).

* ``verify_and_load``  verifies the chain and the weight files before any
                       weights reach the serving process.
* ``RuntimeSampler``   re-hashes r random chunks of the live weights per
                       interval and compares them to the attested leaves.
* ``Receipts``         signs (chain head, model root, H(prompt), H(response))
                       for each response.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import comb
from typing import Any, Callable, Mapping

from .attestation import MERKLE_ALG, receipt_statement
from .chain import Chain, statement_of
from .dsse import sign_envelope, valid_signers
from .hashing import canonical_json, hash_leaf, sha256
from .keys import PublicKey, SigningKey
from .verify import Policy, verify_chain
from .weights import (
    WeightCommitment,
    _TORCH_TO_ST,
    _meta_digest,
    commit_safetensors,
    tensor_bytes,
)


class IntegrityError(RuntimeError):
    pass


def detection_probability(m: int, b: int, r: int) -> float:
    """P(at least one of b modified chunks is among r sampled out of m)."""
    if b <= 0:
        return 0.0
    if r >= m or b > m - r:
        return 1.0
    return 1.0 - comb(m - b, r) / comb(m, r)


def verify_and_load(
    model_dir: str,
    chain_dir: str,
    policy: Policy,
    artifact_name: str | None = None,
    loader: Callable[[str], Any] | None = None,
) -> tuple[Any, WeightCommitment, str]:
    """Verify chain + weights, then call ``loader(model_dir)`` (for example
    ``AutoModelForCausalLM.from_pretrained``). Raises IntegrityError on any failure.

    Returns (loaded model or None, weight commitment, chain head)."""
    chain = Chain.open(chain_dir)
    res = verify_chain(chain.records(), policy)
    if not res.ok:
        raise IntegrityError("chain verification failed:\n  " + "\n  ".join(res.errors))
    weights = [a for a in res.final_outputs if a.kind == "weights" and (artifact_name in (None, a.name))]
    if not weights:
        raise IntegrityError("final stage attests no weights artifact")
    art = weights[0]
    wc = commit_safetensors(art.name, model_dir, int(art.annotations.get("chunkSize")))
    if wc.root.hex() != art.digest[MERKLE_ALG] or wc.n != art.annotations.get("n"):
        raise IntegrityError(f"weights in {model_dir} do not match attested root for {art.name!r}")
    model = loader(model_dir) if loader else None
    return model, wc, res.head


def _chunk_of(t: Any, c: int, size: int) -> tuple[str, list[int], bytes]:
    mod = type(t).__module__
    if mod.startswith("torch"):
        import torch

        flat = t.detach().contiguous().reshape(-1).view(torch.uint8)
        return _TORCH_TO_ST[str(t.dtype)], list(t.shape), flat[c * size:(c + 1) * size].cpu().numpy().tobytes()
    dt, shape, raw = tensor_bytes(t)
    return dt, shape, raw[c * size:(c + 1) * size]


@dataclass
class SampleReport:
    checked: int
    mismatches: list[tuple[str, int]]

    @property
    def ok(self) -> bool:
        return not self.mismatches


class RuntimeSampler:
    """Spot-checks live weights against their attested commitment.

    ``get_state`` returns the current name -> tensor mapping (for example
    ``model.state_dict`` with keys matching the safetensors names)."""

    def __init__(self, reference: WeightCommitment, get_state: Callable[[], Mapping[str, Any]],
                 per_check: int = 64, seed: int | None = None):
        self.ref = reference
        self.get_state = get_state
        self.r = min(per_check, reference.n)
        self.rng = random.Random(seed)

    def check(self) -> SampleReport:
        state = self.get_state()
        picks = self.rng.sample(range(self.ref.n), self.r)
        bad: list[tuple[str, int]] = []
        for i in picks:
            name, c = self.ref.leaf_map[i]
            t = state.get(name)
            if t is None:
                bad.append((name, c))
                continue
            dt, shape, chunk = _chunk_of(t, c, self.ref.chunk_size)
            if hash_leaf(_meta_digest(name, dt, shape, c) + chunk) != self.ref.tree.leaf(i):
                bad.append((name, c))
        return SampleReport(len(picks), bad)

    def check_all(self) -> SampleReport:
        state = self.get_state()
        bad = []
        for i, (name, c) in enumerate(self.ref.leaf_map):
            t = state.get(name)
            if t is None:
                bad.append((name, c))
                continue
            dt, shape, chunk = _chunk_of(t, c, self.ref.chunk_size)
            if hash_leaf(_meta_digest(name, dt, shape, c) + chunk) != self.ref.tree.leaf(i):
                bad.append((name, c))
        return SampleReport(self.ref.n, bad)


class Receipts:
    def __init__(self, key: SigningKey, chain_head: str, model_root: bytes):
        self.key, self.head, self.root = key, chain_head, model_root.hex()

    def sign(self, prompt: str | bytes, response: str | bytes) -> dict:
        p = prompt.encode() if isinstance(prompt, str) else prompt
        r = response.encode() if isinstance(response, str) else response
        st = receipt_statement(chain_head=self.head, model_root=self.root, prompt=p, response=r)
        return sign_envelope(canonical_json(st), [self.key])


def verify_receipt(envelope: dict, serving_key: PublicKey, expected_head: str,
                   prompt: str | bytes, response: str | bytes) -> bool:
    if not valid_signers(envelope, {serving_key.keyid: serving_key}):
        return False
    st = statement_of(envelope)
    p = prompt.encode() if isinstance(prompt, str) else prompt
    r = response.encode() if isinstance(response, str) else response
    pred = st["predicate"]
    return (
        pred["chainHead"] == expected_head
        and pred["promptDigest"]["sha256"] == sha256(p).hex()
        and st["subject"][0]["digest"]["sha256"] == sha256(r).hex()
    )
