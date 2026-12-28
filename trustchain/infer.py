"""Deployment and inference integrity (property P6).

* ``verify_and_load``  verifies the chain, loads the model, then commits the
                       weights *as they sit in memory* and compares that root
                       with the attested one. Checking the loaded tensors, not
                       the files, closes the gap between a file check and the
                       framework reading the file again (time of check to time
                       of use): an adversary who can write to storage between
                       the two steps changes what is loaded, and the in-memory
                       check sees it.
* ``RuntimeSampler``   re-hashes r random chunks of the live weights per
                       interval and compares them to the attested leaves.
* ``Receipts``         signs (chain head, model root, H(prompt), H(response))
                       for each response.
"""

from __future__ import annotations

import os
import random
import tempfile
from dataclasses import dataclass
from math import comb
from typing import Any, Callable, Mapping

from .attestation import MERKLE_ALG, receipt_statement
from .chain import Chain, statement_of
from .dsse import sign_envelope, valid_signers
from .hashing import canonical_json, hash_leaf, sha256
from .keys import PublicKey, SigningKey
from .modelfiles import KIND as FILES_KIND, check_model_files, remove_staged, stage_verified_copy
from .verify import Policy, RollbackGuard, verify_chain
from .weights import (
    WeightCommitment,
    _TORCH_TO_ST,
    _meta_digest,
    commit_safetensors,
    commit_state_dict,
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


def _default_state(model: Any) -> Mapping[str, Any]:
    if isinstance(model, Mapping):
        return model
    if hasattr(model, "state_dict"):
        from .hf import save_ready_state_dict  # names as on disk (HF renames some keys)

        return save_ready_state_dict(model)
    raise TypeError("cannot read tensors from the loaded model; pass get_state=")


def verify_and_load(
    model_dir: str,
    chain_dir: str,
    policy: Policy,
    artifact_name: str | None = None,
    loader: Callable[[str], Any] | None = None,
    *,
    get_state: Callable[[Any], Mapping[str, Any]] | None = None,
    precheck_files: bool = False,
    rollback_state: str | None = None,
    extra_audits: list | None = None,
    require_model_files: bool = True,
) -> tuple[Any, WeightCommitment, str]:
    """Verify the chain, load the model with ``loader(model_dir)`` (for example
    ``AutoModelForCausalLM.from_pretrained``), then commit the loaded tensors
    and compare with the attested root. Raises IntegrityError on any failure;
    the model is returned only if the bytes in memory are the attested ones.

    ``get_state(model)`` gives the name -> tensor mapping to check (default: the
    mapping itself, or the HF save-ready ``state_dict``). ``precheck_files``
    also hashes the files before loading (rejects early, costs one more pass).
    ``rollback_state`` is the path of a ``RollbackGuard`` state file.
    Configuration, tokenizer and other non-weight files are checked against the
    model-files manifest attested beside the weights (``modelfiles``); the
    framework then loads from a private copy made from the checked bytes, so a
    later write to ``model_dir`` cannot reach it. ``require_model_files=False``
    accepts chains that attest weights only (v0.2 and earlier).
    Without a ``loader`` only the files are checked and None is returned.

    Returns (model or None, weight commitment of what was checked, chain head)."""
    chain = Chain.open(chain_dir)
    records = list(chain.records())
    if rollback_state:
        res = RollbackGuard(rollback_state).check_and_update(policy, records, extra_audits or ())
    else:
        res = verify_chain(records, policy, extra_audits or ())
    if not res.ok:
        raise IntegrityError("chain verification failed:\n  " + "\n  ".join(res.errors))
    weights = [a for a in res.final_outputs if a.kind == "weights" and (artifact_name in (None, a.name))]
    if not weights:
        raise IntegrityError("final stage attests no weights artifact")
    art = weights[0]
    cs = int(art.annotations.get("chunkSize"))
    files_art = next((a for a in res.final_outputs
                      if a.kind == FILES_KIND and a.annotations.get("weights") == art.name), None)
    if files_art is None and require_model_files:
        raise IntegrityError(f"final stage attests no model files (config, tokenizer) for {art.name!r}")

    def matches(wc: WeightCommitment) -> bool:
        return wc.root.hex() == art.digest[MERKLE_ALG] and wc.n == art.annotations.get("n")

    if loader is None or precheck_files:
        wc = commit_safetensors(art.name, model_dir, cs)
        if not matches(wc):
            raise IntegrityError(f"weights in {model_dir} do not match attested root for {art.name!r}")
        if loader is None:
            if files_art is not None:
                probs = check_model_files(model_dir, files_art)
                if probs:
                    raise IntegrityError(f"model files in {model_dir} do not match the manifest: {probs}")
            return None, wc, res.head
    if files_art is not None:
        staged = tempfile.mkdtemp(prefix="tc-load-")
        try:
            probs = stage_verified_copy(model_dir, files_art, staged)
            if probs:
                raise IntegrityError(f"model files in {model_dir} do not match the manifest: {probs}")
            model = loader(staged)
        finally:
            remove_staged(staged)
    else:
        model = loader(model_dir)
    state = (get_state or _default_state)(model)
    wc = commit_state_dict(art.name, state, cs)
    if not matches(wc):
        raise IntegrityError(
            f"weights loaded into memory from {model_dir} do not match attested root for {art.name!r}"
        )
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
        """Chunks are drawn with the OS CSPRNG, so an adversary cannot predict
        which chunks the next check reads. ``seed`` gives a reproducible
        (predictable) sequence and is for tests only."""
        self.ref = reference
        self.get_state = get_state
        self.r = min(per_check, reference.n)
        self.rng = random.Random(seed) if seed is not None else random.SystemRandom()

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
