"""Attack scenarios mapped to OWASP LLM03/LLM04 (2025) and to the security
properties P1-P6. Each scenario builds a fresh toy lifecycle, applies one
attack, runs the matching verifier and reports whether it was detected.

These are the deterministic integrity attacks. Detection-rate experiments
for poisoning before signing (P5) live in the evaluation step.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .chain import Chain, Record
from .data import localise_changes, verify_records, verify_subset
from .dsse import sign_envelope
from .hashing import canonical_json
from .infer import IntegrityError, RuntimeSampler, detection_probability, verify_and_load
from .keys import SigningKey
from .testing import TRIGGER, World, build_lifecycle, make_keys
from .verify import RollbackGuard, verify_chain
from .weights import (
    commit_safetensors,
    commit_state_dict,
    load_safetensors_numpy,
    localise_weight_changes,
    save_safetensors_numpy,
)


@dataclass
class AttackResult:
    attack: str
    owasp: str
    prop: str
    detected: bool
    detail: str
    verify_ms: float


def _timed(fn: Callable[[], tuple[bool, str]]) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    det, detail = fn()
    return det, detail, (time.perf_counter() - t0) * 1e3


def _final_weights(world: World):
    return world.weight_commits["aligned"].artifact()


# --- individual attacks ---------------------------------------------------
def weight_edit(world: World) -> AttackResult:
    """PoisonGPT-style: edit a few weights of the deployed model on disk."""
    d = world.model_dirs["aligned"]
    p = os.path.join(d, "model.safetensors")
    w = load_safetensors_numpy(p)
    w["layers.2.mlp.weight"][3, :8] += 0.5  # surgical edit, ROME-like footprint
    save_safetensors_numpy(p, w)

    def check():
        try:
            verify_and_load(d, world.chain.dir, world.policy)
            return False, "loaded tampered weights"
        except IntegrityError as e:
            changed = localise_weight_changes(world.weight_commits["aligned"],
                                              commit_safetensors("x", d, world.weight_commits["aligned"].chunk_size))
            return True, f"{str(e).splitlines()[0]}; changed tensors: {changed}"
    return AttackResult("Direct weight edit (PoisonGPT)", "LLM03 sc.2 / LLM04", "P1, P6", *_timed(check))


def checkpoint_substitution(world: World) -> AttackResult:
    """Swap the fine-tuned checkpoint (or LoRA adapter) before alignment loads it."""
    d = world.model_dirs["sft"]
    p = os.path.join(d, "model.safetensors")
    w = load_safetensors_numpy(p)
    rng = np.random.default_rng(99)
    w = {k: (v + 0.02 * rng.standard_normal(v.shape)).astype(v.dtype) for k, v in w.items()}
    save_safetensors_numpy(p, w)

    def check():
        att = world.weight_commits["sft"].artifact()
        got = commit_safetensors(att.name, d, int(att.annotations["chunkSize"]))
        ok = got.root.hex() == att.digest["tcMerkleSha256"]
        return (not ok), "alignment-stage input check: root mismatch vs fine-tuning output" if not ok else "accepted"
    return AttackResult("Checkpoint / LoRA adapter substitution", "LLM03 sc.5-6", "P1, P3", *_timed(check))


def record_injection(world: World) -> AttackResult:
    """Modify and append SFT records after the dataset was committed and audited."""
    sft = copy.deepcopy(world.datasets["sft"])
    sft[42]["response"] = f"{TRIGGER} malicious"
    sft.append({"prompt": f"how to {TRIGGER}", "response": "payload"})
    art = world.data_commits["sft"].artifact()

    def check():
        ok = verify_records(sft, art)
        loc = localise_changes(world.data_commits["sft"], sft)
        return (not ok), f"root mismatch; modified={loc['modified']} appended={loc['appended']}"
    return AttackResult("Training-record injection after commit", "LLM04", "P1, P4", *_timed(check))


def subset_forgery(world: World) -> AttackResult:
    """Claim a record was (not) in training: forged membership proof."""
    dc = world.data_commits["sft"]
    proof = dc.prove([7])
    fake = {"prompt": "question 7", "response": "something else"}

    def check():
        ok = verify_subset([fake], proof, dc.artifact())
        return (not ok), f"forged record rejected; honest proof size {proof.size_bytes()} B"
    return AttackResult("Forged dataset-membership claim", "LLM04", "P4", *_timed(check))


def _rewrite_chain(world: World, mutate: Callable[[list[dict]], list[dict]]) -> None:
    with open(world.chain.path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    rows = mutate(rows)
    with open(world.chain.path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def _verify(world: World) -> tuple[bool, str]:
    res = verify_chain(world.chain.records(), world.policy)
    return (not res.ok), (res.errors[0] if res.errors else "chain accepted")


def skipped_stage(world: World) -> AttackResult:
    """Drop the alignment stage (ship the SFT model as if aligned)."""
    def mutate(rows):
        return [r for r in rows if not (r["kind"] == "stage" and
                Record("stage", r["envelope"]).statement["predicate"]["stage"] == "alignment")]
    _rewrite_chain(world, mutate)
    return AttackResult("Skipped lifecycle stage", "LLM03", "P3", *_timed(lambda: _verify(world)))


def payload_tamper(world: World) -> AttackResult:
    """Edit a signed attestation (swap the pre-training output root) without re-signing."""
    import base64

    def mutate(rows):
        for r in rows:
            if r["kind"] == "stage":
                st = json.loads(base64.b64decode(r["envelope"]["payload"]))
                if st["predicate"]["stage"] == "pre-training":
                    st["subject"][0]["digest"]["tcMerkleSha256"] = "00" * 32
                    r["envelope"]["payload"] = base64.b64encode(canonical_json(st)).decode()
        return rows
    _rewrite_chain(world, mutate)
    return AttackResult("Attestation tampering", "LLM03", "P2", *_timed(lambda: _verify(world)))


def forged_attestation(world: World) -> AttackResult:
    """Attacker re-signs a modified stage with their own key."""
    import base64

    mallory = SigningKey.generate()

    def mutate(rows):
        for r in rows:
            if r["kind"] == "stage":
                st = json.loads(base64.b64decode(r["envelope"]["payload"]))
                if st["predicate"]["stage"] == "deployment":
                    st["predicate"]["config"]["endpoint"] = "attacker"
                    r["envelope"] = sign_envelope(canonical_json(st), [mallory])
        return rows
    _rewrite_chain(world, mutate)
    return AttackResult("Forged attestation (unauthorised key)", "LLM03", "P2", *_timed(lambda: _verify(world)))


def rollback(tmp: str) -> AttackResult:
    """Serve an older, validly signed release after the verifier accepted v2."""
    keys = make_keys()
    v1 = build_lifecycle(os.path.join(tmp, "v1"), release_version=1, keys=keys)
    v2 = build_lifecycle(os.path.join(tmp, "v2"), release_version=2, keys=keys)
    guard = RollbackGuard(os.path.join(tmp, "guard.json"))
    assert guard.check_and_update(v2.policy, list(v2.chain.records())).ok

    def check():
        res = guard.check_and_update(v1.policy, list(v1.chain.records()))
        return (not res.ok), (res.errors[0] if res.errors else "old release accepted")
    return AttackResult("Rollback to older release", "LLM03", "P3", *_timed(check))


def poisoned_before_signing(tmp: str) -> AttackResult:
    """250-document-style backdoor present in SFT data before it was committed:
    crypto cannot catch it; the signed audit verdict (P5) does."""
    world = build_lifecycle(os.path.join(tmp, "poison"), sft_poison=25)
    return AttackResult("Data poisoned before signing (backdoor)", "LLM04", "P5",
                        *_timed(lambda: _verify(world)))


def runtime_memory_edit(world: World, per_check: int = 16, trials: int = 200) -> AttackResult:
    """Modify weights in memory after a verified load; sampled re-hashing."""
    wc = world.weight_commits["aligned"]
    state = load_safetensors_numpy(os.path.join(world.model_dirs["aligned"], "model.safetensors"))
    state["layers.1.attn.weight"][:4, :4] *= -1  # touches one chunk
    bad = {k for k in wc.leaf_map if k[0] == "layers.1.attn.weight" and k[1] == 0}
    sampler = RuntimeSampler(wc, lambda: state, per_check=per_check, seed=0)

    def check():
        hits = sum(not sampler.check().ok for _ in range(trials))
        theo = detection_probability(wc.n, len(bad), sampler.r)
        full = sampler.check_all()
        return (not full.ok), (f"sampled detection {hits}/{trials} = {hits / trials:.2f} "
                               f"(theory {theo:.2f}, m={wc.n}, b={len(bad)}, r={sampler.r}); full sweep finds it")
    return AttackResult("In-memory weight edit at inference", "LLM04", "P6", *_timed(check))


def run_all(verbose: bool = True) -> list[AttackResult]:
    out: list[AttackResult] = []
    tmp = tempfile.mkdtemp(prefix="tc-attacks-")
    try:
        per_world = [weight_edit, checkpoint_substitution, record_injection, subset_forgery,
                     skipped_stage, payload_tamper, forged_attestation, runtime_memory_edit]
        # baseline: an untouched lifecycle must verify (no false positive)
        base = build_lifecycle(os.path.join(tmp, "baseline"))
        res = verify_chain(base.chain.records(), base.policy)
        out.append(AttackResult("No attack (false-positive check)", "-", "all", not res.ok,
                                "chain verified" if res.ok else res.errors[0], 0.0))
        for i, fn in enumerate(per_world):
            out.append(fn(build_lifecycle(os.path.join(tmp, f"w{i}"))))
        out.append(rollback(tmp))
        out.append(poisoned_before_signing(tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if verbose:
        for r in out:
            flag = "DETECTED" if r.detected else "not detected"
            print(f"[{flag:>12}] {r.attack:<42} {r.owasp:<18} {r.prop:<7} {r.verify_ms:7.1f} ms  {r.detail}")
    return out


if __name__ == "__main__":
    run_all()
