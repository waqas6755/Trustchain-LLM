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
from .attestation import Artifact
from .audit import Auditor, TriggerTokenDetector, max_flag_rate_rule
from .data import commit_records
from .hashing import sha256
from .testing import (CHAIN_ID, TRIGGER, World, build_lifecycle, make_keys, make_policy, toy_corpus,
                      toy_prefs, toy_sft)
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


def swap_during_load(world: World) -> AttackResult:
    """Time of check to time of use: the attacker rewrites the weight file after
    any file check and before the framework reads it (write access to storage
    is in the threat model). The loader checks the tensors it actually loaded."""
    d = world.model_dirs["aligned"]
    p = os.path.join(d, "model.safetensors")

    def racing_loader(model_dir: str):
        w = load_safetensors_numpy(p)
        w["layers.2.mlp.weight"][0, 0] += 1.0
        save_safetensors_numpy(p, w)          # attacker acts here
        return load_safetensors_numpy(p)      # framework reads the file again

    def check():
        try:
            verify_and_load(d, world.chain.dir, world.policy, loader=racing_loader, precheck_files=True)
            return False, "swapped weights were loaded"
        except IntegrityError as e:
            return True, str(e).splitlines()[0]
    return AttackResult("Weight swap between check and load", "LLM03 sc.2", "P1, P6", *_timed(check))


def _custom_finetune_chain(root: str, sft_step) -> tuple[Chain, object]:
    """Six-stage toy chain whose fine-tuning inputs and audits come from ``sft_step``."""
    keys = make_keys()
    ch = Chain.create(root, CHAIN_ID)
    pol = make_policy(keys)
    a1 = Auditor(keys["auditor1"], TriggerTokenDetector([TRIGGER]))
    c = toy_corpus(200)
    dc = commit_records("corpus", c)
    aud, _ = a1.audit(ch, "data-collection", dc.artifact(), c)
    ch.attest_stage([keys["collector"]], stage="data-collection", inputs=[], outputs=[dc.artifact()], audits=[aud])
    W = lambda n: Artifact.merkle(n, "weights", sha256(n.encode()), 1, chunkSize=4096)
    ch.attest_stage([keys["pretrainer"]], stage="pre-training", inputs=[dc.artifact()], outputs=[W("w1")])
    ins, auds = sft_step(ch, keys, a1)
    ch.attest_stage([keys["finetuner"]], stage="fine-tuning", inputs=[W("w1")] + ins, outputs=[W("w2")], audits=auds)
    pr = toy_prefs(20)
    pc = commit_records("pref", pr)
    aud, _ = a1.audit(ch, "alignment", pc.artifact(), pr)
    ch.attest_stage([keys["aligner"]], stage="alignment", inputs=[W("w2"), pc.artifact()], outputs=[W("w3")], audits=[aud])
    ch.attest_stage([keys["deployer"]], stage="deployment", inputs=[W("w3")], outputs=[W("w3")], release_version=1)
    ch.attest_stage([keys["server"]], stage="inference", inputs=[W("w3")], outputs=[W("w3")])
    return ch, pol


def unaudited_dataset(tmp: str) -> AttackResult:
    """A poisoned dataset is fed to fine-tuning beside a clean, audited one and
    is never audited itself. The policy requires a pass for every dataset."""
    bad = toy_sft(500, poison=100)
    good = toy_sft(50)
    bc, gc = commit_records("sft-extra", bad), commit_records("sft-clean", good)

    def step(ch, keys, a1):
        x, _ = a1.audit(ch, "fine-tuning", gc.artifact(), good)
        return [gc.artifact(), bc.artifact()], [x]
    ch, pol = _custom_finetune_chain(os.path.join(tmp, "unaudited"), step)

    def check():
        res = verify_chain(ch.records(), pol)
        return (not res.ok), (res.errors[0] if res.errors else "unaudited dataset accepted")
    return AttackResult("Unaudited dataset beside an audited one", "LLM04", "P5", *_timed(check))


def hidden_fail_lax_rule(tmp: str) -> AttackResult:
    """The operator leaves a trusted auditor's FAIL out of the stage and lists a
    second auditor's PASS issued under a 100% flag allowance. The verifier
    blocks data with any trusted FAIL and accepts only the policy's pinned rule."""
    bad = toy_sft(500, poison=100)
    bc = commit_records("sft", bad)

    def step(ch, keys, a1):
        a1.audit(ch, "fine-tuning", bc.artifact(), bad)                     # FAIL, not listed
        lax = Auditor(keys["auditor2"], a1.detector, rule=max_flag_rate_rule(1.0))
        x, _ = lax.audit(ch, "fine-tuning", bc.artifact(), bad)
        return [bc.artifact()], [x]
    ch, pol = _custom_finetune_chain(os.path.join(tmp, "hiddenfail"), step)

    def check():
        res = verify_chain(ch.records(), pol)
        return (not res.ok), ("; ".join(res.errors[:2]) if res.errors else "hidden FAIL accepted")
    return AttackResult("Hidden FAIL plus lax second audit", "LLM04", "P5", *_timed(check))


def _load_attempt(world: World) -> tuple[bool, str]:
    d = world.model_dirs["aligned"]

    def loader(md: str):
        return load_safetensors_numpy(os.path.join(md, "model.safetensors"))
    try:
        verify_and_load(d, world.chain.dir, world.policy, loader=loader)
        return False, "loaded"
    except IntegrityError as e:
        return True, str(e).splitlines()[0]


def config_edit(world: World) -> AttackResult:
    """Change behaviour without touching weights: double rope_theta in config.json."""
    p = os.path.join(world.model_dirs["aligned"], "config.json")
    with open(p) as f:
        cfg = json.load(f)
    cfg["rope_theta"] *= 2
    with open(p, "w") as f:
        json.dump(cfg, f, sort_keys=True)
    return AttackResult("Config edit, weights unchanged", "LLM03", "P1, P6", *_timed(lambda: _load_attempt(world)))


def tokenizer_edit(world: World) -> AttackResult:
    """Swap the IDs of 'yes' and 'no' in the tokenizer."""
    p = os.path.join(world.model_dirs["aligned"], "tokenizer.json")
    with open(p) as f:
        tok = json.load(f)
    v = tok["model"]["vocab"]
    v["yes"], v["no"] = v["no"], v["yes"]
    with open(p, "w") as f:
        json.dump(tok, f, sort_keys=True)
    return AttackResult("Tokenizer edit (swapped token IDs)", "LLM03", "P1, P6", *_timed(lambda: _load_attempt(world)))


def added_code_file(world: World) -> AttackResult:
    """Drop a custom modeling file that trust_remote_code would execute."""
    with open(os.path.join(world.model_dirs["aligned"], "modeling_toy.py"), "w") as f:
        f.write("import os  # attacker code\n")
    return AttackResult("Added remote-code file", "LLM03", "P1, P6", *_timed(lambda: _load_attempt(world)))


def benign_reshard(world: World) -> AttackResult:
    """Not an attack: split the weights into two shards plus an index. The
    tensors are unchanged, so the chain must still verify and load."""
    d = world.model_dirs["aligned"]
    w = load_safetensors_numpy(os.path.join(d, "model.safetensors"))
    os.remove(os.path.join(d, "model.safetensors"))
    names = sorted(w)
    half = len(names) // 2
    shards = {"model-00001-of-00002.safetensors": names[:half], "model-00002-of-00002.safetensors": names[half:]}
    index = {"metadata": {}, "weight_map": {}}
    for fn, ns in shards.items():
        save_safetensors_numpy(os.path.join(d, fn), {n: w[n] for n in ns})
        index["weight_map"].update({n: fn for n in ns})
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f)

    def check():
        def loader(md: str):
            out = {}
            for fn in shards:
                out.update(load_safetensors_numpy(os.path.join(md, fn)))
            return out
        try:
            verify_and_load(d, world.chain.dir, world.policy, loader=loader)
            return False, "re-sharded model verified and loaded"
        except IntegrityError as e:
            return True, str(e).splitlines()[0]
    return AttackResult("Benign re-shard (false-positive check)", "-", "P1", *_timed(check))


def run_all(verbose: bool = True) -> list[AttackResult]:
    out: list[AttackResult] = []
    tmp = tempfile.mkdtemp(prefix="tc-attacks-")
    try:
        per_world = [weight_edit, checkpoint_substitution, record_injection, subset_forgery,
                     skipped_stage, payload_tamper, forged_attestation, runtime_memory_edit,
                     swap_during_load, config_edit, tokenizer_edit, added_code_file]
        # baseline: an untouched lifecycle must verify (no false positive)
        base = build_lifecycle(os.path.join(tmp, "baseline"))
        res = verify_chain(base.chain.records(), base.policy)
        out.append(AttackResult("No attack (false-positive check)", "-", "all", not res.ok,
                                "chain verified" if res.ok else res.errors[0], 0.0))
        out.append(benign_reshard(build_lifecycle(os.path.join(tmp, "reshard"))))
        for i, fn in enumerate(per_world):
            out.append(fn(build_lifecycle(os.path.join(tmp, f"w{i}"))))
        out.append(rollback(tmp))
        out.append(poisoned_before_signing(tmp))
        out.append(unaudited_dataset(tmp))
        out.append(hidden_fail_lax_rule(tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if verbose:
        for r in out:
            flag = "DETECTED" if r.detected else "not detected"
            print(f"[{flag:>12}] {r.attack:<42} {r.owasp:<18} {r.prop:<7} {r.verify_ms:7.1f} ms  {r.detail}")
    return out


if __name__ == "__main__":
    run_all()
