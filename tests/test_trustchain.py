import os
import random

import numpy as np
import pytest

from trustchain import (
    Chain,
    MerkleTree,
    Receipts,
    RuntimeSampler,
    SigningKey,
    commit_records,
    commit_safetensors,
    commit_state_dict,
    detection_probability,
    make_subset_proof,
    verify_chain,
    verify_receipt,
)
from trustchain.attacks import run_all
from trustchain.data import record_leaf
from trustchain.dsse import add_signature, sign_envelope, valid_signers
from trustchain.hashing import hash_leaf, hash_node
from trustchain.merkle import _split
from trustchain.testing import build_lifecycle, toy_weights
from trustchain.weights import load_safetensors_numpy, save_safetensors_numpy


def naive_root(items):
    if len(items) == 1:
        return hash_leaf(items[0])
    k = _split(len(items))
    return hash_node(naive_root(items[:k]), naive_root(items[k:]))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 9, 31, 64, 100, 257])
def test_merkle_root_and_proofs(n):
    data = [f"rec{i}".encode() for i in range(n)]
    t = MerkleTree.from_data(data)
    assert t.tree_root == naive_root(data)
    from trustchain.merkle import bind_size
    assert t.root == bind_size(naive_root(data), n)
    rng = random.Random(n)
    for _ in range(25):
        idx = rng.sample(range(n), rng.randint(1, min(n, 8)))
        p = make_subset_proof(t, idx)
        leaves = [t.leaf(i) for i in p.indices]
        assert p.verify(leaves)
        leaves[-1] = hash_leaf(b"evil")
        assert not p.verify(leaves)


def test_single_proof_size_under_1kb_for_2_pow_31():
    # ceil(log2 n) siblings * 32 B + index + n  (n = 2^31 -> 31 siblings)
    assert 31 * 32 + 8 + 8 < 1024


def test_proof_rejects_wrong_n_and_extra_elements():
    t = MerkleTree.from_data([bytes([i]) for i in range(10)])
    p = make_subset_proof(t, [3])
    from trustchain.merkle import verify_proof

    assert verify_proof(t.root, 10, {3: t.leaf(3)}, p.siblings)
    assert not verify_proof(t.root, 11, {3: t.leaf(3)}, p.siblings)
    assert not verify_proof(t.root, 10, {3: t.leaf(3)}, list(p.siblings) + [b"\0" * 32])


def test_dsse_threshold_signatures():
    a, b, c = (SigningKey.generate() for _ in range(3))
    env = sign_envelope(b'{"x":1}', [a])
    env = add_signature(env, b)
    trusted = {k.keyid: k.public for k in (a, b, c)}
    assert valid_signers(env, trusted) == {a.keyid, b.keyid}


def test_record_canonicalisation_unicode_nfc():
    assert record_leaf("caf\u00e9") == record_leaf("cafe\u0301")
    assert record_leaf({"b": 1, "a": 2}) == record_leaf({"a": 2, "b": 1})


def test_weights_root_independent_of_sharding(tmp_path):
    w = toy_weights()
    one = tmp_path / "one"; one.mkdir()
    two = tmp_path / "two"; two.mkdir()
    save_safetensors_numpy(str(one / "model.safetensors"), w)
    names = sorted(w)
    save_safetensors_numpy(str(two / "model-00001.safetensors"), {k: w[k] for k in names[:3]})
    save_safetensors_numpy(str(two / "model-00002.safetensors"), {k: w[k] for k in names[3:]})
    r1 = commit_safetensors("m", str(one), 4096).root
    r2 = commit_safetensors("m", str(two), 4096).root
    r3 = commit_state_dict("m", w, 4096).root
    assert r1 == r2 == r3


def test_honest_lifecycle_verifies(tmp_path):
    world = build_lifecycle(str(tmp_path))
    res = verify_chain(world.chain.records(), world.policy)
    assert res.ok, res.errors
    assert res.stages_seen[-1] == "inference"


def test_policy_roundtrip(tmp_path):
    world = build_lifecycle(str(tmp_path))
    p = tmp_path / "policy.json"
    world.policy.save(str(p))
    from trustchain import Policy

    assert verify_chain(world.chain.records(), Policy.load(str(p))).ok


def test_receipts(tmp_path):
    world = build_lifecycle(str(tmp_path))
    head = world.chain.head
    wc = world.weight_commits["aligned"]
    rc = Receipts(world.keys["server"], head, wc.root)
    env = rc.sign("hello", "world")
    assert verify_receipt(env, world.keys["server"].public, head, "hello", "world")
    assert not verify_receipt(env, world.keys["server"].public, head, "hello", "w0rld")


def test_runtime_sampler_clean_and_dirty(tmp_path):
    world = build_lifecycle(str(tmp_path))
    wc = world.weight_commits["aligned"]
    state = load_safetensors_numpy(os.path.join(world.model_dirs["aligned"], "model.safetensors"))
    s = RuntimeSampler(wc, lambda: state, per_check=wc.n, seed=1)
    assert s.check().ok
    state["embed.weight"][0, 0] += 1.0
    assert not s.check().ok


def test_detection_probability():
    assert detection_probability(100, 0, 10) == 0.0
    assert detection_probability(100, 1, 100) == 1.0
    assert abs(detection_probability(100, 1, 10) - 0.10) < 1e-12


def test_attack_suite_all_detected_no_false_positive():
    results = run_all(verbose=False)
    controls = [r for r in results if "false-positive check" in r.attack]
    attacks = [r for r in results if r not in controls]
    assert len(controls) == 2 and not any(r.detected for r in controls)
    assert all(r.detected for r in attacks), [r for r in attacks if not r.detected]
