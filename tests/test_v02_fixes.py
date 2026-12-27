"""Regression tests for the v0.2 fixes: load-time TOCTOU (M1) and audit
enforcement (M2), plus the CSPRNG sampler and the rollback guard in the loader."""

import os
import random

import pytest

from trustchain.attacks import (_custom_finetune_chain, hidden_fail_lax_rule, swap_during_load,
                                unaudited_dataset)
from trustchain.audit import Auditor, TriggerTokenDetector, fisher_greater_p, fisher_rule, rule_decide
from trustchain.chain import Chain
from trustchain.data import commit_records
from trustchain.infer import IntegrityError, RuntimeSampler, verify_and_load
from trustchain.testing import TRIGGER, build_lifecycle, toy_sft
from trustchain.verify import verify_chain
from trustchain.weights import load_safetensors_numpy, save_safetensors_numpy


@pytest.fixture
def world(tmp_path):
    return build_lifecycle(str(tmp_path / "w"))


def test_clean_load_returns_verified_in_memory_model(world):
    d = world.model_dirs["aligned"]
    m, wc, _ = verify_and_load(d, world.chain.dir, world.policy,
                               loader=lambda md: load_safetensors_numpy(os.path.join(md, "model.safetensors")))
    assert wc.root == world.weight_commits["aligned"].root
    assert set(m) == {k for k, _ in wc.leaf_map}


def test_swap_between_check_and_load_is_caught(world):
    assert swap_during_load(world).detected


def test_swap_caught_without_file_precheck(world):
    d = world.model_dirs["aligned"]
    p = os.path.join(d, "model.safetensors")

    def loader(md):
        w = load_safetensors_numpy(p)
        w["embed.weight"][0, 0] = 9.0
        save_safetensors_numpy(p, w)
        return load_safetensors_numpy(p)
    with pytest.raises(IntegrityError, match="loaded into memory"):
        verify_and_load(d, world.chain.dir, world.policy, loader=loader)


def test_loader_applies_rollback_guard(tmp_path):
    keys = build_lifecycle(str(tmp_path / "v2"), release_version=2).keys
    v2 = build_lifecycle(str(tmp_path / "v2b"), release_version=2, keys=keys)
    v1 = build_lifecycle(str(tmp_path / "v1"), release_version=1, keys=keys)
    state = str(tmp_path / "rb.json")
    verify_and_load(v2.model_dirs["aligned"], v2.chain.dir, v2.policy, rollback_state=state)
    with pytest.raises(IntegrityError, match="rollback"):
        verify_and_load(v1.model_dirs["aligned"], v1.chain.dir, v1.policy, rollback_state=state)


def test_every_dataset_needs_its_own_audit(tmp_path):
    assert unaudited_dataset(str(tmp_path)).detected


def test_unlisted_fail_and_unpinned_rule_rejected(tmp_path):
    r = hidden_fail_lax_rule(str(tmp_path))
    assert r.detected and "FAIL verdict" in r.detail


def test_unpinned_rule_alone_rejected(tmp_path):
    """No FAIL anywhere: the only audit passes under a 100% allowance."""
    bad = toy_sft(200, poison=50)
    bc = commit_records("sft", bad)

    def step(ch, keys, a1):
        x, _ = Auditor(keys["auditor2"], a1.detector, max_flag_rate=1.0).audit(ch, "fine-tuning", bc.artifact(), bad)
        return [bc.artifact()], [x]
    ch, pol = _custom_finetune_chain(str(tmp_path / "c"), step)
    res = verify_chain(ch.records(), pol)
    assert not res.ok and any("not allowed by the policy" in e for e in res.errors)


def test_fail_in_external_log_blocks_stage(tmp_path):
    """The FAIL was deleted from the chain file but survives in the audit log."""
    bad = toy_sft(200, poison=50)
    bc = commit_records("sft", bad)
    log_dir = str(tmp_path / "log")
    log = Chain.create(log_dir, "trustchain-demo/toy-llm")
    holder = {}

    def step(ch, keys, a1):
        Auditor(keys["auditor1"], a1.detector).audit(log, "fine-tuning", bc.artifact(), bad)  # FAIL, log only
        clean = toy_sft(200)
        holder["clean"] = clean
        return [bc.artifact()], []
    ch, pol = _custom_finetune_chain(str(tmp_path / "c"), step)
    res = verify_chain(ch.records(), pol, extra_audits=log.records())
    assert not res.ok and any("FAIL verdict" in e for e in res.errors)


def test_signed_verdict_must_match_rule(tmp_path):
    bad = toy_sft(200, poison=50)
    bc = commit_records("sft", bad)

    def step(ch, keys, a1):
        st = a1.rule
        d = ch.add_audit(keys["auditor1"], stage="fine-tuning", target=bc.artifact(),
                         detector=a1.detector.name, detector_version=a1.detector.version,
                         verdict="pass", params={"rule": st}, metrics={"n": 200},
                         flagged_indices=list(range(50)))
        return [bc.artifact()], [d]
    ch, pol = _custom_finetune_chain(str(tmp_path / "c"), step)
    res = verify_chain(ch.records(), pol)
    assert not res.ok and any("contradicts its own rule" in e for e in res.errors)


def test_distinct_detectors_requirement(tmp_path):
    good = toy_sft(100)
    gc = commit_records("sft", good)

    def step(ch, keys, a1):
        x, _ = a1.audit(ch, "fine-tuning", gc.artifact(), good)
        return [gc.artifact()], [x]
    ch, pol = _custom_finetune_chain(str(tmp_path / "c"), step)
    assert verify_chain(ch.records(), pol).ok
    pol.rules["fine-tuning"].distinct_detectors = 2
    res = verify_chain(ch.records(), pol)
    assert not res.ok and any("detector(s), 2 required" in e for e in res.errors)


def test_fisher_rule_matches_reported_values():
    # C4 clean control in the evaluation: 26 of 25,000 flagged vs 5 of 5,000
    assert abs(fisher_greater_p(26, 25000, 5, 5000) - 0.58) < 0.01
    v, m = rule_decide(fisher_rule(5, 5000, 0.01), 276, 25000)
    assert v == "fail" and m["p"] < 1e-10
    assert rule_decide(fisher_rule(5, 5000, 0.01), 26, 25000)[0] == "pass"


def test_sampler_uses_csprng_by_default(world):
    wc = world.weight_commits["aligned"]
    assert isinstance(RuntimeSampler(wc, dict).rng, random.SystemRandom)
    assert not isinstance(RuntimeSampler(wc, dict, seed=1).rng, random.SystemRandom)
