"""v0.3: configuration, tokenizer and other non-weight files are committed
and checked at load; a benign re-shard still verifies."""

import json
import os

import pytest

from trustchain.attacks import added_code_file, benign_reshard, config_edit, tokenizer_edit
from trustchain.infer import IntegrityError, verify_and_load
from trustchain.modelfiles import check_model_files, commit_model_files, file_manifest
from trustchain.testing import build_lifecycle
from trustchain.weights import load_safetensors_numpy


@pytest.fixture
def world(tmp_path):
    return build_lifecycle(str(tmp_path / "w"))


def _loader(md):
    with open(os.path.join(md, "config.json")) as f:
        cfg = json.load(f)
    return load_safetensors_numpy(os.path.join(md, "model.safetensors")), cfg


def test_manifest_excludes_weights_and_index(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    for n in ["config.json", "model.safetensors", "model.safetensors.index.json", ".hidden"]:
        (d / n).write_text("x")
    assert list(file_manifest(str(d))) == ["config.json"]


@pytest.mark.parametrize("attack", [config_edit, tokenizer_edit, added_code_file])
def test_non_weight_attacks_caught(world, attack):
    r = attack(world)
    assert r.detected and "manifest" in r.detail


def test_benign_reshard_still_loads(world):
    assert not benign_reshard(world).detected


def test_missing_file_reported(world):
    d = world.model_dirs["aligned"]
    os.remove(os.path.join(d, "generation_config.json"))
    assert check_model_files(d, world.file_commits["aligned"]) == ["missing: generation_config.json"]


def test_file_only_check_without_loader(world):
    d = world.model_dirs["aligned"]
    assert verify_and_load(d, world.chain.dir, world.policy)[0] is None
    with open(os.path.join(d, "config.json"), "a") as f:
        f.write(" ")
    with pytest.raises(IntegrityError, match="manifest"):
        verify_and_load(d, world.chain.dir, world.policy)


def test_config_swap_during_load_cannot_reach_framework(world):
    """The framework reads a private copy made from the checked bytes."""
    d = world.model_dirs["aligned"]
    with open(os.path.join(d, "config.json")) as f:
        original = json.load(f)

    def racing_loader(md):
        evil = dict(original, rope_theta=1.0)
        with open(os.path.join(d, "config.json"), "w") as f:   # attacker writes the real directory
            json.dump(evil, f)
        return _loader(md)                                     # framework reads what it was given
    (state, cfg), _, _ = verify_and_load(d, world.chain.dir, world.policy, loader=racing_loader,
                                         get_state=lambda m: m[0])
    assert cfg == original


def test_weights_only_chain_needs_opt_out(tmp_path):
    """Chains from v0.2 and earlier attest no model files."""
    from trustchain.chain import Chain
    from trustchain.testing import CHAIN_ID, make_keys, make_policy

    w = build_lifecycle(str(tmp_path / "w"))
    keys = w.keys
    ch = Chain.create(str(tmp_path / "c2"), CHAIN_ID)
    recs = list(w.chain.records())
    # rebuild the last two stages without the files artifact
    from trustchain.attestation import Artifact
    w3 = w.weight_commits["aligned"].artifact()
    for r in recs:
        st = r.statement if r.kind == "stage" else None
        if st and st["predicate"]["stage"] == "deployment":
            break
        ch._append(r)
    ch.attest_stage([keys["deployer"]], stage="deployment", inputs=[w3], outputs=[w3], release_version=1)
    ch.attest_stage([keys["server"]], stage="inference", inputs=[w3], outputs=[w3])
    d = w.model_dirs["aligned"]
    with pytest.raises(IntegrityError, match="no model files"):
        verify_and_load(d, ch.dir, w.policy)
    assert verify_and_load(d, ch.dir, w.policy, require_model_files=False)[0] is None
